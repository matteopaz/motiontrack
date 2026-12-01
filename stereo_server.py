"""Receive synchronized stereo pairs and serve the loopback viewer."""

import asyncio
import hmac
import ipaddress
import json
import math
import os
import struct
import time
from collections import OrderedDict
from functools import lru_cache

import numpy as np
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

WEB = Path(__file__).resolve().parent / "web"
MAX_PACKET_BYTES = 4 * 1024 * 1024
MAX_METADATA_BYTES = 4096
LIVE_TIMEOUT = 3.0
app = FastAPI()
app.mount("/deps", StaticFiles(directory=WEB.parent / "node_modules"), name="deps")
app.mount("/assets", StaticFiles(directory=WEB / "assets"), name="assets")


def is_loopback(host):
    if not host:
        return False
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def local_viewer(request):
    return (
        request.client is not None
        and is_loopback(request.client.host)
        and is_loopback(request.url.hostname)
    )


def finite_number(value):
    return type(value) in (int, float) and abs(value) < 1e12


def validate_packet(packet):
    if len(packet) < 16:
        raise ValueError("The stereo packet is incomplete.")
    metadata_size = struct.unpack_from(">I", packet)[0]
    left_start = 8 + metadata_size
    if not 2 <= metadata_size <= MAX_METADATA_BYTES or left_start + 8 > len(packet):
        raise ValueError("The stereo metadata length is invalid.")
    try:
        metadata = json.loads(packet[4:4 + metadata_size].decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise ValueError("The stereo metadata is invalid JSON.") from exc
    if not isinstance(metadata, dict):
        raise ValueError("The stereo metadata must be an object.")
    for side in ("left", "right"):
        camera = metadata.get(side)
        if not isinstance(camera, dict):
            raise ValueError("The packet needs two camera calibrations.")
        if any(type(camera.get(key)) is not int or not 2 <= camera[key] <= 1920
               for key in ("width", "height")):
            raise ValueError("The camera frame dimensions are invalid.")
        if (not all(finite_number(camera.get(key)) for key in ("fx", "fy", "cx", "cy"))
                or min(camera["fx"], camera["fy"]) <= 0):
            raise ValueError("The camera intrinsics are invalid.")
    baseline = metadata.get("translationMeters")
    if (not isinstance(baseline, list) or len(baseline) != 3
            or not all(finite_number(value) for value in baseline)
            or not 0 < math.hypot(*baseline) < 1):
        raise ValueError("The stereo translation must be a nonzero baseline in meters.")
    if not finite_number(metadata.get("timestampMs")):
        raise ValueError("The stereo timestamp is invalid.")

    right_start = left_start + struct.unpack_from(">I", packet, left_start - 4)[0]
    if not left_start + 4 <= right_start <= len(packet) - 4:
        raise ValueError("The stereo JPEG lengths are invalid.")
    for start, end in ((left_start, right_start), (right_start, len(packet))):
        if packet[start:start + 2] != b"\xff\xd8" or packet[end - 2:end] != b"\xff\xd9":
            raise ValueError("The stereo packet needs two JPEG images.")
    return metadata


@app.post("/api/stereo/frame", status_code=204)
async def ingest_frame(request: Request):
    token = os.environ.get("STEREO_TOKEN")
    supplied = request.headers.get("X-Stereo-Token", "")
    if token:
        if not hmac.compare_digest(token.encode("utf-8"), supplied.encode("utf-8")):
            raise HTTPException(403, "Invalid stereo token.")
    elif not local_viewer(request) or request.headers.get("Origin") is not None:
        raise HTTPException(403, "Remote stereo upload requires STEREO_TOKEN.")
    if request.headers.get("Content-Type") != "application/octet-stream":
        raise HTTPException(415, "Expected a binary stereo packet.")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_PACKET_BYTES:
            raise HTTPException(413, "Stereo frame exceeds 4 MiB.")
        body.extend(chunk)
    try:
        metadata = validate_packet(body)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    offline = metadata.get("source") == "spatial-video"
    stream_header = request.headers.get("X-Stereo-Stream")
    if stream_header and not offline:
        try:
            stream = UUID(stream_header)
        except ValueError:
            raise HTTPException(400, "Invalid stereo stream identifier.")
        stamps = getattr(app.state, "stereo_stamps", None)
        if stamps is None:
            app.state.stereo_stamps = stamps = OrderedDict()
        stamp = metadata["timestampMs"]
        if stamp <= stamps.get(stream, -math.inf):
            return Response(status_code=204, headers=refocus_header())
        stamps[stream] = stamp
        stamps.move_to_end(stream)
        if len(stamps) > 8:
            stamps.popitem(last=False)
    expires = math.inf if offline else time.monotonic() + LIVE_TIMEOUT
    app.state.stereo_frame = (uuid4().hex, bytes(body), expires)
    changed = getattr(app.state, "stereo_changed", None)
    app.state.stereo_changed = asyncio.Event()
    if changed is not None:
        changed.set()
    return Response(status_code=204, headers=refocus_header())


def refocus_header():
    # The phone refocuses when this count changes between two of its uploads.
    return {"X-Stereo-Refocus": str(getattr(app.state, "stereo_refocus", 0))}


@app.post("/api/stereo/refocus", status_code=204)
def refocus(request: Request):
    origin = request.headers.get("Origin")
    if not local_viewer(request) or (origin and not is_loopback(urlsplit(origin).hostname)):
        raise HTTPException(403, "Refocus from the viewer on the Mac.")
    app.state.stereo_refocus = getattr(app.state, "stereo_refocus", 0) + 1
    return Response(status_code=204)


@lru_cache(maxsize=1)
def disparity_model():
    from openvino import Core

    return Core().compile_model(WEB.parent / "models/hitnet_eth3d_120x160.onnx", "CPU",
                                {"INFERENCE_NUM_THREADS": 3, "PERFORMANCE_HINT": "LATENCY"})


def predict_disparity(pair):
    stereo = np.frombuffer(pair, dtype=np.uint8).reshape(1, 2, 120, 160).astype(np.float32) / 255
    return disparity_model()(stereo)[0].astype("<f4", copy=False).tobytes()


@app.post("/api/stereo/disparity")
async def disparity(request: Request):
    origin = request.headers.get("Origin")
    if not local_viewer(request) or (origin and not is_loopback(urlsplit(origin).hostname)):
        raise HTTPException(403, "Stereo inference is local.")
    size = 2 * 120 * 160
    if request.headers.get("Content-Length") != str(size):
        raise HTTPException(400, "Expected a pair of rectified 160 by 120 grayscale images.")
    pair = await request.body()
    if len(pair) != size:
        raise HTTPException(400, "Incomplete stereo pair.")
    # A second viewer may retry with its next pair. Never queue stale video for inference.
    if getattr(app.state, "inference_busy", False):
        return Response(status_code=204)
    app.state.inference_busy = True
    try:
        result = await asyncio.to_thread(predict_disparity, pair)
        return Response(result, media_type="application/octet-stream")
    finally:
        app.state.inference_busy = False


@app.get("/api/stereo/frame")
async def latest_frame(request: Request, after: str = "", wait: int = Query(0, ge=0, le=250)):
    if not local_viewer(request):
        raise HTTPException(403, "Open the stereo viewer on the Mac.")
    if wait:
        deadline = time.monotonic() + wait / 1000
        while (remaining := deadline - time.monotonic()) > 0:
            changed = getattr(app.state, "stereo_changed", None)
            if changed is None:
                app.state.stereo_changed = changed = asyncio.Event()
            frame = getattr(app.state, "stereo_frame", None)
            if frame is not None and frame[0] != after and time.monotonic() < frame[2]:
                break
            try:
                await asyncio.wait_for(changed.wait(), timeout=remaining)
            except TimeoutError:
                break
    frame = getattr(app.state, "stereo_frame", None)
    headers = {"Cache-Control": "no-store"}
    if frame is None:
        return Response(status_code=204, headers=headers)
    frame_id, body, expires = frame
    if time.monotonic() >= expires:
        del app.state.stereo_frame
        return Response(status_code=204, headers=headers)
    headers["X-Stereo-Frame"] = frame_id
    if math.isfinite(expires):
        headers["X-Stereo-Age-Ms"] = str(max(0, (time.monotonic() - (expires - LIVE_TIMEOUT)) * 1000))
    if frame_id == after:
        return Response(status_code=204, headers=headers)
    return Response(body, media_type="application/octet-stream", headers=headers)


@app.get("/stereo", include_in_schema=False)
@app.get("/", include_in_schema=False)
def stereo_view():
    return FileResponse(WEB / "stereo.html", headers={"Cache-Control": "no-cache"})


@app.get("/{asset}", include_in_schema=False)
def stereo_asset(asset: str):
    if asset not in {"stereo.js", "stereo-geometry.js", "binocular-hand.js", "stereo-worker.js", "tracker.js"}:
        raise HTTPException(404)
    return FileResponse(WEB / asset, headers={"Cache-Control": "no-cache"})
