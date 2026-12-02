"""Passes hand poses from the cam-teleop tracker on to the Panda page. Run with `npm run camteleop` (port 8768).

The tracker (github.com/matteopaz/cam-teleop, `track.py --live --preview-port 8767`) publishes one palm pose per
camera frame on http://127.0.0.1:8767/playground/arm-targets. A page served from another port may not read
that, so this process reads it and hands each pose to the page over a WebSocket, adding `age_ms`: how long ago
the camera took the frame the pose came from. The page can also ask over that WebSocket for the steps of the
tracker's workspace calibration ({action: start | capture | cancel, stage}). Nothing in the tracker is changed.

    CAMTELEOP_URL=http://127.0.0.1:8767 .venv/bin/uvicorn camteleop_relay:app --host 127.0.0.1 --port 8768
"""
import asyncio
import json
import os
import struct
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

TRACKER = os.environ.get('CAMTELEOP_URL', 'http://127.0.0.1:8767').rstrip('/')
ORIGINS = tuple(f'http://{host}:{port}' for host in ('127.0.0.1', 'localhost') for port in (8000, 8100))
MAX_FRAME = 1 << 20  # a pose is a few hundred bytes

app = FastAPI()


def read_exact(stream, count):
    data = stream.read(count)
    if len(data) != count:
        raise EOFError('The tracker closed the stream.')
    return data


def packets(stream):
    """The JSON packets of the tracker's stream: each is a length, the length of its JSON, a count of floats
    (none here), then the JSON, all little-endian (track_preview.encode_frame)."""
    while True:
        size, = struct.unpack('<I', read_exact(stream, 4))
        if not 8 <= size <= MAX_FRAME:
            raise ValueError('The tracker sent a frame of an impossible size.')
        frame = read_exact(stream, size)
        meta, = struct.unpack('<I', frame[:4])
        yield json.loads(frame[8:8 + meta])


def clock_offset():
    """Tracker clock minus ours, in ms, from the quickest of a few round trips to its clock endpoint."""
    best = None
    for _ in range(5):
        sent = time.perf_counter()
        with urlopen(TRACKER + '/playground/clock', timeout=2) as reply:
            theirs = float(reply.read())
        back = time.perf_counter()
        if best is None or back - sent < best[0]:
            best = back - sent, theirs - 500 * (sent + back)
    return best[1]


def follow(deliver, stopped):
    """Read the tracker until `stopped` is set, calling deliver(packet) for every pose; retry when it is away."""
    while not stopped.is_set():
        try:
            offset = clock_offset()
            with urlopen(TRACKER + '/playground/arm-targets', timeout=10) as stream:
                for packet in packets(stream):
                    if stopped.is_set():
                        return
                    # How long ago the camera took the frame, and how long ago the tracker published the pose.
                    for key, age in (('capture_host_ms', 'age_ms'), ('published_host_ms', 'published_age_ms')):
                        if isinstance(packet.get(key), (int, float)):
                            packet[age] = round(1000 * time.perf_counter() + offset - packet[key], 1)
                    deliver(packet)
        except (OSError, EOFError, ValueError) as error:
            deliver(dict(status='no_tracker', detail=str(error)))
            stopped.wait(.5)


def calibrate(action, stage=None):
    """One step of the tracker's own workspace calibration (start, capture or cancel), as its page asks for it.
    Returns the tracker's state {stage, message, generation, ...}; a capture it refuses comes back as
    {error: its reason}."""
    if action not in ('start', 'capture', 'cancel'):
        raise ValueError('Unknown calibration step.')
    headers = {'X-Capture-Stage': stage} if action == 'capture' and stage in ('center', 'forward') else {}
    try:
        with urlopen(Request(f'{TRACKER}/calibration/{action}', data=b'', headers=headers, method='POST'), timeout=3) as reply:
            return json.loads(reply.read())
    except HTTPError as error:
        return dict(error=error.read().decode(errors='replace')[:300] if error.code == 409 else 'The tracker refused that.')
    except (OSError, ValueError):
        return dict(error='The tracker did not answer.')


@app.get('/api/health')
def health():
    return dict(ok=True, tracker=TRACKER)


@app.websocket('/ws')
async def websocket(ws: WebSocket):
    # Only the local Panda page may listen.
    if ws.headers.get('origin') not in ORIGINS:
        await ws.close(code=1008)
        return
    await ws.accept()
    loop = asyncio.get_running_loop()
    newest = asyncio.Queue(maxsize=1)

    def offer(packet):
        # Only the newest pose matters: one the page has not taken yet is replaced.
        if newest.full():
            newest.get_nowait()
        newest.put_nowait(packet)

    stopped = threading.Event()
    threading.Thread(target=follow, args=(lambda packet: loop.call_soon_threadsafe(offer, packet), stopped),
                     daemon=True).start()

    async def closed():
        # The page's only messages: steps of the tracker's workspace calibration.
        while True:
            try:
                msg = json.loads(await ws.receive_text())
                state = await asyncio.to_thread(calibrate, msg.get('action'), msg.get('stage'))
            except (ValueError, AttributeError):
                continue
            await ws.send_text(json.dumps(dict(calibration=state)))

    watch = asyncio.create_task(closed())
    try:
        while True:
            get = asyncio.create_task(newest.get())
            done, _ = await asyncio.wait({get, watch}, return_when=asyncio.FIRST_COMPLETED)
            if watch in done:
                get.cancel()
                watch.result()
            await ws.send_text(json.dumps(get.result(), separators=(',', ':')))
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        stopped.set()
        watch.cancel()
