"""Standalone hand tabletop with a loopback connection to the iPhone receiver."""

from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent


@asynccontextmanager
async def lifespan(app):
    async with httpx.AsyncClient(base_url="http://127.0.0.1:8765", trust_env=False) as receiver:
        app.state.receiver = receiver
        yield


app = FastAPI(lifespan=lifespan)


@app.get("/")
def tabletop():
    return FileResponse(ROOT / "web/tabletop.html")


@app.get("/api/stereo/frame")
async def stereo_frame(after: str = "", wait: int = 0):
    try:
        frame = await app.state.receiver.get("/api/stereo/frame", params={"after": after, "wait": wait})
    except httpx.RequestError:
        return Response(status_code=204)
    headers = {key: frame.headers[key] for key in
               ("content-type", "cache-control", "x-stereo-frame", "x-stereo-age-ms") if key in frame.headers}
    return Response(frame.content, status_code=frame.status_code, headers=headers)


@app.post("/api/stereo/disparity")
async def disparity(request: Request):
    if request.headers.get("Content-Length") != str(2 * 160 * 120):
        return Response(status_code=400)
    if request.headers.get("origin") not in (None, str(request.base_url).rstrip("/")):
        return Response(status_code=403)
    frame = await app.state.receiver.post("/api/stereo/disparity", content=await request.body())
    return Response(frame.content, status_code=frame.status_code, media_type="application/octet-stream")


app.mount("/deps", StaticFiles(directory=ROOT / "node_modules"))
app.mount("/", StaticFiles(directory=ROOT / "web"))
