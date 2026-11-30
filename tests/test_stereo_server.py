import asyncio
import json
import struct

from httpx import ASGITransport, AsyncClient
from starlette.datastructures import State

from stereo_server import app


def packet(source, timestamp=0):
    camera = {"width": 320, "height": 180, "fx": 250, "fy": 250, "cx": 159.5, "cy": 89.5}
    metadata = json.dumps({
        "left": camera, "right": camera, "translationMeters": [0.0192, 0, 0],
        "timestampMs": timestamp, "source": source,
    }).encode()
    # Only the transport framing is under test. The browser decodes the JPEGs.
    jpeg = b"\xff\xd8\xff\xd9"
    return struct.pack(">I", len(metadata)) + metadata + struct.pack(">I", len(jpeg)) + jpeg * 2


def test_stereo_receiver_retains_latest_pair_and_limits_access(monkeypatch):
    monkeypatch.setenv("STEREO_TOKEN", "test-token")
    monkeypatch.setattr(app, "state", State())
    path = "/api/stereo/frame"
    headers = {"Content-Type": "application/octet-stream"}
    offline = packet("spatial-video")
    live = packet("live")

    async def check():
        phone_transport = ASGITransport(app=app, client=("192.0.2.2", 12345))
        local_transport = ASGITransport(app=app, client=("127.0.0.1", 12345))
        async with (
            AsyncClient(transport=phone_transport, base_url="http://mac.local") as phone,
            AsyncClient(transport=local_transport, base_url="http://127.0.0.1") as viewer,
        ):
            assert (await viewer.get("/stereo")).status_code == 200
            assert (await viewer.get(path)).status_code == 204
            assert (await phone.post(path, content=offline, headers=headers)).status_code == 403
            headers["X-Stereo-Token"] = "test-token"
            assert (await phone.post(path, content=offline[:20], headers=headers)).status_code == 400
            assert (await phone.post(path, content=offline, headers=headers)).status_code == 204
            assert (await phone.get(path, headers=headers)).status_code == 403
            assert (await viewer.get(path, headers={"Host": "mac.local"})).status_code == 403
            response = await viewer.get(path)
            assert response.content == offline
            stale = response.headers["X-Stereo-Frame"]
            unchanged = await viewer.get(path, params={"after": stale})
            assert unchanged.status_code == 204
            assert unchanged.headers["X-Stereo-Frame"] == stale
            waiting = asyncio.create_task(viewer.get(path, params={"after": stale, "wait": 200}))
            await asyncio.sleep(.01)
            assert not waiting.done()
            assert (await phone.post(path, content=live, headers=headers)).status_code == 204
            fresh = await asyncio.wait_for(waiting, timeout=.1)
            assert fresh.content == live
            assert fresh.headers["X-Stereo-Frame"] != stale
            no_update = await viewer.get(path, params={"after": fresh.headers["X-Stereo-Frame"], "wait": 5})
            assert no_update.status_code == 204
            stream = {**headers, "X-Stereo-Stream": "d75c4b6b-1d08-431e-813e-6503f4b62a2a"}
            new = packet("live", timestamp=20)
            assert (await phone.post(path, content=new, headers=stream)).status_code == 204
            newest = await viewer.get(path)
            assert newest.content == new
            assert (await phone.post(path, content=live, headers=stream)).status_code == 204
            delayed = await viewer.get(path, params={"after": newest.headers["X-Stereo-Frame"]})
            assert delayed.status_code == 204
            assert delayed.headers["X-Stereo-Frame"] == newest.headers["X-Stereo-Frame"]
            # Refocus is asked for on the Mac and reaches the phone on its next upload.
            before = (await phone.post(path, content=packet("live", timestamp=30), headers=stream)).headers
            assert (await phone.post("/api/stereo/refocus")).status_code == 403
            assert (await viewer.post("/api/stereo/refocus")).status_code == 204
            after = (await phone.post(path, content=packet("live", timestamp=40), headers=stream)).headers
            assert int(after["X-Stereo-Refocus"]) == int(before["X-Stereo-Refocus"]) + 1
            frame_id, body, _ = app.state.stereo_frame
            app.state.stereo_frame = (frame_id, body, 0)
            expired = await viewer.get(path)
            assert expired.status_code == 204
            assert "X-Stereo-Frame" not in expired.headers

    asyncio.run(check())
