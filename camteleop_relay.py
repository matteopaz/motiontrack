"""TEST PATH (2026-12-02): hand poses from the cam-teleop tracker for panda.html?tracker=camteleop.

The tracker (github.com/matteopaz/cam-teleop, `track.py --live --preview-port 8767`) keeps its latest result at
http://127.0.0.1:8767/pose.json and says on /playground/arm-targets when there is a new one. A page served from
another port may not read those, so this process does and hands the page, over a WebSocket, what it needs of each
result: the 21 hand joints and the palm centre in the wide camera's frame (millimetres), and how old they are.
Only the tracker's perception is used: not its workspace calibration, its mapping or its arm controller.
Nothing in the tracker is changed and no page of its own has to be open.

    npm run camteleop:relay      # 127.0.0.1:8768; CAMTELEOP_URL names another tracker address
"""
import asyncio
import json
import os
import struct
import threading
import time
from urllib.request import urlopen

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

TRACKER = os.environ.get('CAMTELEOP_URL', 'http://127.0.0.1:8767').rstrip('/')
ORIGINS = ('http://127.0.0.1:8000', 'http://localhost:8000')  # only the Panda page may listen
MAX_FRAME = 1 << 20

app = FastAPI()


def read_exact(stream, count):
    data = stream.read(count)
    if len(data) != count:
        raise EOFError('The tracker closed the stream.')
    return data


def wakeups(stream):
    """One item for every result the tracker publishes, and every 3 s while it has none: the packets of its
    arm-target stream (a length, then that many bytes; track_preview.encode_frame). Their content is not used."""
    while True:
        size, = struct.unpack('<I', read_exact(stream, 4))
        if not 8 <= size <= MAX_FRAME:
            raise ValueError('The tracker sent a frame of an impossible size.')
        read_exact(stream, size)
        yield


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


def pose_packet(result, now):
    """What the page is sent for one tracker result (a line of its JSON output). `now`: ms on the tracker's clock.
    age_ms counts from the camera's exposure and received_age_ms from when the Mac had the decoded pictures,
    which is where the page's own viewer starts counting."""
    timing = result.get('host_timing_ms') or {}
    received = timing.get('pair_ready')
    if not isinstance(received, (int, float)):
        return dict(status='no_timing', sequence=result.get('sequence'))
    captured = timing.get('capture', received)
    ages = dict(sequence=result.get('sequence'), age_ms=round(now - captured, 1), received_age_ms=round(now - received, 1))
    # pose_estimate is the tracker's filtered hand in the native wide camera's frame, whether or not its own
    # workspace has been calibrated (that copy is under pose_estimate.workspace and is not read).
    pose = result.get('pose_estimate') or {}
    if not result.get('placement_method') or not pose.get('joints_mm') or not pose.get('palm_mm'):
        return dict(status='no_hand', **ages)
    return dict(status='tracking', joints_mm=pose['joints_mm'], palm_mm=pose['palm_mm'],
                orientation=pose.get('orientation'), model_rotation=pose.get('model_rotation'),
                confidence=(pose.get('confidence') or {}).get('position'), **ages)


def follow(deliver, stopped):
    """Read the tracker until `stopped` is set, calling deliver(packet) for every new result; retry when it is away."""
    while not stopped.is_set():
        try:
            offset = clock_offset()
            last = None
            with urlopen(TRACKER + '/playground/arm-targets', timeout=10) as stream:
                for _ in wakeups(stream):
                    if stopped.is_set():
                        return
                    with urlopen(TRACKER + '/pose.json', timeout=2) as reply:
                        body = reply.read()
                    if not body:
                        deliver(dict(status='waiting'))
                        continue
                    result = json.loads(body)
                    if result.get('sequence') == last:
                        continue
                    last = result.get('sequence')
                    deliver(pose_packet(result, 1000 * time.perf_counter() + offset))
        except (OSError, EOFError, ValueError) as error:
            deliver(dict(status='no_tracker', detail=str(error)))
            stopped.wait(.5)


@app.get('/api/health')
def health():
    return dict(ok=True, tracker=TRACKER)


@app.websocket('/ws')
async def websocket(ws: WebSocket):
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
        while True:  # the page sends nothing; this ends when it goes away
            await ws.receive_text()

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
