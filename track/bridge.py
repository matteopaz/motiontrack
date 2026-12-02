"""Phone to browser: relays the iPhone's front depth camera over USB and serves the tracking page.

    STEREO_TOKEN=<the app's token> .venv/bin/uvicorn bridge:app --app-dir track --port 8010
    REPLAY=recordings/track/<name>/packets.bin .venv/bin/uvicorn bridge:app --app-dir track --port 8011

The phone app (ios/StereoBridge.swift) listens on its port 8766 and sends one packet per frame:
metadata JSON, a JPEG, then the distance of every pixel in metres as 16-bit floats. The page asks for
frames one at a time over a WebSocket, so it always gets the newest and never falls behind.
A recording keeps every packet and every tracking result the page reports, for offline checks; REPLAY plays
one back in a loop in place of the phone, so a change to the tracking can be tried on the same frames.
"""
import asyncio
import json
import os
import plistlib
import socket
import struct
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RECORDINGS = ROOT / 'recordings' / 'track'
PHONE_PORT = 8766
DEPTH_CAMERA = b'\x02'  # control byte: switch the app from the rear pair to the front depth camera
MAX_PACKET = 8 * 1024 * 1024


def read_exact(stream, count):
    data = stream.read(count)
    if len(data) != count:
        raise EOFError('The phone disconnected.')
    return data


def mux(stream, **request):
    """One request to macOS's usbmuxd, which carries TCP connections to a USB iPhone."""
    payload = plistlib.dumps(dict(ClientVersionString='motiontrack', ProgName='motiontrack', **request))
    stream.write(struct.pack('<IIII', 16 + len(payload), 1, 8, 1) + payload)
    stream.flush()
    length, _, _, _ = struct.unpack('<IIII', read_exact(stream, 16))
    return plistlib.loads(read_exact(stream, length - 16))


class Phone:
    """Keeps the newest packet from the phone and, while recording, writes every packet to disk."""

    def __init__(self):
        self.packet = None
        self.count = 0
        self.received = 0.
        self.status = 'Starting.'
        self.changed = None
        self.loop = None
        self.recording = None
        self.lock = threading.Lock()

    def start(self, loop, token, serial, replay=None):
        self.loop = loop
        self.changed = asyncio.Event()
        target, args = (self.replay, (replay,)) if replay else (self.run, (token, serial))
        threading.Thread(target=target, args=args, daemon=True).start()

    def replay(self, path):
        self.status = f'Replaying {path}.'
        while True:
            with open(path, 'rb') as file:
                first = start = None
                while header := file.read(12):
                    stamp, size = struct.unpack('<dI', header)
                    packet = file.read(size)
                    if first is None:
                        first, start = stamp, time.monotonic()
                    time.sleep(max(0, start + stamp - first - time.monotonic()))
                    self.loop.call_soon_threadsafe(self.publish, packet, time.monotonic())

    def run(self, token, serial):
        while True:
            try:
                self.read(token, serial)
            except (OSError, EOFError, ValueError) as error:
                self.status = str(error)
                time.sleep(1)

    def read(self, token, serial):
        with socket.socket(socket.AF_UNIX) as sock:
            sock.settimeout(5)
            sock.connect('/var/run/usbmuxd')
            with sock.makefile('rwb') as stream:
                devices = [d for d in mux(stream, MessageType='ListDevices')['DeviceList']
                           if d['Properties'].get('ConnectionType') == 'USB'
                           and serial in (None, d['Properties']['SerialNumber'])]
                if not devices:
                    raise ConnectionError('No iPhone on USB.')
                reply = mux(stream, MessageType='Connect', DeviceID=devices[0]['DeviceID'],
                            PortNumber=socket.htons(PHONE_PORT))
                if reply.get('Number') != 0:
                    raise ConnectionError('The phone is connected but Stereo Bridge is not streaming.')
                stream.write(token.encode() + b'\n' + DEPTH_CAMERA)
                stream.flush()
                self.status = 'Connected.'
                while True:
                    size, = struct.unpack('>I', read_exact(stream, 4))
                    if not 16 <= size <= MAX_PACKET:
                        raise ValueError('The phone sent a packet of an impossible size.')
                    packet = read_exact(stream, size)
                    now = time.monotonic()
                    with self.lock:
                        if self.recording:
                            self.recording['packets'].write(struct.pack('<dI', now, size) + packet)
                    self.loop.call_soon_threadsafe(self.publish, packet, now)

    def publish(self, packet, now):
        self.packet, self.received = packet, now
        self.count += 1
        changed, self.changed = self.changed, asyncio.Event()
        changed.set()


phone = Phone()
app = FastAPI()


@app.on_event('startup')
async def startup():
    token, replay = os.environ.get('STEREO_TOKEN', ''), os.environ.get('REPLAY')
    if not token and not replay:
        raise RuntimeError('Set STEREO_TOKEN to the token saved in the Stereo Bridge app.')
    phone.start(asyncio.get_running_loop(), token, os.environ.get('PHONE_UDID'), replay)


@app.middleware('http')
async def fresh_sources(request, call_next):
    response = await call_next(request)
    if not request.url.path.startswith('/deps/'):
        response.headers['Cache-Control'] = 'no-cache'
    return response


@app.get('/api/status')
def status():
    return dict(status=phone.status, packets=phone.count, recording=phone.recording and phone.recording['name'],
                age_ms=None if phone.packet is None else round(1000 * (time.monotonic() - phone.received)))


@app.get('/api/packet')
def packet():
    """The newest packet as the phone sent it, for looking at a frame outside the page."""
    if phone.packet is None:
        raise HTTPException(404, 'No packet yet.')
    return Response(phone.packet, media_type='application/octet-stream')


@app.websocket('/frames')
async def frames(socket: WebSocket):
    """The page sends 'next' when it can take a frame, and a JSON line for each frame it has tracked."""
    await socket.accept()
    sent = 0
    try:
        while True:
            text = await socket.receive_text()
            if text != 'next':
                with phone.lock:
                    if phone.recording:
                        phone.recording['results'].write(text + '\n')
                continue
            while phone.count == sent:
                await phone.changed.wait()
            sent = phone.count
            age = 1000 * (time.monotonic() - phone.received)
            await socket.send_bytes(struct.pack('<d', age) + phone.packet)
    except WebSocketDisconnect:
        pass


def stop_recording():
    with phone.lock:
        recording, phone.recording = phone.recording, None
    if recording:
        recording['packets'].close()
        recording['results'].close()
    return recording


@app.post('/api/record/start')
def record_start():
    stop_recording()
    name = time.strftime('%Y%m%d-%H%M%S')
    folder = RECORDINGS / name
    folder.mkdir(parents=True)
    recording = dict(name=name, folder=folder, packets=open(folder / 'packets.bin', 'wb'),
                     results=open(folder / 'results.jsonl', 'w'))
    with phone.lock:
        phone.recording = recording
    return dict(name=name)


@app.post('/api/record/stop')
def record_stop():
    recording = stop_recording()
    return dict(name=recording and recording['name'])


@app.put('/api/record/{name}/{file}')
async def record_file(name: str, file: str, request: Request):
    """Save a small file (a summary or a picture) next to a recording."""
    folder = RECORDINGS / name
    if not folder.is_dir() or Path(file).name != file or Path(name).name != name:
        raise HTTPException(404)
    (folder / file).write_bytes(await request.body())
    return Response(status_code=204)


app.mount('/deps', StaticFiles(directory=ROOT / 'node_modules'), name='deps')
app.mount('/shared', StaticFiles(directory=ROOT / 'web'), name='shared')
app.mount('/assets', StaticFiles(directory=ROOT / 'web' / 'assets'), name='assets')  # the detector's model
app.mount('/', StaticFiles(directory=HERE / 'web', html=True), name='page')
