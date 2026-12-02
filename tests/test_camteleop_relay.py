"""The relay against a stand-in for the cam-teleop tracker's two endpoints."""
import json
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import camteleop_relay


def encode(packet):
    # As track_preview.encode_frame in cam-teleop: lengths, then JSON padded to four bytes.
    meta = json.dumps(packet, separators=(',', ':')).encode()
    meta += b' ' * (-len(meta) % 4)
    return struct.pack('<III', 8 + len(meta), len(meta), 0) + meta


class Tracker(BaseHTTPRequestHandler):
    skew = 5_000_000.  # its clock is not ours

    def clock(self):
        return 1000 * time.perf_counter() + self.skew

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        if self.path == '/playground/clock':
            self.wfile.write(json.dumps(self.clock()).encode())
            return
        assert self.path == '/playground/arm-targets'
        self.wfile.write(encode(dict(status='waiting')))
        for i in range(3):
            self.wfile.write(encode(dict(status='tracking', position=[i, 2, 3], orientation=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                                         frame='camera', generation=None, sample_ms=33. * i,
                                         capture_host_ms=self.clock() - 40)))
            self.wfile.flush()
            time.sleep(.05)

    def log_message(self, *args):
        pass


@pytest.fixture
def tracker(monkeypatch):
    server = ThreadingHTTPServer(('127.0.0.1', 0), Tracker)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(camteleop_relay, 'TRACKER', f'http://127.0.0.1:{server.server_port}')
    yield server
    server.shutdown()
    server.server_close()


def test_poses_reach_the_page_with_their_age(tracker):
    with TestClient(camteleop_relay.app).websocket_connect('/ws', headers={'origin': 'http://127.0.0.1:8000'}) as ws:
        seen = []
        while len(seen) < 8 and not (seen and seen[-1]['status'] == 'no_tracker'):
            seen.append(ws.receive_json())
    poses = [packet for packet in seen if packet['status'] == 'tracking']
    assert poses and poses[-1]['position'] == [2, 2, 3]  # the newest is never skipped
    # 40 ms old when sent, measured across the two clocks.
    assert all(35 < packet['age_ms'] < 140 for packet in poses)
    # The stand-in closes its stream after three poses: the page is told the tracker is away.
    assert seen[-1]['status'] == 'no_tracker'


def test_other_pages_are_refused(tracker):
    with pytest.raises(WebSocketDisconnect):
        with TestClient(camteleop_relay.app).websocket_connect('/ws', headers={'origin': 'http://example.com'}):
            pass


def test_calibration_steps_are_passed_to_the_tracker(monkeypatch):
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    seen = []

    class Tracker(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append((self.path, self.headers.get('X-Capture-Stage'), self.headers.get('Origin')))
            refused = self.path == '/calibration/capture' and self.headers.get('X-Capture-Stage') == 'forward'
            body = b'Show your right hand in both cameras, then press Space.' if refused else b'{"stage": "center", "message": ""}'
            self.send_response(409 if refused else 200)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(('127.0.0.1', 0), Tracker)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(camteleop_relay, 'TRACKER', f'http://127.0.0.1:{server.server_port}')
    try:
        assert camteleop_relay.calibrate('start') == dict(stage='center', message='')
        assert camteleop_relay.calibrate('capture', 'center')['stage'] == 'center'
        assert camteleop_relay.calibrate('capture', 'forward') == dict(error='Show your right hand in both cameras, then press Space.')
        # No Origin header goes out: the tracker only accepts its own page's or none.
        assert seen == [('/calibration/start', None, None), ('/calibration/capture', 'center', None), ('/calibration/capture', 'forward', None)]
        import pytest
        with pytest.raises(ValueError):
            camteleop_relay.calibrate('reboot')
    finally:
        server.shutdown()
    monkeypatch.setattr(camteleop_relay, 'TRACKER', 'http://127.0.0.1:9')
    assert camteleop_relay.calibrate('start') == dict(error='The tracker did not answer.')
