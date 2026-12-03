"""The relay against a stand-in for the cam-teleop tracker's three endpoints."""
import json
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import camteleop_relay

JOINTS = [[float(i), 2., 600.] for i in range(21)]


def result(sequence, clock, hand=True):
    # The parts of one line of track.py's output that the relay reads.
    line = dict(sequence=sequence, pts=[[sequence, 60], [sequence, 60]], wide_index=0, methods={},
                host_timing_ms=dict(capture=clock - 70, pair_ready=clock - 40, track_end=clock))
    if hand:
        line.update(placement_method='classical', pose_estimate=dict(
            valid=True, palm_mm=[sequence, 2., 600.], joints_mm=JOINTS, orientation=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            confidence=dict(position='supported', orientation='supported'),
            workspace=dict(palm_mm=[9., 9., 9.], joints_mm=[[9., 9., 9.]] * 21)))
    return line


class Tracker(BaseHTTPRequestHandler):
    skew = 5_000_000.  # its clock is not ours
    latest = b''

    def clock(self):
        return 1000 * time.perf_counter() + self.skew

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        if self.path == '/playground/clock':
            self.wfile.write(json.dumps(self.clock()).encode())
        elif self.path == '/pose.json':
            self.wfile.write(Tracker.latest)
        else:
            assert self.path == '/playground/arm-targets'
            wake = struct.pack('<III', 8 + 20, 20, 0) + b'{"status":"waiting"}'  # as track_preview.encode_frame
            self.wfile.write(wake)  # before any camera frame
            self.wfile.flush()
            time.sleep(.05)
            for sequence in (1, 2, 2, 3):  # a wake-up without a new result (the tracker's 3 s tick) is not a pose
                Tracker.latest = json.dumps(result(sequence, self.clock(), hand=sequence != 2)).encode()
                self.wfile.write(wake)
                self.wfile.flush()
                time.sleep(.05)

    def log_message(self, *args):
        pass


@pytest.fixture
def tracker(monkeypatch):
    Tracker.latest = b''
    server = ThreadingHTTPServer(('127.0.0.1', 0), Tracker)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(camteleop_relay, 'TRACKER', f'http://127.0.0.1:{server.server_port}')
    yield server
    server.shutdown()
    server.server_close()


def test_poses_reach_the_page_with_their_ages(tracker):
    with TestClient(camteleop_relay.app).websocket_connect('/ws', headers={'origin': 'http://127.0.0.1:8000'}) as ws:
        seen = []
        while len(seen) < 8 and not (seen and seen[-1]['status'] == 'no_tracker'):
            seen.append(ws.receive_json())
    assert seen[0] == dict(status='waiting')
    poses = [packet for packet in seen if packet['status'] == 'tracking']
    # The newest is never skipped, and the hand is the camera-frame one, not the tracker's calibrated workspace copy.
    assert poses[-1]['sequence'] == 3 and poses[-1]['palm_mm'] == [3, 2., 600.] and poses[-1]['joints_mm'] == JOINTS
    assert poses[-1]['confidence'] == 'supported'
    # 70 ms from exposure and 40 ms from the pictures reaching the Mac when published, across the two clocks.
    for packet in poses:
        assert 65 < packet['age_ms'] < 170 and packet['age_ms'] - packet['received_age_ms'] == pytest.approx(30, abs=.2)
    # Camera frames without a hand still say how old they are, and each result is passed on once.
    assert [packet['sequence'] for packet in seen if 'sequence' in packet] in ([1, 2, 3], [2, 3], [1, 3], [3])
    assert all('joints_mm' not in packet for packet in seen if packet['status'] == 'no_hand')
    # The stand-in closes its stream: the page is told the tracker is away.
    assert seen[-1]['status'] == 'no_tracker'


def test_a_result_without_timing_is_not_a_pose():
    line = result(4, 1000.)
    del line['host_timing_ms']
    assert camteleop_relay.pose_packet(line, 1000.) == dict(status='no_timing', sequence=4)
    assert camteleop_relay.pose_packet(result(5, 1000.), 1010.)['received_age_ms'] == 50.


def test_other_pages_are_refused(tracker):
    with pytest.raises(WebSocketDisconnect):
        with TestClient(camteleop_relay.app).websocket_connect('/ws', headers={'origin': 'http://example.com'}):
            pass
