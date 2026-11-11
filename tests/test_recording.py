"""recording.RecordingStore and /api/recordings tests."""
import json
import pytest
from recording import RecordingStore

def test_video_is_saved_continuously_with_ordered_idempotent_chunks(tmp_path):
 # Guards: identical chunk retries are no-ops; gaps, changed retries, writes after close and bad ids are rejected.
 store=RecordingStore(tmp_path);meta=store.create({'mime':'video/webm'});session=meta['session']
 store.video(session,0,b'first');store.video(session,0,b'first')
 store.video(session,1,b'second')
 assert (tmp_path/session/'camera.webm').read_bytes()==b'firstsecond'
 with pytest.raises(ValueError):store.video(session,3,b'outoforder')
 with pytest.raises(ValueError):store.video(session,0,b'different')
 store.events(session,[{'type':'tracking','browser_ms':12,'landmarks':[]}])
 assert json.loads((tmp_path/session/'events.jsonl').read_text())['type']=='tracking'
 closed=store.close(session);assert closed['closed'] and closed['chunks']==2
 with pytest.raises(ValueError):store.video(session,2,b'closed')
 with pytest.raises(ValueError):store.folder('../escape')

def test_recording_http_api_saves_video_and_robot_telemetry(tmp_path,monkeypatch):
 # Guards: the HTTP API requires a local Origin header and round-trips start/video/events/stop.
 from fastapi.testclient import TestClient
 import server
 monkeypatch.setattr(server,'recordings',RecordingStore(tmp_path))
 headers={'origin':'http://localhost:8000'}
 with TestClient(server.app) as client:
  assert client.post('/api/recordings',json={'mime':'video/webm'}).status_code==403
  start=client.post('/api/recordings',json={'mime':'video/webm'},headers=headers)
  assert start.status_code==200
  session=start.json()['session']
  assert client.post(f'/api/recordings/{session}/video?seq=0',content=b'webm',headers=headers).status_code==200
  assert client.post(f'/api/recordings/{session}/events',json={'events':[{'type':'robot','state':{'target':[0,0,0]}}]},headers=headers).status_code==200
  assert client.post(f'/api/recordings/{session}/stop',headers=headers).json()['closed']

def test_recording_start_retry_reuses_session_and_does_not_overwrite_video(tmp_path):
 # Guards: a retried create with the same idempotency key returns the same session without truncating video.
 import uuid
 store=RecordingStore(tmp_path);details={'mime':'video/webm','idempotency_key':str(uuid.uuid4())}
 first=store.create(details);store.video(first['session'],0,b'video')
 second=store.create(details)
 assert first['session']==second['session'] and second['chunks']==1
 assert (tmp_path/first['session']/'camera.webm').read_bytes()==b'video'
