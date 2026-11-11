"""Append-only, loopback-local debug recordings. Video is durable per chunk.

Pipeline position: the browser's DebugRecording (web/recording.js) POSTs to
server.py's /api/recordings endpoints, which delegate to RecordingStore.
Each session lives in `<root>/<32-hex session id>/`:
  metadata.json  session info + running chunk/byte totals (atomically replaced)
  camera.webm|mp4  concatenated MediaRecorder chunks
  chunks.jsonl   one line per accepted chunk: seq, bytes, sha256, received_ns
  events.jsonl   telemetry events, each stamped with server received_ns
"""
from datetime import datetime,timezone
import hashlib,json,re,threading,time,uuid
from pathlib import Path

class RecordingStore:
    """Filesystem-backed session store; a single lock serializes all writes."""
    def __init__(self,root):
        self.root=Path(root);self.lock=threading.Lock()
    def folder(self,session):
        """Return the folder of an existing session, or raise ValueError.

        The strict hex regex also prevents path traversal (e.g. '../x').
        """
        if not re.fullmatch('[0-9a-f]{32}',session):raise ValueError('Invalid session id')
        path=self.root/session
        if not (path/'metadata.json').is_file():raise ValueError('Recording not found')
        return path
    def save_meta(self,path,meta):
        """Write metadata.json atomically (temp file + rename) so it is never torn."""
        temporary=path/'metadata.tmp';temporary.write_text(json.dumps(meta,indent=2)+'\n');temporary.replace(path/'metadata.json')
    def create(self,details):
        """Start a session from client `details` (mime, camera settings, ...).

        If `details['idempotency_key']` (a UUID) is given, the session id is
        derived from it, so a retried start request returns the existing
        session's metadata instead of creating a new one or truncating video.
        """
        session=uuid.UUID(details['idempotency_key']).hex if details.get('idempotency_key') else uuid.uuid4().hex
        path=self.root/session
        if (path/'metadata.json').exists():return json.loads((path/'metadata.json').read_text())
        path.mkdir(parents=True,exist_ok=True)
        mime=details.get('mime','video/webm')
        if not mime.startswith(('video/webm','video/mp4')):raise ValueError('Unsupported recording container')
        meta=dict(session=session,created_utc=datetime.now(timezone.utc).isoformat(),mime=mime,video='camera.mp4' if mime.startswith('video/mp4') else 'camera.webm',chunks=0,bytes=0,closed=False,details=details)
        with self.lock:self.save_meta(path,meta)
        return meta
    def video(self,session,seq,payload):
        """Append video chunk number `seq` (bytes `payload`); return updated metadata.

        Idempotent: re-sending an already stored seq with identical content
        (same sha256) is a no-op, so the browser can safely retry uploads.
        A retry with different content, a gap in seq, or a closed session
        raises ValueError.
        """
        with self.lock:
            path=self.folder(session);meta=json.loads((path/'metadata.json').read_text())
            digest=hashlib.sha256(payload).hexdigest()
            index=path/'chunks.jsonl'
            records=[json.loads(line) for line in index.read_text().splitlines()] if index.exists() else []
            # chunks.jsonl is the source of truth: a seq already indexed was
            # fully written before, so only verify it matches.
            if seq<len(records):
                if records[seq]['sha256']!=digest:raise ValueError('Chunk retry content differs')
                return meta
            if meta['closed'] or seq!=len(records):raise ValueError('Out-of-order or closed recording')
            # Recover an interrupted append from the last indexed byte boundary.
            # The video file is written before the index line, so a crash can
            # leave unindexed trailing bytes; truncating to the indexed total
            # discards them before this chunk is (re)appended.
            expected=sum(r['bytes'] for r in records)
            with (path/meta['video']).open('ab') as video:
                video.truncate(expected);video.write(payload);video.flush()
            with index.open('a') as f:f.write(json.dumps(dict(seq=seq,bytes=len(payload),sha256=digest,received_ns=time.time_ns()))+'\n');f.flush()
            meta.update(chunks=seq+1,bytes=expected+len(payload));self.save_meta(path,meta)
            return meta
    def events(self,session,events):
        """Append a batch (<= 500) of JSON telemetry events to events.jsonl.

        allow_nan=False rejects NaN/Infinity so the file stays strict JSON.
        """
        if len(events)>500:raise ValueError('Too many events in batch')
        with self.lock:
            path=self.folder(session)
            with (path/'events.jsonl').open('a') as f:
                for event in events:f.write(json.dumps(dict(received_ns=time.time_ns(),**event),allow_nan=False)+'\n')
                f.flush()
    def close(self,session):
        """Mark the session closed (no more video chunks accepted); return metadata."""
        with self.lock:
            path=self.folder(session);meta=json.loads((path/'metadata.json').read_text());meta.update(closed=True,closed_utc=datetime.now(timezone.utc).isoformat());self.save_meta(path,meta)
        return meta
