"""Append-only, loopback-local debug recordings. Video is durable per chunk."""
from datetime import datetime,timezone
import hashlib,json,re,threading,time,uuid
from pathlib import Path

class RecordingStore:
    def __init__(self,root):
        self.root=Path(root);self.lock=threading.Lock()
    def folder(self,session):
        if not re.fullmatch('[0-9a-f]{32}',session):raise ValueError('Invalid session id')
        path=self.root/session
        if not (path/'metadata.json').is_file():raise ValueError('Recording not found')
        return path
    def save_meta(self,path,meta):
        temporary=path/'metadata.tmp';temporary.write_text(json.dumps(meta,indent=2)+'\n');temporary.replace(path/'metadata.json')
    def create(self,details):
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
        with self.lock:
            path=self.folder(session);meta=json.loads((path/'metadata.json').read_text())
            digest=hashlib.sha256(payload).hexdigest()
            index=path/'chunks.jsonl'
            records=[json.loads(line) for line in index.read_text().splitlines()] if index.exists() else []
            if seq<len(records):
                if records[seq]['sha256']!=digest:raise ValueError('Chunk retry content differs')
                return meta
            if meta['closed'] or seq!=len(records):raise ValueError('Out-of-order or closed recording')
            # Recover an interrupted append from the last indexed byte boundary.
            expected=sum(r['bytes'] for r in records)
            with (path/meta['video']).open('ab') as video:
                video.truncate(expected);video.write(payload);video.flush()
            with index.open('a') as f:f.write(json.dumps(dict(seq=seq,bytes=len(payload),sha256=digest,received_ns=time.time_ns()))+'\n');f.flush()
            meta.update(chunks=seq+1,bytes=expected+len(payload));self.save_meta(path,meta)
            return meta
    def events(self,session,events):
        if len(events)>500:raise ValueError('Too many events in batch')
        with self.lock:
            path=self.folder(session)
            with (path/'events.jsonl').open('a') as f:
                for event in events:f.write(json.dumps(dict(received_ns=time.time_ns(),**event),allow_nan=False)+'\n')
                f.flush()
    def close(self,session):
        with self.lock:
            path=self.folder(session);meta=json.loads((path/'metadata.json').read_text());meta.update(closed=True,closed_utc=datetime.now(timezone.utc).isoformat());self.save_meta(path,meta)
        return meta
