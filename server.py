"""Local FastAPI server: runs the 200 Hz physics loop and talks to the browser.

Endpoints
  GET  /api/model        meshes + geoms + workspace envelope, sent once at page load
  GET  /api/state        controller state, for observers/debugging (no control)
  GET  /api/health
  POST /api/recordings…  local session recording (video chunks + telemetry)
  WS   /ws               browser -> poses/commands, server -> state at ~200 Hz

Everything is loopback-only: origins other than the local page are rejected,
so an arbitrary website cannot command the robot.
"""
import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request, HTTPException
from starlette.concurrency import run_in_threadpool
from recording import RecordingStore
import hashlib
from fastapi.staticfiles import StaticFiles
from control import Controller
from resume import restore
ROOT=Path(__file__).parent
# One simulated robot per server process, shared by all websocket clients.
robot=Controller()
restore(robot,ROOT/'.runtime/resume.json')
# The websocket that enabled control. Only its disconnect pauses the robot,
# so opening an observer tab does not interfere.
control_owner=None
recordings=RecordingStore(ROOT/'recordings')
# Snapshot hashes once: editing files during development must not mislabel a
# running controller's recordings with source/model versions it has not loaded.
SOURCE_PATHS=['control.py','web/frames.js','web/hand-position.js','web/hand-orientation.js','filtering.py','ik.py','resume.py','web/tracking-metrics.js','scripts/model.py']
RUNTIME_SOURCES={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in SOURCE_PATHS}
RUNTIME_MODEL=hashlib.sha256((ROOT/'models/scene.xml').read_bytes()).hexdigest()
ALLOWED_ORIGINS=('http://127.0.0.1:8000','http://localhost:8000')

async def run():
    """Physics/control loop, one robot.step() per 5 ms of wall time."""
    # Absolute deadlines avoid losing a fraction of a millisecond every tick.
    # Catch up short scheduler delays, but never replay a long suspend backlog.
    deadline=time.perf_counter();window=deadline;steps=0
    while True:
        now=time.perf_counter()
        if now-deadline>.1:deadline=now
        caught=0
        # Up to 4 catch-up steps per wake if the event loop was late.
        while now>=deadline and caught<4:
            try:robot.step()
            except Exception as exc:
                # Fail safe: stop the arm and latch the error for the HUD.
                robot.enabled=False;robot.error=str(exc);robot.data.ctrl[:7]=0.;robot.joint_velocity_command[:]=0
            deadline+=robot.dt;steps+=1;caught+=1;now=time.perf_counter()
        # Measured servo rate, reported in the HUD.
        if now-window>=1.:
            robot.physics_hz=steps/(now-window);window=now;steps=0
        await asyncio.sleep(max(0,deadline-time.perf_counter()))
@asynccontextmanager
async def lifespan(app):
    task=asyncio.create_task(run())
    yield
    task.cancel()
app=FastAPI(lifespan=lifespan)
@app.get('/api/model')
def model():
    """Static geometry for the Three.js view: mesh vertex/face buffers plus initial geoms."""
    m=robot.model; meshes=[]
    for i in range(m.nmesh):
        a=m.mesh_vertadr[i]; n=m.mesh_vertnum[i]; f=m.mesh_faceadr[i]; k=m.mesh_facenum[i]
        meshes.append(dict(vertices=m.mesh_vert[a:a+n].ravel().tolist(),faces=m.mesh_face[f:f+k].ravel().tolist()))
    return dict(meshes=meshes,geoms=robot.scene(),workspace=robot.envelope.description)
@app.get('/api/health')
def health():return {'ok':True,'engine':'MuJoCo','dt':robot.dt}
@app.get('/api/state')
def state():return robot.state()
def recording_origin(request):
    """Recording endpoints write to disk, so they are restricted to the local page."""
    if request.headers.get('origin') not in ALLOWED_ORIGINS:
        raise HTTPException(403,'Local interface only')

@app.post('/api/recordings')
async def start_recording(request:Request):
    """Open a recording session, stamping it with everything needed to replay it later."""
    recording_origin(request)
    details=await request.json()
    details['workspace']=robot.envelope.description
    details['model_sha256']=RUNTIME_MODEL
    details['sources']=RUNTIME_SOURCES.copy()
    details['control_dt']=robot.dt
    details['actuator_units']={'arm':'joint velocity rad/s','gripper':'jaw displacement m'}
    details['initial_state']={k:v for k,v in robot.state().items() if k!='geoms'}
    details['calibration']=dict(center=robot.cal.center.tolist() if robot.cal.center is not None else None,radius=robot.cal.radius,ready=robot.cal.ready,active=robot.cal.active)
    try:return await run_in_threadpool(recordings.create,details)
    except ValueError as exc:raise HTTPException(400,str(exc))

@app.post('/api/recordings/{session}/video')
async def recording_video(session:str,seq:int,request:Request):
    """Append one ordered MediaRecorder chunk (idempotent on retry)."""
    recording_origin(request)
    payload=bytearray()
    async for chunk in request.stream():
        payload.extend(chunk)
        if len(payload)>16*1024*1024:raise HTTPException(413,'Video chunk exceeds 16 MiB')
    try:
        result=await run_in_threadpool(recordings.video,session,seq,bytes(payload))
        return dict(chunks=result['chunks'],bytes=result['bytes'])
    except ValueError as exc:raise HTTPException(409,str(exc))

@app.post('/api/recordings/{session}/events')
async def recording_events(session:str,request:Request):
    """Append a batch of telemetry events to events.jsonl."""
    recording_origin(request)
    body=await request.body()
    if len(body)>4*1024*1024:raise HTTPException(413,'Event batch too large')
    import json
    try:await run_in_threadpool(recordings.events,session,json.loads(body)['events'])
    except (ValueError,KeyError,TypeError) as exc:raise HTTPException(400,str(exc))
    return {'ok':True}

@app.post('/api/recordings/{session}/stop')
async def stop_recording(session:str,request:Request):
    recording_origin(request)
    try:return await run_in_threadpool(recordings.close,session)
    except ValueError as exc:raise HTTPException(404,str(exc))

@app.websocket('/ws')
async def websocket(ws:WebSocket):
    """Bidirectional control channel.

    Client -> server messages (JSON, by `type`):
      pose        {p:[x,y,z], r:[qx,qy,qz,qw], grip:0..1, clutch:bool, sent:ms}
      enable      {value:bool}   start/pause motion (needs a finished calibration)
      release     clutch released (finishes calibration even with no pose)
      reset       clear calibration and pause
      reset_block put the block back on the table
    Server -> client: the full controller state, every 5 ms.
    """
    global control_owner
    # Browser-local client only; prevents arbitrary websites commanding this process.
    if ws.headers.get('origin') not in ALLOWED_ORIGINS:
        await ws.close(code=1008); return
    await ws.accept()
    # Browser timestamp of the last pose received, echoed back for round-trip timing.
    sent=0.
    async def receive():
        nonlocal sent
        global control_owner
        while True:
            msg=await ws.receive_json()
            if msg.get('type')=='reset':
                robot.enabled=False;robot.cal=type(robot.cal)(robot.envelope);control_owner=None;continue
            if msg.get('type')=='reset_block':
                robot.reset_block();continue
            if msg.get('type')=='enable':
                robot.enabled=bool(msg.get('value')) and robot.cal.ready and not robot.cal.active
                control_owner=ws if robot.enabled else None
                continue
            if msg.get('type')=='release':
                if robot.cal.active:robot.cal.finish()
                continue
            if msg.get('type')!='pose':continue
            try:
                # Validate before it reaches the controller: shape, finiteness, non-degenerate quaternion.
                p=np.asarray(msg['p'],float);r=np.asarray(msg['r'],float);g=float(msg['grip'])
                if p.shape!=(3,) or r.shape!=(4,) or not np.all(np.isfinite(np.r_[p,r,g])) or np.linalg.norm(r)<.1:continue
                robot.pose(p,r,g,bool(msg.get('clutch')),sample_time=float(msg['sent'])/1000 if msg.get('sent') else None)
                sent=float(msg.get('sent',0))
            except (KeyError,TypeError,ValueError):continue
    async def send():
        while True:
            state=robot.state();state['sent']=sent
            await ws.send_json(state);await asyncio.sleep(.005)
    tasks=[asyncio.create_task(receive()),asyncio.create_task(send())]
    try:
        done,_=await asyncio.wait(tasks,return_when=asyncio.FIRST_COMPLETED)
        for t in done:t.result()
    except WebSocketDisconnect:pass
    finally:
        # Losing the controlling page pauses the robot; observers do not.
        if control_owner is ws:
            robot.enabled=False;control_owner=None
        for t in tasks:t.cancel()
# Static files: node_modules for three/mediapipe, web/ for the app itself.
app.mount('/deps',StaticFiles(directory=ROOT/'node_modules'),name='deps')
app.mount('/',StaticFiles(directory=ROOT/'web',html=True),name='web')
