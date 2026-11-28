import asyncio
import math
import time
from contextlib import asynccontextmanager
from pathlib import Path
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request, HTTPException
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool
from recording import RecordingStore
import hashlib
from fastapi.staticfiles import StaticFiles
from control import Controller, ManualGain
from calibration import BoxCalibration
from resume import restore
ROOT=Path(__file__).parent
robot=Controller()
restore(robot,ROOT/'.runtime/resume.json')
control_owner=None
calibration_owner=None
recordings=RecordingStore(ROOT/'recordings')
# Snapshot hashes once: editing files during development must not mislabel a
# running controller's recordings with source/model versions it has not loaded.
SOURCE_PATHS = [
    'server.py', 'control.py', 'calibration.py', 'workspace.py', 'filtering.py', 'ik.py', 'resume.py', 'scripts/model.py',
    'web/index.html', 'web/style.css', 'web/app.js', 'web/calibration-capture.js', 'web/mesh-hand.js',
    'web/tracker.js', 'web/frames.js', 'web/hand-position.js',
    'web/hand-orientation.js', 'web/hand-pose.js', 'web/tracking-metrics.js', 'web/recording.js',
]
RUNTIME_SOURCES={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in SOURCE_PATHS}
RUNTIME_MODEL=hashlib.sha256((ROOT/'models/scene.xml').read_bytes()).hexdigest()
async def run(app):
    # Absolute deadlines avoid losing a fraction of a millisecond every tick.
    # Catch up short scheduler delays, but never replay a long suspend backlog.
    deadline=time.perf_counter();window=deadline;steps=0
    while True:
        now=time.perf_counter()
        if now-deadline>.1:deadline=now
        caught=0
        while now>=deadline and caught<4:
            try:robot.step()
            except Exception as exc:
                robot.enabled=False;robot.error=str(exc);robot.data.ctrl[:7]=0.;robot.joint_velocity_command[:]=0
            deadline+=robot.dt;steps+=1;caught+=1;now=time.perf_counter()
        if now-window>=1.:
            robot.physics_hz=steps/(now-window);window=now;steps=0
        if caught:
            # All subscribers see the newest completed physics tick. Catch-up
            # steps coalesce and sending never delays the servo loop.
            app.state.tick += 1
            app.state.ready.set()
            app.state.ready = asyncio.Event()
        await asyncio.sleep(max(0,deadline-time.perf_counter()))
@asynccontextmanager
async def lifespan(app):
    app.state.tick = 0
    app.state.ready = asyncio.Event()
    task=asyncio.create_task(run(app))
    yield
    task.cancel()
app=FastAPI(lifespan=lifespan)

@app.middleware('http')
async def revalidate_frontend(request, call_next):
    response = await call_next(request)
    path = request.url.path
    if path in ('/', '/hand', '/hand/', '/index.html') or (not path.startswith('/deps/') and path.endswith(('.js', '.css', '.html'))):
        response.headers['Cache-Control'] = 'no-cache'
    return response

@app.get('/hand', include_in_schema=False)
@app.get('/hand/', include_in_schema=False)
def hand_view(request: Request):
    page = 'stereo-hand.html' if 'stereo' in request.query_params else 'index.html'
    return FileResponse(ROOT/'web'/page)

@app.get('/api/model')
def model(view: str = 'robot'):
    bounds = robot.front_workspace.description
    if view == 'hand':
        return {'control_workspace': bounds}
    m=robot.model; meshes=[]
    for i in range(m.nmesh):
        a=m.mesh_vertadr[i]; n=m.mesh_vertnum[i]; f=m.mesh_faceadr[i]; k=m.mesh_facenum[i]
        meshes.append(dict(vertices=m.mesh_vert[a:a+n].ravel().tolist(),faces=m.mesh_face[f:f+k].ravel().tolist()))
    return dict(meshes=meshes, geoms=robot.scene(), workspace=robot.envelope.description,
                control_workspace=bounds)
@app.get('/api/health')
def health():return {'ok':True,'engine':'MuJoCo','dt':robot.dt}
@app.get('/api/state')
def state():return robot.state()
def recording_origin(request):
    if request.headers.get('origin') not in ('http://127.0.0.1:8000','http://localhost:8000'):
        raise HTTPException(403,'Local interface only')

@app.post('/api/recordings')
async def start_recording(request:Request):
    recording_origin(request)
    details=await request.json()
    details['workspace']=robot.envelope.description
    details['model_sha256']=RUNTIME_MODEL
    details['sources']=RUNTIME_SOURCES.copy()
    details['control_dt']=robot.dt
    details['actuator_units']={'arm':'joint velocity rad/s','gripper':'jaw displacement m'}
    details['initial_state'] = robot.state(include_geoms=False)
    details['calibration'] = robot.calibration_description()
    try:return await run_in_threadpool(recordings.create,details)
    except ValueError as exc:raise HTTPException(400,str(exc))

@app.post('/api/recordings/{session}/video')
async def recording_video(session:str,seq:int,request:Request):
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
    global control_owner, calibration_owner
    # Browser-local client only; prevents arbitrary websites commanding this process.
    if ws.headers.get('origin') not in ('http://127.0.0.1:8000','http://localhost:8000'):
        await ws.close(code=1008); return
    await ws.accept()
    sent=0.
    include_geoms = ws.query_params.get('view') != 'hand'
    async def receive():
        nonlocal sent
        global control_owner, calibration_owner
        while True:
            msg=await ws.receive_json()
            if not isinstance(msg, dict):
                continue
            if control_owner not in (None, ws) or calibration_owner not in (None, ws):
                continue
            kind = msg.get('type')
            if kind == 'reset':
                robot.reset_calibration()
                control_owner=calibration_owner=None
                continue
            if kind == 'calibration_start':
                robot.start_guided_calibration()
                control_owner = None
                calibration_owner = ws
                continue
            if kind == 'calibration_cancel':
                if robot.guided_calibrating and calibration_owner is ws:
                    robot.cancel_guided_calibration()
                    calibration_owner = None
                continue
            if kind == 'calibration_fit':
                if calibration_owner is ws and robot.fit_guided_calibration(msg.get('anchors'), msg.get('hand')):
                    calibration_owner = None
                continue
            if kind == 'stereo_setup':
                robot.enabled = False
                robot.reset_calibration()
                robot.last_seen = 0.
                control_owner = None
                continue
            if kind == 'spatial_gain':
                try:
                    gain = float(msg.get('gain'))
                    if not math.isfinite(gain) or not .1 <= gain <= 4: continue
                    if isinstance(robot.cal, ManualGain) and control_owner is ws and robot.last_input_position is not None:
                        # Reanchor at the current target to avoid a jump as gain changes.
                        robot.cal.output_center = robot.cal.map(robot.last_input_position)
                        robot.cal.center = robot.last_input_position.copy()
                        robot.cal.gain = gain
                except (TypeError, ValueError): pass
                continue
            if kind == 'enable':
                if msg.get('stereo') and msg.get('value'):
                    try:
                        gain = float(msg.get('gain'))
                        if not math.isfinite(gain) or not .1 <= gain <= 4: continue
                        if time.monotonic() - robot.last_seen >= robot.tracking_timeout or robot.last_input_position is None: continue
                        robot.cal = ManualGain(robot.last_input_position, robot.last_input_rotation,
                            robot.data.site('tcp').xpos, robot.data.site('tcp').xmat.reshape(3,3), robot.front_workspace, gain)
                        robot.calibration_hand = robot.last_input_hand
                        robot.pose_filter.reset()
                    except (TypeError, ValueError): continue
                fresh = time.monotonic() - robot.last_seen < robot.tracking_timeout
                robot.enabled = (bool(msg.get('value')) and robot.cal.ready and not robot.calibrating
                                 and (fresh or not isinstance(robot.cal, BoxCalibration)))
                control_owner=ws if robot.enabled else None
                continue
            if kind == 'release':
                if robot.cal.active:
                    robot.cal.finish()
                    calibration_owner = None
                continue
            if kind == 'tracking_lost':
                robot.last_seen=0.
                continue
            if kind != 'pose':continue
            try:
                p=np.asarray(msg['p'],float);r=np.asarray(msg['r'],float);g=float(msg['grip'])
                if p.shape!=(3,) or r.shape!=(4,) or not np.all(np.isfinite(np.r_[p,r,g])) or np.linalg.norm(r)<.1:continue
                stamp=float(msg.get('sent',0))
                if not math.isfinite(stamp) or stamp<0 or (stamp and stamp<sent):
                    continue
                clutch=bool(msg.get('clutch'))
                robot.pose(p, r, g, clutch, sample_time=stamp/1000 if stamp else None, hand=msg.get('hand'))
                calibration_owner = ws if robot.calibrating else None
                sent=stamp
            except (KeyError,TypeError,ValueError):continue
    async def send():
        tick = -1
        while True:
            if tick == app.state.tick:
                await app.state.ready.wait()
            tick = app.state.tick
            state=robot.state(include_geoms=include_geoms);state['sent']=sent
            state['calibration_owner'] = calibration_owner is ws
            await ws.send_json(state)
    tasks=[asyncio.create_task(receive()),asyncio.create_task(send())]
    try:
        done,_=await asyncio.wait(tasks,return_when=asyncio.FIRST_COMPLETED)
        for t in done:t.result()
    except WebSocketDisconnect:pass
    finally:
        if control_owner is ws:
            robot.enabled=False;control_owner=None
        if calibration_owner is ws:
            if robot.guided_calibrating:
                robot.cancel_guided_calibration()
            robot.cal.active=False;calibration_owner=None
        for t in tasks:t.cancel()
app.mount('/deps',StaticFiles(directory=ROOT/'node_modules'),name='deps')
app.mount('/',StaticFiles(directory=ROOT/'web',html=True),name='web')
