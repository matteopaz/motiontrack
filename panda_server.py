"""WebSocket front for PandaSim. Run with `npm run panda` (port 8001, `.venv-panda`).

The page is served by the main server on port 8000 (`/panda.html`); this
process only simulates. One page controls the arm at a time.
"""
import asyncio
import os
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from panda_sim import TASKS, PandaSim

# The page is served on 8000 from the main checkout and on 8100 from a second worktree.
ORIGINS = tuple(f'http://{host}:{port}' for host in ('127.0.0.1', 'localhost') for port in (8000, 8100))
# Stop following if the page stops sending poses (tab hidden, crash, network).
POSE_TIMEOUT = .25

# PANDA_TASK picks the starting task, for running one process per task.
sim = PandaSim(os.environ.get('PANDA_TASK', 'Blocks'))
owner = None
last_pose = 0.


async def run(app):
    deadline = time.perf_counter()
    while True:
        period = 1 / sim.rate  # 20 Hz on the benchmark tasks, faster under our controller
        now = time.perf_counter()
        if now - deadline > 4 * period:
            deadline = now
        # Idle with nobody watching: there is no demonstration to advance.
        if app.state.viewers:
            if sim.following and time.monotonic() - last_pose > POSE_TIMEOUT:
                sim.hold()
            try:
                sim.step()
                app.state.error = None
            except Exception as exc:  # keep serving so the page can show it and reset
                sim.hold()
                app.state.error = str(exc)
            app.state.tick += 1
            app.state.ready.set()
            app.state.ready = asyncio.Event()
        deadline += period
        await asyncio.sleep(max(0, deadline - time.perf_counter()))


@asynccontextmanager
async def lifespan(app):
    app.state.tick = 0
    app.state.viewers = 0
    app.state.error = None
    app.state.ready = asyncio.Event()
    task = asyncio.create_task(run(app))
    yield
    task.cancel()


app = FastAPI(lifespan=lifespan)


@app.get('/api/health')
def health():
    return {'ok': True, 'engine': 'robosuite', 'task': sim.task, 'controller': sim.controller, 'control_hz': sim.rate}


@app.websocket('/ws')
async def websocket(ws: WebSocket):
    global owner, last_pose
    # Browser-local client only; prevents arbitrary websites commanding this process.
    if ws.headers.get('origin') not in ORIGINS:
        await ws.close(code=1008)
        return
    await ws.accept()
    app.state.viewers += 1

    async def receive():
        global owner, last_pose
        while True:
            msg = await ws.receive_json()
            if not isinstance(msg, dict) or owner not in (None, ws):
                continue
            kind = msg.get('type')
            if kind == 'reset':
                sim.reset()
                owner = None
            elif kind == 'task' and msg.get('name') in TASKS:
                # Building an environment takes a fraction of a second; the
                # control loop simply resumes on the new scene.
                sim.load(msg['name'])
                owner = None
            elif kind == 'demo':
                # Paired start from a robomimic demo; no dataset means random starts again.
                if sim.pair(msg.get('dataset'), msg.get('index', 0)):
                    owner = None
            elif kind == 'save':
                sim.save_run(msg.get('source', ''))
            elif kind == 'hold':
                sim.hold()
                owner = None
            elif kind == 'controller':
                # Which arm controller runs (None: this process's default); a change starts a new episode.
                if sim.use_controller(msg.get('name')):
                    owner = None
            elif kind == 'recenter':
                sim.recenter()
            elif kind == 'pose' and msg.get('epoch') == sim.epoch:
                # Poses computed before a reset refer to the previous episode.
                try:
                    if sim.set_target(msg['p'], msg['q'], bool(msg['open']), msg.get('v')):
                        owner = ws
                        last_pose = time.monotonic()
                except (KeyError, TypeError, ValueError):
                    continue

    async def send():
        tick = model = -1
        while True:
            if model != sim.model_id:
                # First message, a task change, or a reset that changed the scene.
                model = sim.model_id
                await ws.send_json(sim.description())
                await ws.send_bytes(sim.mesh_bytes())
            if tick == app.state.tick:
                await app.state.ready.wait()
            tick = app.state.tick
            if model != sim.model_id:
                continue
            state = sim.state()
            state.update(type='state', error=app.state.error, owner=owner in (None, ws))
            await ws.send_json(state)

    tasks = [asyncio.create_task(receive()), asyncio.create_task(send())]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    except WebSocketDisconnect:
        pass
    finally:
        app.state.viewers -= 1
        if owner is ws:
            sim.hold()
            owner = None
        for task in tasks:
            task.cancel()
