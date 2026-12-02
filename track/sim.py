"""The Panda driven by the tracked hand: robosuite's tasks, our arm controller (arm.py), a WebSocket for the page.

    .venv-panda/bin/uvicorn sim:app --app-dir track --port 8012

Scene building, episode clock, paired starts and saving runs come from panda_sim.PandaSim. What is replaced here
is everything between "the page asks for a gripper pose" and "the motors get torques": the target is taken as
given (no reach radius, tilt cap or edge tipping) and ArmQP follows it as far as the arm physically can.
The page sends the pose it wants for the gripper's grip point: {type: 'pose', epoch, p, q (xyzw), open, t}, with
`open` the jaw opening from 0 (closed, gripping) to 1 (wide open) and `t` the time in ms of the camera frame the
pose came from.
"""
import asyncio
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import mujoco
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from panda_sim import TASKS, PandaSim, quat_matrix  # noqa: E402
from arm import ArmQP  # noqa: E402

# Pages that may drive the arm: the tracking bridge's, on its usual port and on the one used for replays.
ORIGINS = tuple(f'http://{host}:{port}' for host in ('127.0.0.1', 'localhost') for port in (8010, 8011))
POSE_TIMEOUT = .3    # s without a pose from the page before the arm holds still
FLOOR = .004         # m above the table the grip point may go no lower than
LEAD_SPEED = 1.      # m/s: the most the arm leads with the target's own speed
# The space a calibrated hand range is laid over: where the grip point of a straight-down gripper may be asked to
# go, relative to the middle of the table top. Its far and side faces lie just past what the arm reaches with
# the gripper straight down, so the whole of the arm's reach is inside the operator's range.
RANGE = dict(low=(-.30, -.40, FLOOR), high=(.26, .40, .45))


class TrackSim(PandaSim):
    def __init__(self, task='Square'):
        # robosuite's own start pose: mid-range joints, the same starts the benchmark's demonstrations had.
        super().__init__(task, controller='ours', tucked=False)

    def reset(self):
        super().reset()
        robot = self.env.robots[0]
        self.ours = ArmQP(self.model, self.data, self.site, robot._ref_arm_joint_vel_indexes,
                          robot._ref_arm_joint_pos_indexes, robot._ref_arm_joint_actuator_indexes,
                          robot.torque_limits, floor=self.table_z + FLOOR)
        self.target_velocity = np.zeros(3)
        self.target_at = None
        self.opening = 1.

    def set_target(self, position, quat, opening, stamp=None):
        """The pose wanted for the grip point, in world metres and as an xyzw quaternion; jaw opening 0 to 1.

        `stamp` is when the pose was measured, in seconds on any steady clock (the page sends the camera's own
        frame times, so that jitter in how the messages arrive does not show up as speed); the simulation's clock
        when not given.
        """
        position = np.asarray(position, float)
        x, y, z, w = np.asarray(quat, float)
        if position.shape != (3,) or not np.all(np.isfinite(np.r_[position, x, y, z, w])) or \
                np.linalg.norm([x, y, z, w]) < .1:
            return False
        position[2] = max(position[2], self.table_z + FLOOR)
        now = float(self.data.time) if stamp is None else float(stamp)
        if self.following and self.target_at is not None and .008 < now - self.target_at < .2:
            # How fast the target is moving, smoothed: the arm leads with it instead of only chasing the error.
            self.target_velocity += .4 * ((position - self.target_p) / (now - self.target_at) - self.target_velocity)
            speed = np.linalg.norm(self.target_velocity)
            if speed > LEAD_SPEED:
                self.target_velocity *= LEAD_SPEED / speed
        elif not (self.following and self.target_at is not None and 0 <= now - self.target_at <= .008):
            self.target_velocity[:] = 0  # the first pose, or one after a gap: nothing to lead with
        self.target_at = now
        self.opening = float(np.clip(opening, 0, 1))
        self.target_p, self.target_r, self.closed = position, quat_matrix([w, x, y, z]), self.opening == 0
        self.following = True
        if self.started is None:
            self.started = float(self.data.time)
        return True

    def step_ours(self):
        low, high = self.model.actuator_ctrlrange[self.fingers].T
        # Finger actuators are position servos: one end of each range is open, the other closed.
        closed, opened = np.where(np.abs(low) > np.abs(high), high, low), np.where(np.abs(low) > np.abs(high), low, high)
        self.data.ctrl[self.fingers] = closed + self.opening * (opened - closed)
        lead = self.target_velocity if self.following else np.zeros(3)
        for _ in range(round(1 / self.rate / self.model.opt.timestep)):
            mujoco.mj_step1(self.model, self.data)
            self.ours.step(self.target_p, self.target_r, lead, self.following)
            mujoco.mj_step2(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def state(self):
        state = super().state()
        arm = self.ours
        if isinstance(arm, ArmQP):
            q = self.data.qpos[arm.qpos]
            # Each joint's place in its range, 0 to 1, and which joints the last solve held at a limit.
            lift = np.array([0, 0, self.table_z])
            state['arm'] = dict(range=np.round((q - arm.lower) / (arm.upper - arm.lower), 3).tolist(),
                                box=dict(low=(RANGE['low'] + lift).tolist(), high=(RANGE['high'] + lift).tolist()),
                                **arm.report)
        return state


sim = TrackSim(os.environ.get('PANDA_TASK', 'Square'))
owner = None
last_pose = 0.


async def run(app):
    deadline = time.perf_counter()
    while True:
        period = 1 / sim.rate
        now = time.perf_counter()
        if now - deadline > 4 * period:
            deadline = now
        if app.state.viewers:  # with nobody watching there is no episode to advance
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
    app.state.tick, app.state.viewers, app.state.error, app.state.ready = 0, 0, None, asyncio.Event()
    task = asyncio.create_task(run(app))
    yield
    task.cancel()


app = FastAPI(lifespan=lifespan)


@app.websocket('/ws')
async def websocket(ws: WebSocket):
    global owner, last_pose
    if ws.headers.get('origin') not in ORIGINS:  # only the local tracking page may drive the arm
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
                sim.load(msg['name'])
                owner = None
            elif kind == 'demo':
                if sim.pair(msg.get('dataset'), msg.get('index', 0)):
                    owner = None
            elif kind == 'save':
                sim.save_run(msg.get('source', ''))
            elif kind == 'hold':
                sim.hold()
                owner = None
            elif kind == 'pose' and msg.get('epoch') == sim.epoch:
                try:
                    stamp = msg.get('t')
                    if sim.set_target(msg['p'], msg['q'], float(msg['open']),
                                      time.monotonic() if stamp is None else float(stamp) / 1000):
                        owner, last_pose = ws, time.monotonic()
                except (KeyError, TypeError, ValueError):
                    continue

    async def send():
        tick = model = -1
        while True:
            if model != sim.model_id:  # first message, a task change, or a reset that changed the scene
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
