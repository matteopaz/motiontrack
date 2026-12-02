"""How were the demonstrations done? Our saved runs against robomimic's, measured the same way from simulator states.

    python demo_compare.py Lift|Can [how many of each of robomimic's sets, default all]

Every number comes from the recorded simulator states (gripper, fingers, object), so theirs and ours are
measured identically whatever controller made them.
"""
import os
import sys

os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')
MAIN = str(__import__('pathlib').Path(__file__).resolve().parents[2])  # the repository
sys.path[:0] = [MAIN, MAIN + '/bc']
import h5py
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

import common
import demos

task = sys.argv[1]
limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
sim = common.load_sim(MAIN, task, 'ours')


def kinematics(states):
    """Per recorded state: grip point, gripper rotation, finger gap, object position and rotation."""
    model, data, env = sim.model, sim.data, sim.env
    body = env.cube_body_id if task == 'Lift' else env.obj_body_id['Can']
    fingers = env.robots[0]._ref_gripper_joint_pos_indexes['right']
    out = dict(p=[], r=[], gap=[], op=[], orot=[])
    for state in states:
        data.qpos[:] = state[1:1 + model.nq]
        mujoco.mj_kinematics(model, data)
        p, r = sim.eef()
        out['p'].append(p)
        out['r'].append(r)
        out['gap'].append(np.abs(data.qpos[fingers]).sum())
        out['op'].append(data.xpos[body].copy())
        out['orot'].append(data.xmat[body].reshape(3, 3).copy())
    return {key: np.array(value) for key, value in out.items()}


def read(path, grip_key, names=None, hz=None):
    runs = []
    with h5py.File(path, 'r') as file:
        chosen = names or sorted(file['data'], key=lambda n: int(n.split('_')[1]))
        if limit and not names:
            chosen = chosen[:limit]
        first = file['data'][chosen[0]]
        common.start_from(sim, first['states'][0], first.attrs['model_file'])
        for name in chosen:
            run = file['data'][name]
            states, rewards = run['states'][:], run['rewards'][:]
            grip = run[grip_key][:, 6] > 0
            done = int(np.argmax(rewards > 0)) if (rewards > 0).any() else len(states) - 1
            runs.append(dict(k=kinematics(states), closed=grip, done=done, hz=hz))
    return runs


def yaw_off(gripper_r, object_r):
    """Degrees between the line the fingers close along and the nearest pair of the cube's faces (0 to 45)."""
    closing = gripper_r[:, 1]  # the fingers slide along the gripper's y axis
    a = np.degrees(np.arctan2(closing[1], closing[0]) - np.arctan2(object_r[1, 0], object_r[0, 0]))
    return abs((a + 45) % 90 - 45)


def measure(run):
    k, closed, hz, done = run['k'], run['closed'], run['hz'], run['done']
    floor = sim.table_z
    t_close = int(np.argmax(closed)) if closed.any() else None
    m = dict(seconds=(done + 1) / hz, toggles=int(np.abs(np.diff(closed.astype(int))).sum()))
    path = np.linalg.norm(np.diff(k['p'][:done + 1], axis=0), axis=1).sum()
    m['path'] = path
    m['detour'] = path / max(np.linalg.norm(k['p'][done] - k['p'][0]), 1e-6)
    m['start_dist'] = np.linalg.norm(k['p'][0] - k['op'][0])
    speed = np.r_[0, np.linalg.norm(np.diff(k['p'], axis=0), axis=1) * hz]
    m['top_speed'] = speed[:done + 1].max()
    if t_close is None:
        return m
    off = k['p'][t_close] - k['op'][t_close]
    m['close_side'] = np.linalg.norm(off[:2])           # grip point to object centre, horizontal, at the close command
    m['close_up'] = off[2]                              # and vertical (positive: grip point above the centre)
    m['close_tilt'] = np.degrees(np.arccos(np.clip(-k['r'][t_close][2, 2], -1, 1)))
    m['close_speed'] = speed[max(t_close - 2, 0):t_close + 1].mean()
    if task == 'Lift':
        m['close_yaw'] = yaw_off(k['r'][t_close], k['orot'][t_close])
    # How it came in: height of the grip point above the object's centre when it first got within 3 cm sideways.
    side = np.linalg.norm((k['p'] - k['op'])[:, :2], axis=1)
    near = np.flatnonzero(side[:t_close + 1] < .03)
    m['arrive_up'] = (k['p'][near[0], 2] - k['op'][near[0], 2]) if len(near) else np.nan
    # Waiting: time from getting within 1.5 cm of where it closed to the close command.
    there = np.flatnonzero(np.linalg.norm(k['p'][:t_close + 1] - k['p'][t_close], axis=1) < .015)
    first = there[0]
    for i in there[::-1]:        # the last unbroken stretch near the grasp pose
        if i == t_close or i + 1 in there:
            first = i
        else:
            break
    stretch = [i for i in there if i >= first]
    m['wait'] = (t_close - stretch[0]) / hz
    m['time_to_close'] = t_close / hz
    if task == 'Can':
        opens = np.flatnonzero(~closed[t_close:])
        if len(opens):
            t_open = t_close + int(opens[0])
            env = sim.env
            half = k['op'][0][2] - floor                       # the can rests on the first bin's floor at the start
            m['release_drop'] = k['op'][t_open][2] - half - floor   # can's underside above the bin floor at release
            low = np.array([env.bin2_pos[0], env.bin2_pos[1]])      # the can's compartment: the far, outer quarter
            high = low + np.array(env.bin_size[:2]) / 2
            xy = k['op'][t_open][:2]
            m['release_margin'] = float(np.min(np.r_[xy - low, high - xy]))  # to the nearest edge of its compartment
            m['release_tilt'] = np.degrees(np.arccos(np.clip(k['orot'][t_open][2, 2], -1, 1)))
            m['release_speed'] = speed[max(t_open - 2, 0):t_open + 1].mean()
            m['carry_top'] = k['p'][t_close:t_open + 1, 2].max() - floor
            m['carry_seconds'] = (t_open - t_close) / hz
            m['grip_tilt_carry'] = np.degrees(np.arccos(np.clip(-k['r'][t_close:t_open + 1, 2, 2], -1, 1))).max()
    else:
        m['lift_seconds'] = (done - t_close) / hz
    return m


sets = {}
ours = common.OUT / f'{task.lower()}-nico' / 'data.hdf5'
sets['ours'] = [measure(r) for r in read(ours, 'targets', hz=50)]
for kind, label in (('ph', 'their expert'), ('mh', 'their mixed')):
    sets[label] = [measure(r) for r in read(demos.path(task, kind), 'actions', hz=20)]

rows = [('seconds', 'time to success, s', 1), ('start_dist', 'start: gripper to object, cm', 100),
        ('path', 'gripper path, cm', 100), ('detour', 'path / straight line', 1), ('top_speed', 'top speed, cm/s', 100),
        ('time_to_close', 'time until the close command, s', 1),
        ('arrive_up', 'height above object when first within 3 cm sideways, cm', 100),
        ('wait', 'wait at the grasp pose before closing, s', 1), ('close_speed', 'gripper speed at close, cm/s', 100),
        ('close_side', 'grip point off the object centre sideways at close, cm', 100),
        ('close_up', 'grip point above the object centre at close, cm', 100),
        ('close_tilt', 'gripper lean from straight down at close, deg', 1),
        ('close_yaw', 'fingers off the cube faces at close, deg (0 square, 45 corner)', 1),
        ('lift_seconds', 'close command to success, s', 1), ('toggles', 'gripper command changes', 1),
        ('carry_seconds', 'close to release, s', 1), ('carry_top', 'highest grip point while carrying, cm above bin floor', 100),
        ('grip_tilt_carry', 'largest gripper lean while carrying, deg', 1),
        ('release_drop', 'can underside above the bin floor at release, cm', 100),
        ('release_margin', 'can centre inside its compartment at release, cm from nearest edge', 100),
        ('release_tilt', 'can lean at release, deg', 1), ('release_speed', 'gripper speed at release, cm/s', 100)]
print(f'{task}: ' + ', '.join(f'{label} {len(v)} runs' for label, v in sets.items()))
print(f'{"median [10th to 90th percentile]":>70s}   ' + '   '.join(f'{label:>22s}' for label in sets))
for key, title, scale in rows:
    cells = []
    for label, runs in sets.items():
        values = np.array([r[key] for r in runs if key in r and np.isfinite(r[key])]) * scale
        cells.append(f'{np.median(values):6.1f} [{np.percentile(values, 10):5.1f} to {np.percentile(values, 90):5.1f}]'
                     if len(values) else ' ' * 22)
    if any(cell.strip() for cell in cells):
        print(f'{title:>70s}   ' + '   '.join(f'{cell:>22s}' for cell in cells))
