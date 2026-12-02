"""robomimic's demonstrations done again by OUR arm controller, saved as runs in our format.

    python reenact.py Lift|Can ph <how many> <folder for the saved runs>

Each demonstration starts from its own first state. The path its gripper took (from its recorded simulator
states, 20 a second) becomes the target our controller follows 50 times a second, with the gripper closing and
opening when theirs was told to. So the runs have robomimic's way of doing the task and everything else ours:
controller, tick rate, action format. Training on them with bc/ tells whether the demonstrations or the harness
limit our policies.
"""
import os
import pathlib
import sys

os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')
MAIN = str(__import__('pathlib').Path(__file__).resolve().parents[2])  # the repository
sys.path[:0] = [MAIN, MAIN + '/bc']
import logging

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

logging.disable(logging.WARNING)
import common
import demos
import panda_sim

task, kind, count, folder = sys.argv[1], sys.argv[2], int(sys.argv[3]), pathlib.Path(sys.argv[4])
sim = panda_sim.PandaSim(task, controller='ours', recordings=folder)
saved = failed = 0
index = 0
while saved < count and index < sim.demos[kind]:
    demo = demos.load(task, kind, index)
    sim.pair(kind, index)
    common.look_again(sim)
    states, actions = demo['states'], demo['actions']
    # Where their gripper was at each of their steps.
    keep_q, keep_v = sim.data.qpos.copy(), sim.data.qvel.copy()
    positions, rotations = common.gripper_poses(sim, states)
    sim.data.qpos[:], sim.data.qvel[:] = keep_q, keep_v
    mujoco.mj_forward(sim.model, sim.data)
    turn = Slerp(np.arange(len(states)), Rotation.from_matrix(rotations))
    last = len(states) - 1
    done_at = None
    for tick in range(int(len(states) * sim.rate / 20) + 3 * sim.rate):
        u = min(tick * 20 / sim.rate, last)
        k = min(int(u), last - 1)
        a = u - k
        target_p = (1 - a) * positions[k] + a * positions[k + 1]
        common.command(sim, target_p, turn([u])[0].as_matrix(), actions[min(int(u), last), 6] > 0)
        sim.step()
        if sim.finished is not None:
            done_at = done_at or tick
            if tick - done_at >= 6:
                break
    if sim.finished is not None:
        sim.save_run('reenact')
        saved += 1
    else:
        failed += 1
    index += 1
print(f'{task} {kind}: {saved} runs saved, {failed} of their demonstrations did not succeed under our controller, '
      f'to {sim.recording_path()}')
