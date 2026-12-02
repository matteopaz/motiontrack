"""Does the gripper's lean, on its own, change how much error a grasp forgives?

    python lean_test.py <set> <recorded | lean45 | upright> [runs] [shifts per run]

Recorded runs are replayed with every target moved by one fixed offset (0, 0.5, 1, 2, 3 cm in a random direction),
as bc/study/fragile.py does, with one difference: the gripper's rotation in every target is replaced.
  recorded  nothing replaced
  upright   the gripper points straight down; the direction its fingers open in (seen from above) is kept
  lean45    as upright, then tipped 45 degrees about the line its fingers open along, fingertips away from the
            base and to the left, which is how the hand-tracked runs lean
The grip point's path is the same in all three, so what differs is the lean alone.
"""
import sys

MAIN = str(__import__('pathlib').Path(__file__).resolve().parents[2])  # the repository
sys.path[:0] = [MAIN + '/bc']
import h5py
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

import common

name, mode = sys.argv[1], sys.argv[2]
count = int(sys.argv[3]) if len(sys.argv) > 3 else 41
shifts = int(sys.argv[4]) if len(sys.argv) > 4 else 4
data = common.OUT / name / 'data.hdf5'
meta = common.read_meta(data)
sim = common.load_sim(meta['sim_dir'], meta['task'], meta['controller'])
random = np.random.default_rng(0)
with h5py.File(data, 'r') as f:
    names = common.runs(f)
    names = [names[i] for i in np.linspace(0, len(names) - 1, min(count, len(names))).round().astype(int)]
    runs = [(f['data'][n]['states'][0], f['data'][n]['targets'][:], f['data'][n].attrs['model_file']) for n in names]

# Which of the gripper's own axes the fingers open along, read from the model.
common.start_from(sim, runs[0][0], runs[0][2])
pads = [mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, f'gripper0_right_finger{i}_pad_collision') for i in (1, 2)]
p, r = sim.eef()
local = r.T @ (sim.data.geom_xpos[pads[1]] - sim.data.geom_xpos[pads[0]])
OPEN = int(np.argmax(np.abs(local[:2])))                 # 0: the gripper's x, 1: its y
assert abs(local[OPEN]) / np.linalg.norm(local) > .99, local
TOWARD = np.array([np.cos(np.radians(33)), np.sin(np.radians(33)), 0])   # median heading of the hand-tracked lean


def replaced(rotation):
    if mode == 'recorded':
        return rotation
    opens = rotation[:, OPEN].copy()
    opens[2] = 0
    opens /= np.linalg.norm(opens)
    down = np.array([0, 0, -1.])
    upright = np.empty((3, 3))
    upright[:, 2], upright[:, OPEN] = down, opens
    upright[:, 1 - OPEN] = np.cross(down, opens) if OPEN == 0 else np.cross(opens, down)
    assert np.isclose(np.linalg.det(upright), 1), upright
    if mode == 'upright':
        return upright
    best = None
    for sign in (1, -1):
        leaned = Rotation.from_rotvec(sign * np.radians(45) * opens).as_matrix() @ upright
        if best is None or leaned[:, 2] @ TOWARD > best[:, 2] @ TOWARD:
            best = leaned
    return best


print(f'{name}, gripper {mode}: {len(runs)} runs, {shifts} random shifts each; fingers open along the gripper\'s {"xy"[OPEN]}', flush=True)
for size in (0., .005, .01, .02, .03):
    wins = tries = 0
    leans = []
    for state, targets, xml in runs:
        rotations = [replaced(Rotation.from_rotvec(t[3:6]).as_matrix()) for t in targets]
        first_close = int(np.argmax(targets[:, 6] > 0))
        for _ in range(1 if size == 0 else shifts):
            way = random.normal(size=3); way *= size / np.linalg.norm(way)
            common.start_from(sim, state, xml)
            for tick, (target, rotation) in enumerate(zip(targets, rotations)):
                if tick == first_close:
                    leans.append(np.degrees(np.arccos(np.clip(-sim.eef()[1][2, 2], -1, 1))))
                common.command(sim, target[:3] + way, rotation, target[6] > 0)
                sim.step()
            for _ in range(25):
                if sim.finished is not None:
                    break
                common.command(sim, targets[-1][:3] + way, rotations[-1], targets[-1][6] > 0)
                sim.step()
            wins += sim.finished is not None; tries += 1
    print(f'  targets shifted {100 * size:3.1f} cm: {wins}/{tries} succeed ({100 * wins / tries:.0f}%); '
          f'gripper lean when told to close, median {np.median(leans):.0f} deg', flush=True)
