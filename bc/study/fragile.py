"""How much error does a way of doing the task forgive? Replay recorded runs with the whole target path shifted.

    python fragile.py <set> [runs] [shifts per run]

Every run is replayed from its own start with all its targets moved by one fixed offset (a random direction,
0.5, 1, 2 or 3 cm): what a policy that is off by that much everywhere would do. Reported: how many still succeed.
"""
import sys
MAIN = str(__import__('pathlib').Path(__file__).resolve().parents[2])  # the repository
sys.path[:0] = [MAIN + '/bc']
import h5py
import numpy as np
from scipy.spatial.transform import Rotation
import common

name = sys.argv[1]
count = int(sys.argv[2]) if len(sys.argv) > 2 else 30
shifts = int(sys.argv[3]) if len(sys.argv) > 3 else 4
data = common.OUT / name / 'data.hdf5'
meta = common.read_meta(data)
sim = common.load_sim(meta['sim_dir'], meta['task'], meta['controller'])
random = np.random.default_rng(0)
with h5py.File(data, 'r') as f:
    names = common.runs(f)
    names = [names[i] for i in np.linspace(0, len(names) - 1, min(count, len(names))).round().astype(int)]
    runs = [(f['data'][n]['states'][0], f['data'][n]['targets'][:], f['data'][n].attrs['model_file']) for n in names]
print(f'{name}: {len(runs)} runs, {shifts} random shifts each')
for size in (0., .005, .01, .02, .03):
    wins = tries = 0
    for state, targets, xml in runs:
        for _ in range(1 if size == 0 else shifts):
            way = random.normal(size=3); way *= size / np.linalg.norm(way)
            common.start_from(sim, state, xml)
            for target in targets:
                common.command(sim, target[:3] + way, Rotation.from_rotvec(target[3:6]).as_matrix(), target[6] > 0)
                sim.step()
            for _ in range(25):       # half a second more, holding the last target
                if sim.finished is not None: break
                common.command(sim, targets[-1][:3] + way, Rotation.from_rotvec(targets[-1][3:6]).as_matrix(), targets[-1][6] > 0)
                sim.step()
            wins += sim.finished is not None; tries += 1
    print(f'  targets shifted {100 * size:3.1f} cm: {wins}/{tries} succeed ({100 * wins / tries:.0f}%)', flush=True)
