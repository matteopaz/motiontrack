"""Does the simulator do again what it did while a run was recorded?

    .venv-bc/bin/python bc/replay.py lift-nico --runs 10

Each chosen run of bc/out/<name>/data.hdf5 is started from its own first state and driven two ways:
  recorded  with the targets exactly as recorded: tests that this simulator and controller are the ones that recorded;
  trained   with the training actions, decoded against wherever the gripper is at that tick: what a policy that
            copied the run perfectly would do, so it tests the action encoding.
For each way: how many runs still succeed, and how far the gripper, the simulator's joint and object coordinates
and the observations a policy would be shown stray from the recording. (A stray of 1 to 2 in the observations on
Can is a quaternion in robosuite's object observation changing sign a tick early or late.)
"""
import argparse
import time

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

import common


def replay(sim, run, way):
    """Drive one recorded run again. Returns success, seconds to success and the largest strays in metres."""
    common.start_from(sim, run['states'][0], run['model_file'])
    grip = seen_apart = state_apart = 0.
    for k, target in enumerate(run['targets']):
        seen = common.observe(sim)
        grip = max(grip, float(np.linalg.norm(seen['robot0_eef_pos'] - run['eef'][k])))
        # What the policy would be shown against what was saved, and every joint and object coordinate.
        seen_apart = max(seen_apart, max(float(np.abs(seen[key] - run['obs'][key][k]).max()) for key in seen))
        positions = sim.env.sim.get_state().flatten()[1:1 + sim.model.nq]
        state_apart = max(state_apart, float(np.abs(positions - run['states'][k, 1:1 + sim.model.nq]).max()))
        if way == 'recorded':
            pose = target[:3], Rotation.from_rotvec(target[3:6]).as_matrix(), target[6] > 0
        else:
            pose = common.decode(run['actions'][k], *sim.eef())
        common.command(sim, *pose)
        sim.step()
    done = sim.finished is not None
    return dict(success=done, seconds=sim.finished - sim.started if done else None, grip=grip, seen=seen_apart,
                state=state_apart)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('name')
    parser.add_argument('--runs', type=int, default=10, help='how many runs to replay, spread over the file (0: all)')
    args = parser.parse_args()

    dataset = common.OUT / args.name / 'data.hdf5'
    meta = common.read_meta(dataset)
    with h5py.File(dataset, 'r') as file:
        names = common.runs(file)
        if args.runs and args.runs < len(names):
            names = [names[i] for i in np.linspace(0, len(names) - 1, args.runs).round().astype(int)]
        chosen = [dict(name=name, states=file['data'][name]['states'][:], targets=file['data'][name]['targets'][:],
                       actions=file['data'][name]['actions'][:], eef=file['data'][name]['obs/robot0_eef_pos'][:],
                       obs={key: file['data'][name][f'obs/{key}'][:] for key in common.OBS_KEYS},
                       model_file=file['data'][name].attrs['model_file'],
                       seconds=float(file['data'][name].attrs['seconds'])) for name in names]

    sim = common.load_sim(meta['sim_dir'], meta['task'], meta['controller'])
    print(f'{args.name}: {len(chosen)} of {meta["runs"]} runs, {meta["task"]} under {meta["controller"]!r}, '
          f'simulator from {meta["sim_dir"]}')
    ticks, began = 0, time.perf_counter()
    for way in ('recorded', 'trained'):
        results = [replay(sim, run, way) for run in chosen]
        ticks += sum(len(run['targets']) for run in chosen)
        won = [r for r in results if r['success']]
        late = [r['seconds'] - run['seconds'] for r, run in zip(results, chosen) if r['success']]
        print(f'  {way:9s} {len(won)}/{len(results)} succeed | gripper strays median '
              f'{100 * np.median([r["grip"] for r in results]):.2f} cm, worst '
              f'{100 * max(r["grip"] for r in results):.2f} | any joint or object coordinate, worst '
              f'{max(r["state"] for r in results):.4f} | any observation the policy sees, worst '
              f'{max(r["seen"] for r in results):.4f}'
              + (f' | success {np.median(late):+.2f} s against the recording (median)' if late else ''))
        for r, run in zip(results, chosen):
            if not r['success']:
                print(f'    {run["name"]} failed: gripper strayed {100 * r["grip"]:.1f} cm')
    print(f'  simulator speed: {ticks / (time.perf_counter() - began):.0f} ticks a second '
          f'({ticks / (time.perf_counter() - began) / meta["control_hz"]:.1f}x real time)')


if __name__ == '__main__':
    main()
