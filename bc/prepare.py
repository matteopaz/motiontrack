"""Turn recorded runs into a file robomimic can train on.

    .venv-bc/bin/python bc/prepare.py lift-nico ../motiontrack/recordings/panda/lift.hdf5 --take 50

Keeps the successful runs (the first `--take` of them, in the order they were saved), writes each recorded target
as a robomimic action (common.encode) and saves bc/out/<name>/data.hdf5 in robomimic's layout with a 90/10
train/validation split. Each run's simulator states and recorded targets are kept too, for replay.py.
The recording itself is only copied, never opened, so this is safe to run while runs are still being saved.
"""
import argparse
import collections
import json
import pathlib

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

import common


def read(copies, take, controller):
    """The successful runs of the copied recordings, oldest first, and why the others were left out."""
    kept, left_out, env_args = [], collections.Counter(), None
    for copy in copies:
        with h5py.File(copy, 'r') as file:
            args = json.loads(file['data'].attrs['env_args'])
            if env_args and args['env_name'] != env_args['env_name']:
                raise SystemExit(f'{copy.name} is {args["env_name"]}, the others are {env_args["env_name"]}')
            env_args = args
            for name in common.runs(file):
                run = file['data'][name]
                if not run.attrs['success']:
                    left_out['not a success'] += 1
                elif controller and run.attrs['controller'] != controller:
                    left_out[f'controller {run.attrs["controller"]}'] += 1
                else:
                    kept.append(dict(
                        source=f'{copy.name}:{name}', states=run['states'][:], targets=run['actions'][:],
                        rewards=run['rewards'][:], model_file=run.attrs['model_file'],
                        obs={key: run[f'obs/{key}'][:] for key in common.OBS_KEYS},
                        joints=run['obs/robot0_joint_pos'][0], seconds=float(run.attrs['seconds']),
                        controller=str(run.attrs['controller']), hz=int(run.attrs['control_hz'])))
    if kept:
        # A task's start pose can change between sessions (Can's did). Runs that began from another arm pose than
        # most are left out: rollouts start from one pose, the one the simulator has now.
        usual = np.median([run['joints'] for run in kept], axis=0)
        same = [np.abs(run['joints'] - usual).max() < common.START_RAD for run in kept]
        left_out['started from another arm pose'] = len(kept) - sum(same)
        kept = [run for run, alike in zip(kept, same) if alike]
    if take and len(kept) > take:
        left_out['beyond --take'], kept = len(kept) - take, kept[:take]
    return kept, +left_out, env_args


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('name', help='what to call this training set, e.g. lift-nico')
    parser.add_argument('sources', nargs='+', help='recordings/panda/<task>.hdf5 files')
    parser.add_argument('--take', type=int, help='use only the first N successful runs')
    parser.add_argument('--controller', help='use only runs recorded under this controller')
    parser.add_argument('--sim-dir', help='checkout whose simulator made the runs (default: the first source\'s)')
    parser.add_argument('--valid', type=float, default=.1, help='share of runs held out for validation')
    parser.add_argument('--seed', type=int, default=0, help='for the train/validation split')
    args = parser.parse_args()

    folder = common.OUT / args.name
    sim_dir = pathlib.Path(args.sim_dir or pathlib.Path(args.sources[0]).resolve().parents[2]).resolve()
    copies = [common.snapshot(source, folder) for source in args.sources]
    kept, left_out, env_args = read(copies, args.take, args.controller)
    if not kept:
        raise SystemExit(f'no usable runs ({dict(left_out)})')
    kinds = collections.Counter((run['controller'], run['hz']) for run in kept)
    if len(kinds) > 1:
        raise SystemExit(f'runs from different controllers or rates {dict(kinds)}: pick one with --controller')
    (controller, hz), = kinds
    task = common.task_of(sim_dir, env_args['env_name'])
    sim = common.load_sim(sim_dir, task, controller)

    total, gap = 0, 0.
    for run in kept:
        eef_p, eef_r = common.gripper_poses(sim, run['states'])
        # The saved observations must describe the saved states, tick for tick.
        gap = max(gap, float(np.abs(eef_p - run['obs']['robot0_eef_pos']).max()))
        target_p, target_r = run['targets'][:, :3], Rotation.from_rotvec(run['targets'][:, 3:6]).as_matrix()
        run['actions'] = common.encode(target_p, target_r, eef_p, eef_r, run['targets'][:, 6] > 0)
        total += len(run['actions'])
    if gap > 1e-3:
        raise SystemExit(f'saved observations and states disagree by {gap:.4f} m: not the simulator that recorded?')
    sizes = np.abs(np.concatenate([run['actions'][:, :6] for run in kept]))

    order = np.random.default_rng(args.seed).permutation(len(kept))
    held = set(order[:max(1, round(args.valid * len(kept)))].tolist()) if len(kept) > 1 else set()
    names = [f'demo_{i}' for i in range(len(kept))]
    meta = dict(name=args.name, task=task, env_name=env_args['env_name'], controller=controller, control_hz=hz,
                sim_dir=str(sim_dir), sources=[str(pathlib.Path(source).resolve()) for source in args.sources],
                runs=len(kept), steps=total, step_m=common.STEP_M, step_rad=common.STEP_RAD,
                obs_keys=list(common.OBS_KEYS), seconds=[round(run['seconds'], 2) for run in kept],
                start_joints=np.mean([run['joints'] for run in kept], axis=0).round(4).tolist())
    with h5py.File(folder / 'data.hdf5', 'w') as out:
        data = out.create_group('data')
        for name, run in zip(names, kept):
            demo = data.create_group(name)
            done = (run['rewards'] > 0).astype(np.int64)
            done[-1] = 1
            for key, value in dict(actions=run['actions'], targets=run['targets'], states=run['states'],
                                   rewards=run['rewards'], dones=done).items():
                demo[key] = value
            for key, value in run['obs'].items():
                demo[f'obs/{key}'] = value
            demo.attrs.update(num_samples=len(run['actions']), model_file=run['model_file'], source=run['source'],
                              seconds=run['seconds'])
        data.attrs.update(total=total, env_args=json.dumps(env_args), bc=json.dumps(meta))
        mask = out.create_group('mask')
        mask['train'] = np.array([name for i, name in enumerate(names) if i not in held], dtype='S')
        mask['valid'] = np.array([name for i, name in enumerate(names) if i in held] or names, dtype='S')

    seconds = np.array(meta['seconds'])
    print(f'{args.name}: {len(kept)} runs, {total} ticks at {hz} Hz, {task} under the {controller!r} controller')
    print(f'  run length: median {np.median(seconds):.1f} s, shortest {seconds.min():.1f}, longest {seconds.max():.1f}')
    print(f'  left out: {dict(left_out) or "none"}; held out for validation: {len(held)}')
    print('  action sizes (1 = 5 cm or 0.5 rad): median %.2f, 99%% of them under %.2f, largest %.2f; over 1 in %.1f%% '
          'of ticks' % (np.median(sizes), np.percentile(sizes, 99), sizes.max(), 100 * (sizes.max(1) > 1).mean()))
    print(f'  saved observations match saved states within {1000 * gap:.3f} mm')
    print(f'  wrote {folder / "data.hdf5"}')


if __name__ == '__main__':
    main()
