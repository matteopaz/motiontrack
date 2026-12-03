"""Does the rate the policy acts at matter? The same runs with the policy acting every Nth 50 Hz tick.

    python rate_test.py make <set> <every>            writes bc/out/<set>-<hz>hz/data.hdf5 from bc/out/<set>/data.hdf5
    python rate_test.py replay <set>-<hz>hz [runs]    the runs done again from the thinned actions: do they still succeed?
    python rate_test.py eval <set>-<hz>hz/<run> <epochs, comma separated or all> [episodes] [workers]

bc/ has the policy act on every tick (50 a second); robomimic's acts 20 times a second. Here every Nth tick is
kept: the observation of that tick, and as its action the step from the gripper at that tick to the target the
controller was given N-1 ticks later, which a rollout then holds for N ticks. Training is bc/train.py unchanged.
"""
import glob
import json
import multiprocessing
import os
import re
import sys

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')
MAIN = str(__import__('pathlib').Path(__file__).resolve().parents[2])  # the repository
sys.path[:0] = [MAIN + '/bc']
import h5py
import numpy as np
from scipy.spatial.transform import Rotation

import common


def make(name, every):
    source = common.OUT / name / 'data.hdf5'
    meta = common.read_meta(source)
    hz = meta['control_hz'] / every
    folder = common.OUT / f'{name}-{hz:g}hz'
    folder.mkdir(exist_ok=True)
    sim = common.load_sim(meta['sim_dir'], meta['task'], meta['controller'])
    total, sizes = 0, []
    with h5py.File(source, 'r') as old, h5py.File(folder / 'data.hdf5', 'w') as new:
        data = new.create_group('data')
        for run in common.runs(old):
            group = old['data'][run]
            states, targets = group['states'][:], group['targets'][:]
            eef_p, eef_r = common.gripper_poses(sim, states)
            kept = np.arange(0, len(states), every)
            ahead = np.minimum(kept + every - 1, len(states) - 1)
            actions = common.encode(targets[ahead, :3], Rotation.from_rotvec(targets[ahead, 3:6]).as_matrix(),
                                    eef_p[kept], eef_r[kept], targets[ahead, 6] > 0)
            demo = data.create_group(run)
            demo['actions'], demo['targets'], demo['states'] = actions, targets[ahead], states[kept]
            demo['rewards'] = group['rewards'][:][kept]
            done = (demo['rewards'][:] > 0).astype(np.int64); done[-1] = 1
            demo['dones'] = done
            for key in group['obs']:
                demo[f'obs/{key}'] = group['obs'][key][:][kept]
            demo.attrs.update({k: v for k, v in group.attrs.items()})
            demo.attrs['num_samples'] = len(kept)
            total += len(kept); sizes.append(np.abs(actions[:, :6]))
        meta.update(name=folder.name, every=every, steps=total)
        data.attrs.update(total=total, env_args=old['data'].attrs['env_args'], bc=json.dumps(meta))
        mask = new.create_group('mask')
        for key in old['mask']:
            mask[key] = old['mask'][key][:]
    sizes = np.concatenate(sizes)
    print(f'{folder.name}: {total} steps at {hz:g} Hz; action sizes median {np.median(sizes):.2f}, 99% under '
          f'{np.percentile(sizes, 99):.2f}, largest {sizes.max():.2f}')


def held(sim, every, target):
    """Give the controller `target` over the next `every` ticks: the position moves there in equal steps from the
    target given last (as the recorded targets did, tick by tick), so the controller is not fed a staircase."""
    position, rotation, closed = target
    last = getattr(sim, 'rate_last', None)
    for i in range(1, every + 1):
        common.command(sim, position if last is None else last + (position - last) * i / every, rotation, closed)
        sim.step()
        if sim.finished is not None:
            return True
    sim.rate_last = np.array(position, float)
    return False


def replay(name, count):
    data = common.OUT / name / 'data.hdf5'
    meta = common.read_meta(data)
    sim = common.load_sim(meta['sim_dir'], meta['task'], meta['controller'])
    wins = tries = 0
    with h5py.File(data, 'r') as f:
        names = common.runs(f)
        for run in [names[i] for i in np.linspace(0, len(names) - 1, min(count, len(names))).round().astype(int)]:
            group = f['data'][run]
            common.start_from(sim, group['states'][0], group.attrs['model_file'])
            sim.rate_last = None
            for action in group['actions'][:]:
                if held(sim, meta['every'], common.decode(action, *sim.eef())):
                    break
            for _ in range(25):
                if sim.finished is not None:
                    break
                sim.step()
            wins += sim.finished is not None; tries += 1
    print(f'{name}: {wins}/{tries} runs succeed when done again from the thinned actions')


WORKER = {}


def work(job):
    dataset, checkpoint, seeds, horizon = job
    import torch
    torch.set_num_threads(1)
    common.skip_language_model()
    import robomimic.utils.file_utils as FileUtils
    meta = common.read_meta(dataset)
    if 'sim' not in WORKER:
        WORKER['sim'] = common.load_sim(meta['sim_dir'], meta['task'], meta['controller'])
        common.match_start(WORKER['sim'], np.array(meta['start_joints']))
    if WORKER.get('checkpoint') != checkpoint:
        WORKER['policy'] = FileUtils.policy_from_checkpoint(ckpt_path=checkpoint, device=torch.device('cpu'))[0]
        WORKER['checkpoint'] = checkpoint
    sim, policy, results = WORKER['sim'], WORKER['policy'], []
    for seed in seeds:
        common.start_fresh(sim, int(seed))
        sim.rate_last = None
        policy.start_episode()
        won = False
        for _ in range(round(horizon * meta['control_hz'] / meta['every'])):
            if held(sim, meta['every'], common.decode(policy(ob=common.observe(sim, meta['obs_keys'])), *sim.eef())):
                won = True
                break
        results.append(won)
    return results


def evaluate(run_name, epochs, episodes, workers):
    run = common.OUT / run_name
    dataset = run.parent / 'data.hdf5'
    meta = common.read_meta(dataset)
    horizon = max(20., 2 * max(meta['seconds']))
    found = {int(re.search(r'epoch_(\d+)', p).group(1)): p for p in glob.glob(str(run / '*/models/model_epoch_*.pth'))}
    chosen = sorted(found) if epochs == 'all' else [int(e) for e in epochs.split(',')]
    seeds, rates = np.arange(episodes), {}
    print(f'{run_name}: policy acting every {meta["every"]} ticks, {episodes} episodes per checkpoint', flush=True)
    with multiprocessing.get_context('spawn').Pool(workers) as pool:
        for epoch in chosen:
            jobs = [(str(dataset), found[epoch], chunk.tolist(), horizon) for chunk in np.array_split(seeds, workers) if len(chunk)]
            wins = sum(pool.map(work, jobs), [])
            rates[epoch] = float(np.mean(wins))
            print(f'  epoch {epoch:5d}: {100 * rates[epoch]:5.1f}%', flush=True)
            (run / 'rollouts-rate.json').write_text(json.dumps(rates))
    late = [v for e, v in rates.items() if e >= 600]
    best = max(rates, key=lambda e: (rates[e], -e))
    print(f'  best: epoch {best}, {100 * rates[best]:.0f}%; last: {100 * rates[max(rates)]:.0f}%; mean from epoch 600: {100 * np.mean(late):.0f}%', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'make':
        make(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1] == 'replay':
        replay(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 12)
    else:
        evaluate(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 50, int(sys.argv[5]) if len(sys.argv) > 5 else 6)
