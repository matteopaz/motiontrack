"""Roll trained policies out in our simulator, under the controller their training runs were recorded with.

    .venv-bc/bin/python bc/rollout.py lift-nico/bc-s1                      every checkpoint, 50 episodes each
    .venv-bc/bin/python bc/rollout.py lift-nico/bc-s1 --epochs last --n 100

An episode starts as a recording session starts one (same start pose, the task's own random placement); the
policy sees the observations the recorder saved; each action becomes the target the controller follows for the
next tick; success is the task's own check, latched, as in robomimic. Every checkpoint meets the same starts.
Results are added to rollouts.json in the run's folder; checkpoints already rolled out are not run again.
"""
import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing  # noqa: E402
import pathlib  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

import common  # noqa: E402

WORKER = {}


def episode(sim, policy, meta, seed, horizon):
    """One rollout: {seed, success, seconds from the first command to the first success}."""
    common.start_fresh(sim, seed)
    policy.start_episode()
    for _ in range(round(horizon * meta['control_hz'])):
        action = policy(ob=common.observe(sim, meta['obs_keys']))
        common.command(sim, *common.decode(action, *sim.eef()))
        sim.step()
        if sim.finished is not None:
            return dict(seed=seed, success=True, seconds=round(sim.finished - sim.started, 2))
    return dict(seed=seed, success=False, seconds=None)


def work(job):
    """Runs in a worker process, which keeps its simulator and the last policy it loaded."""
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
    return [episode(WORKER['sim'], WORKER['policy'], meta, int(seed), horizon) for seed in seeds]


def checkpoints(run):
    """{epoch: path} for the newest training of a run folder."""
    started = sorted(folder for folder in run.iterdir() if (folder / 'models').is_dir())
    if not started:
        raise SystemExit(f'no trained models under {run}')
    found = {}
    for path in (started[-1] / 'models').glob('model_epoch_*.pth'):
        found[int(re.match(r'model_epoch_(\d+)', path.name).group(1))] = path
    return dict(sorted(found.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('run', help='<set>/<run> under bc/out, e.g. lift-nico/bc-s1')
    parser.add_argument('--epochs', default='all', help='all, last, or a list such as 500,1000,2000')
    parser.add_argument('--n', type=int, default=50, help='episodes per checkpoint (the paper: 50)')
    parser.add_argument('--horizon', type=float, help='seconds allowed per episode (default: 20, or twice the '
                                                      'longest recorded run if that is more)')
    parser.add_argument('--seed', type=int, default=0, help='which set of start states')
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()

    run = (common.OUT / args.run).resolve()
    dataset = run.parent / 'data.hdf5'
    meta = common.read_meta(dataset)
    horizon = args.horizon or max(20., 2 * max(meta['seconds']))
    found = checkpoints(run)
    if args.epochs == 'last':
        found = dict([list(found.items())[-1]])
    elif args.epochs != 'all':
        found = {epoch: found[epoch] for epoch in map(int, args.epochs.split(','))}

    setting = f'n{args.n}-h{horizon:g}-s{args.seed}'
    results_file = run / 'rollouts.json'
    results = json.loads(results_file.read_text()) if results_file.exists() else {}
    done = results.setdefault(setting, {})
    seeds = 100000 * args.seed + np.arange(args.n)
    print(f'{args.run}: {meta["task"]} under {meta["controller"]!r}, {args.n} episodes of up to {horizon:g} s '
          f'per checkpoint, simulator from {meta["sim_dir"]}')
    with multiprocessing.get_context('spawn').Pool(args.workers) as pool:
        for epoch, path in found.items():
            if str(epoch) not in done:
                began = time.perf_counter()
                jobs = [(str(dataset), str(path), chunk.tolist(), horizon)
                        for chunk in np.array_split(seeds, args.workers) if len(chunk)]
                episodes = sorted(sum(pool.map(work, jobs), []), key=lambda e: e['seed'])
                times = [e['seconds'] for e in episodes if e['success']]
                done[str(epoch)] = dict(success=len(times) / len(episodes), episodes=episodes,
                                        seconds=float(np.median(times)) if times else None,
                                        took=round(time.perf_counter() - began, 1))
                results_file.write_text(json.dumps(results, indent=1))
            entry = done[str(epoch)]
            print(f'  epoch {epoch:5d}: {100 * entry["success"]:5.1f}% succeed'
                  + (f', median {entry["seconds"]:.1f} s' if entry['seconds'] else ''), flush=True)
    rates = {int(epoch): entry['success'] for epoch, entry in done.items() if int(epoch) in found}
    best = max(rates, key=lambda epoch: (rates[epoch], epoch))
    print(f'  best checkpoint (what the paper reports): epoch {best}, {100 * rates[best]:.1f}%; '
          f'last checkpoint: epoch {max(rates)}, {100 * rates[max(rates)]:.1f}%')
    print(f'  recorded runs took a median {np.median(meta["seconds"]):.1f} s')


if __name__ == '__main__':
    main()
