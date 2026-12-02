"""robomimic's own demonstrations, robomimic's own environment and controller: BC with the paper's settings on
a subset, then rollouts in robomimic's environment. The like-for-like reference for our numbers.

    python stock_bc.py train <task> <filter key, e.g. 20_percent> <out folder>
    python stock_bc.py eval <task> <out folder> [episodes] [workers]
"""
import json
import multiprocessing
import os
import pathlib
import re
import sys
import types

os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')
os.environ.setdefault('OMP_NUM_THREADS', '1')
MAIN = str(__import__('pathlib').Path(__file__).resolve().parents[2])  # the repository
sys.path[:0] = [MAIN + '/bc']
import numpy as np


def stand_in_language():
    # As bc/common.skip_language_model, but robomimic's environment asks for an embedding it never uses.
    import robomimic.utils
    name = 'robomimic.utils.lang_utils'
    if name not in sys.modules:
        module = types.ModuleType(name)
        module.LANG_EMB_OBS_KEY = 'lang_emb'
        module.get_lang_emb = lambda lang: np.zeros(768, np.float32)
        module.get_lang_emb_shape = lambda: [768]
        sys.modules[name] = robomimic.utils.lang_utils = module


def dataset(task):
    return f'{MAIN}/data/robomimic/{task.lower()}_ph.hdf5'


def train(task, key, out):
    stand_in_language()
    import train as ours
    import robomimic.utils.torch_utils as TorchUtils
    from robomimic.scripts.train import train as run
    config = ours.build(dataset(task), out, f'stock-{key}', 'bc', task, 1, 2000, 50)
    with config.values_unlocked():
        config.train.hdf5_filter_key = f'{key}_train'
        config.train.hdf5_validation_filter_key = f'{key}_valid'
    config.lock()
    run(config, device=TorchUtils.get_torch_device(try_to_use_cuda=False))


WORKER = {}


def work(job):
    task, checkpoint, seeds, horizon = job
    import torch
    torch.set_num_threads(1)
    stand_in_language()
    import robomimic.utils.env_utils as EnvUtils
    import robomimic.utils.file_utils as FileUtils
    if 'env' not in WORKER:
        meta = FileUtils.get_env_metadata_from_dataset(dataset_path=dataset(task))
        WORKER['env'] = EnvUtils.create_env_from_metadata(env_meta=meta, render=False, render_offscreen=False,
                                                          use_image_obs=False)
    if WORKER.get('checkpoint') != checkpoint:
        WORKER['policy'] = FileUtils.policy_from_checkpoint(ckpt_path=checkpoint, device=torch.device('cpu'))[0]
        WORKER['checkpoint'] = checkpoint
    env, policy, results = WORKER['env'], WORKER['policy'], []
    for seed in seeds:
        np.random.seed(seed)
        rng = getattr(env.env, 'rng', None)
        if rng is not None:
            rng.bit_generator.state = np.random.default_rng(seed).bit_generator.state
        ob = env.reset()
        ob = env.reset_to(env.get_state())   # robomimic's own rollout does this, for consistent observations
        policy.start_episode()
        steps = None
        for step in range(horizon):
            ob, _, _, _ = env.step(policy(ob=ob))
            if env.is_success()['task']:
                steps = step + 1
                break
        results.append(dict(seed=int(seed), success=steps is not None, seconds=steps and steps / 20))
    return results


def evaluate(task, out, episodes, workers):
    run = sorted(p for p in pathlib.Path(out).glob('stock-*/*') if (p / 'models').is_dir())[-1]
    found = sorted(((int(re.match(r'model_epoch_(\d+)', p.name).group(1)), p) for p in (run / 'models').glob('model_epoch_*.pth')))
    results_file = run / 'rollouts.json'
    done = json.loads(results_file.read_text()) if results_file.exists() else {}
    seeds = np.arange(episodes)
    with multiprocessing.get_context('spawn').Pool(workers) as pool:
        for epoch, path in found:
            if str(epoch) not in done:
                jobs = [(task, str(path), chunk.tolist(), 400) for chunk in np.array_split(seeds, workers) if len(chunk)]
                eps = sum(pool.map(work, jobs), [])
                times = [e['seconds'] for e in eps if e['success']]
                done[str(epoch)] = dict(success=len(times) / len(eps), seconds=float(np.median(times)) if times else None)
                results_file.write_text(json.dumps(done))
            entry = done[str(epoch)]
            print(f'  epoch {epoch:5d}: {100 * entry["success"]:5.1f}% succeed'
                  + (f', median {entry["seconds"]:.1f} s' if entry['seconds'] else ''), flush=True)
    rates = {int(k): v['success'] for k, v in done.items()}
    best = max(rates, key=lambda e: (rates[e], e))
    print(f'  best checkpoint: epoch {best}, {100 * rates[best]:.1f}%; last: epoch {max(rates)}, {100 * rates[max(rates)]:.1f}%; '
          f'mean of the last 10: {100 * np.mean([rates[e] for e in sorted(rates)[-10:]]):.1f}%')


if __name__ == '__main__':
    if sys.argv[1] == 'train':
        train(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        evaluate(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 50,
                 int(sys.argv[5]) if len(sys.argv) > 5 else 8)
