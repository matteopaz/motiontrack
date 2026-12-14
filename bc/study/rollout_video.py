"""An mp4 of a policy rollout that succeeds.

    python rollout_video.py <set>/<run> <epoch> <out.mp4> [first seed] [camera]

Runs fresh episodes of a checkpoint (made by bc/train.py, or by rate_test.py: the set's `every` is honoured) until
one succeeds, and saves that episode as seen by one of the scene's cameras, in real time.
"""
import glob
import os
import re
import sys

os.environ.setdefault('OMP_NUM_THREADS', '1')
MAIN = str(__import__('pathlib').Path(__file__).resolve().parents[2])  # the repository
sys.path[:0] = [MAIN + '/bc']
import imageio
import mujoco
import numpy as np
import torch

import common

run, epoch, out = common.OUT / sys.argv[1], sys.argv[2], sys.argv[3]
first = int(sys.argv[4]) if len(sys.argv) > 4 else 0
camera = sys.argv[5] if len(sys.argv) > 5 else 'agentview'
torch.set_num_threads(1)
common.skip_language_model()
import robomimic.utils.file_utils as FileUtils

meta = common.read_meta(run.parent / 'data.hdf5')
every = meta.get('every', 1)
path = [p for p in glob.glob(str(run / '*/models/model_epoch_*.pth')) if re.search(rf'epoch_{epoch}\.pth', p)][0]
policy = FileUtils.policy_from_checkpoint(ckpt_path=path, device=torch.device('cpu'))[0]
sim = common.load_sim(meta['sim_dir'], meta['task'], meta['controller'])
common.match_start(sim, np.array(meta['start_joints']))
horizon = round(max(20., 2 * max(meta['seconds'])) * meta['control_hz'])
skip = max(1, round(meta['control_hz'] / 25))                # a picture 25 times a second of simulated time
for seed in range(first, first + 60):
    common.start_fresh(sim, seed)
    policy.start_episode()
    renderer = mujoco.Renderer(sim.model, 480, 640)
    frames, last, tick, after = [], None, 0, None
    while tick < horizon and (after is None or after > 0):
        if tick % every == 0:
            position, rotation, closed = common.decode(policy(ob=common.observe(sim, meta['obs_keys'])), *sim.eef())
            begin, goal = (position if last is None else last), np.array(position, float)
            last = goal
        step = tick % every + 1
        common.command(sim, begin + (goal - begin) * step / every, rotation, closed)
        sim.step()
        if tick % skip == 0:
            renderer.update_scene(sim.data, camera=camera)
            frames.append(renderer.render().copy())
        tick += 1
        if sim.finished is not None:
            after = 25 * skip if after is None else after - 1  # one more second after the success
    renderer.close()
    if sim.finished is not None:
        imageio.mimsave(out, frames, fps=25, macro_block_size=8)
        print(f'seed {seed}: success after {sim.finished - sim.started:.1f} s; {len(frames)} frames at 25 a second -> {out}')
        break
    print(f'seed {seed}: no success', flush=True)
