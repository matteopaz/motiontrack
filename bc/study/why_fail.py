"""What happens in the episodes a Lift policy fails?

    python why_fail.py <set>/<run> <epoch> [episodes]

Each rollout is sorted into: succeeded; never got the cube between its fingers; pushed the cube away before
closing; held the cube and let go of it again; closed on the cube and never raised it.
"""
import glob
import re
import sys

MAIN = str(__import__('pathlib').Path(__file__).resolve().parents[2])  # the repository
sys.path[:0] = [MAIN + '/bc']
import numpy as np
import torch

import common

torch.set_num_threads(1)
common.skip_language_model()
import robomimic.utils.file_utils as FileUtils

run, epoch = common.OUT / sys.argv[1], sys.argv[2]
episodes = int(sys.argv[3]) if len(sys.argv) > 3 else 40
meta = common.read_meta(run.parent / 'data.hdf5')
path = [p for p in glob.glob(str(run / '*/models/model_epoch_*.pth')) if re.search(rf'epoch_{epoch}\.pth', p)][0]
policy = FileUtils.policy_from_checkpoint(ckpt_path=path, device=torch.device('cpu'))[0]
sim = common.load_sim(meta['sim_dir'], meta['task'], meta['controller'])
common.match_start(sim, np.array(meta['start_joints']))
env = sim.env
kinds, detail = {}, []
for seed in range(episodes):
    common.start_fresh(sim, seed)
    policy.start_episode()
    cube0 = env.sim.data.body_xpos[env.cube_body_id].copy()
    pushed = held = 0
    flips, last, closes, top, first_close_off, lean = 0, False, 0, 0., None, None
    for tick in range(1000):
        seen = common.observe(sim, meta['obs_keys'])
        action = policy(ob=seen)
        p, r, closed = common.decode(action, *sim.eef())
        cube = env.sim.data.body_xpos[env.cube_body_id]
        grip_p, grip_r = sim.eef()
        gap = float(np.abs(seen['robot0_gripper_qpos']).sum())
        between = np.linalg.norm(cube - grip_p) < .025        # cube centre within 2.5 cm of the grip point
        if closed and not last:
            closes += 1
            if first_close_off is None:
                first_close_off = float(np.linalg.norm((cube - grip_p)[:2]))
                lean = float(np.degrees(np.arccos(np.clip(-grip_r[2, 2], -1, 1))))
        flips += closed != last
        last = closed
        if closes == 0:
            pushed = max(pushed, float(np.linalg.norm((cube - cube0)[:2])))
        if between and gap < .06 and cube[2] - cube0[2] > .005:
            held += 1                                           # ticks with the cube pinched and off the table
        top = max(top, float(cube[2] - cube0[2]))
        common.command(sim, p, r, closed)
        sim.step()
        if sim.finished is not None:
            break
    if sim.finished is not None:
        kind = 'succeeded'
    elif closes == 0:
        kind = 'never closed the gripper'
    elif held > 5:
        kind = 'had the cube off the table and let it go'
    elif pushed > .02:
        kind = 'pushed the cube more than 2 cm before closing'
    elif first_close_off > .02:
        kind = 'closed with the cube more than 2 cm off the grip point'
    else:
        kind = 'closed on the cube and did not raise it'
    kinds[kind] = kinds.get(kind, 0) + 1
    detail.append((kind, flips, closes, round(100 * top, 1), None if first_close_off is None else round(100 * first_close_off, 1), lean and round(lean)))
print(f'{sys.argv[1]} epoch {epoch}: {episodes} episodes')
for kind, count in sorted(kinds.items(), key=lambda kv: -kv[1]):
    rows = [d for d in detail if d[0] == kind]
    print(f'  {count:3d}  {kind}  | command flips median {np.median([d[1] for d in rows]):.0f}, cube raised at most '
          f'{np.median([d[3] for d in rows]):.1f} cm (median), lean at first close '
          f'{np.median([d[5] for d in rows if d[5] is not None]) if any(d[5] is not None for d in rows) else float("nan"):.0f} deg')
