"""What happens in the episodes a Can policy fails?

    python why_fail_can.py <set>/<run> <epoch> [episodes]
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
horizon = round(max(20., 2 * max(meta['seconds'])) * meta['control_hz'])
path = [p for p in glob.glob(str(run / '*/models/model_epoch_*.pth')) if re.search(rf'epoch_{epoch}\.pth', p)][0]
policy = FileUtils.policy_from_checkpoint(ckpt_path=path, device=torch.device('cpu'))[0]
sim = common.load_sim(meta['sim_dir'], meta['task'], meta['controller'])
common.match_start(sim, np.array(meta['start_joints']))
env = sim.env
low = np.array([env.bin2_pos[0], env.bin2_pos[1]])
high = low + np.array(env.bin_size[:2]) / 2
kinds = {}
for seed in range(episodes):
    common.start_fresh(sim, seed)
    policy.start_episode()
    body = env.obj_body_id['Can']
    can0 = env.sim.data.body_xpos[body].copy()
    closes = flips = 0
    last = False
    moved_before = tipped_before = 0.
    raised = 0.
    carried = False            # the can was at least 5 cm up with the gripper closed
    let_go_at = None
    for tick in range(horizon):
        seen = common.observe(sim, meta['obs_keys'])
        p, r, closed = common.decode(policy(ob=seen), *sim.eef())
        can = env.sim.data.body_xpos[body]
        up = env.sim.data.body_xmat[body].reshape(3, 3)[2, 2]
        if closed and not last:
            closes += 1
        flips += closed != last
        if closes == 0:
            moved_before = max(moved_before, float(np.linalg.norm((can - can0)[:2])))
            tipped_before = max(tipped_before, float(np.degrees(np.arccos(np.clip(up, -1, 1)))))
        raised = max(raised, float(can[2] - can0[2]))
        if closed and can[2] - can0[2] > .05:
            carried = True
        if carried and last and not closed and let_go_at is None:
            let_go_at = can.copy()
        last = closed
        common.command(sim, p, r, closed)
        sim.step()
        if sim.finished is not None:
            break
    if sim.finished is not None:
        kind = 'succeeded'
    elif closes == 0:
        kind = 'never closed the gripper'
    elif not carried and (moved_before > .03 or tipped_before > 20):
        kind = 'knocked the can (moved over 3 cm or tipped over 20 deg) before closing'
    elif not carried:
        kind = 'closed without getting the can off the floor'
    elif let_go_at is None:
        kind = 'picked the can up and never let go'
    elif np.all(let_go_at[:2] > low) and np.all(let_go_at[:2] < high):
        kind = 'let go over its compartment, not counted as placed'
    elif let_go_at[1] < env.bin2_pos[1] - env.bin_size[1] / 2:
        kind = 'let go before reaching the second bin'
    else:
        kind = 'let go over the second bin, outside its compartment'
    kinds.setdefault(kind, []).append((flips, round(100 * raised, 1)))
print(f'{sys.argv[1]} epoch {epoch}: {episodes} episodes')
for kind, rows in sorted(kinds.items(), key=lambda kv: -len(kv[1])):
    print(f'  {len(rows):3d}  {kind}  | command flips median {np.median([r[0] for r in rows]):.0f}, can raised at most {np.median([r[1] for r in rows]):.1f} cm (median)')
