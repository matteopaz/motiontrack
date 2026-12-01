"""Reach of the arm under teleop, and whether it jams after being sent to the edge.

For each task: slam the target far out (and far in) at several heights and sides, then ask for the start pose again.

    .venv-panda/bin/python scripts/reach_check.py [task ...]
"""
import logging
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from panda_sim import PandaSim  # noqa: E402

logging.disable(logging.WARNING)
DOWN = [2 ** -.5, 2 ** -.5, 0, 0]
for task in sys.argv[1:] or ['Square', 'Lift', 'Can', 'Blocks']:
    sim = PandaSim(task)
    joints = np.asarray(sim.env.robots[0]._ref_joint_pos_indexes)
    for label, x in (('far', 1.), ('near', -1.)):
        elbow, short, stuck, reach, tilt = [], [], 0, [], []
        for y in (-.25, 0, .25):
            for height in (.03, .1, .15, .2, .25, .3, .4, .48):
                sim.reset()
                goal = [x, y * (4 if x > 0 else 1), sim.table_z + height]
                for _ in range(int(2.5 * sim.rate)):
                    sim.set_target(goal, DOWN, True)
                    sim.step()
                position, rotation = sim.eef()
                elbow.append(np.degrees(sim.data.qpos[joints][3]))
                short.append(100 * np.linalg.norm(position - sim.target_p))
                tilt.append(np.degrees(np.arccos(np.clip(-rotation[2, 2], -1, 1))))
                if y == 0:
                    reach.append(position[0])
                for _ in range(int(3 * sim.rate)):
                    sim.set_target(sim.home_p, DOWN, True)
                    sim.step()
                stuck += np.linalg.norm(sim.eef()[0] - sim.home_p) > .012
        print(f'{task} ({sim.controller}) {label}: stuck after coming back {stuck}/{len(elbow)}; gripper x {min(reach):.2f} to '
              f'{max(reach):.2f} over the heights; tilt up to {max(tilt):.0f} deg; short of target by up to '
              f'{max(short):.1f} cm (median {np.median(short):.1f}); straightest elbow {max(elbow):.0f} deg')
