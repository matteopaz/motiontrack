"""Replay robomimic's recorded actions from each demo's first state and compare with the recorded trajectory.

    <python> scripts/replay_check.py [demos per set, default 8] [output csv]

Builds the environment from the file's own settings (not our PandaSim), so it can be run under any
robosuite / mujoco version to test whether that version reproduces the files.
"""
import csv
import json
import logging
import pathlib
import sys

import h5py
import mujoco
import numpy as np
import robosuite

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import demos  # noqa: E402

logging.disable(logging.WARNING)
count = int(sys.argv[1]) if len(sys.argv) > 1 else 8
rows = []
for task in ('Lift', 'Can', 'Square', 'ToolHang'):
    for dataset in demos.available(task):
        with h5py.File(demos.path(task, dataset)) as file:
            args = json.loads(file['data'].attrs['env_args'])
        options = dict(args['env_kwargs'], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
        env = robosuite.make(args['env_name'], **options)
        wins, drift = 0, []
        for index in range(count):
            demo = demos.load(task, dataset, index)
            env.reset()
            env.reset_from_xml_string(env.edit_model_xml(demo['xml']))
            env.sim.reset()
            env.sim.set_state_from_flattened(demo['states'][0])
            env.sim.forward()
            nq, success, worst = env.sim.model.nq, False, 0.
            # Unused objects are parked far away; leave them out of the drift.
            near = np.abs(demo['states'][:, 1:1 + nq]).max(axis=0) < 5
            for step, action in enumerate(demo['actions']):
                env.step(action)
                success = success or bool(env._check_success())
                if step + 1 < len(demo['states']):
                    error = env.sim.get_state().flatten()[1:1 + nq] - demo['states'][step + 1][1:1 + nq]
                    worst = max(worst, float(np.abs(error[near]).max()))
            wins += success
            drift.append(worst)
        rows.append(dict(task=task, dataset=dataset, demos=count, replays_succeeding=wins,
                         drift_median=round(float(np.median(drift)), 6), drift_max=round(max(drift), 6),
                         mujoco=mujoco.__version__, robosuite=robosuite.__version__))
        print(rows[-1], flush=True)
if len(sys.argv) > 2:
    with open(sys.argv[2], 'w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
