"""Compare the scene we build for each task with the scene stored in robomimic's demo files.

    .venv-panda/bin/python scripts/compare_scenes.py [demos per set, default 5]
"""
import logging
import pathlib
import sys

import mujoco
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import demos  # noqa: E402
from panda_sim import PandaSim  # noqa: E402

logging.disable(logging.WARNING)
BODY, GEOM = mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_GEOM


def names(model, kind, count):
    return {mujoco.mj_id2name(model, kind, i): i for i in range(count)}


def compare(ours, theirs):
    ob, tb = names(ours, BODY, ours.nbody), names(theirs, BODY, theirs.nbody)
    og, tg = names(ours, GEOM, ours.ngeom), names(theirs, GEOM, theirs.ngeom)
    bodies = [n for n in ob if n in tb]
    fixed = [n for n in bodies if ours.body_weldid[ob[n]] == 0]
    moving = [n for n in bodies if n not in fixed]
    geoms = [n for n in og if n and n in tg]
    gap = lambda a, b, pairs: max((float(np.abs(a[i] - b[j]).max()) for i, j in pairs), default=0.)
    return dict(
        fixed_position=gap(ours.body_pos, theirs.body_pos, [(ob[n], tb[n]) for n in fixed]),
        moving_mass=gap(ours.body_mass, theirs.body_mass, [(ob[n], tb[n]) for n in moving]),
        fixed_mass=gap(ours.body_mass, theirs.body_mass, [(ob[n], tb[n]) for n in fixed]),
        geom_size=gap(ours.geom_size, theirs.geom_size, [(og[n], tg[n]) for n in geoms]),
        geom_position=gap(ours.geom_pos, theirs.geom_pos, [(og[n], tg[n]) for n in geoms]),
        friction=gap(ours.geom_friction, theirs.geom_friction, [(og[n], tg[n]) for n in geoms]),
        timestep=abs(ours.opt.timestep - theirs.opt.timestep),
        extra_bodies=len(set(ob) ^ set(tb)))


count = int(sys.argv[1]) if len(sys.argv) > 1 else 5
keys = None
for task in ('Lift', 'Can', 'Square', 'ToolHang'):
    sim = PandaSim(task)
    fresh = sim.env.sim.model._model
    for dataset in demos.available(task):
        built, paired, state = {}, {}, 0.
        for index in range(count):
            demo = demos.load(task, dataset, index)
            theirs = mujoco.MjModel.from_xml_string(sim.env.edit_model_xml(demo['xml']))
            for key, value in compare(fresh, theirs).items():
                built[key] = max(built.get(key, 0.), value)
            sim.pair(dataset, index)
            for key, value in compare(sim.env.sim.model._model, theirs).items():
                paired[key] = max(paired.get(key, 0.), value)
            state = max(state, float(np.abs(sim.env.sim.get_state().flatten() - demo['states'][0]).max()))
        if keys is None:
            keys = list(built)
            print('largest difference over', count, 'demos per set; "built" = our own scene, "paired" = after a paired start')
            print(f"{'':22}" + ''.join(f'{key:>15}' for key in keys) + f"{'start_state':>15}")
        for label, row in (('built', built), ('paired', paired)):
            print(f'{task:9}{dataset:4}{label:9}' + ''.join(f'{row[key]:15.2e}' for key in keys)
                  + (f'{state:15.2e}' if label == 'paired' else ''))
        sim.pair()
