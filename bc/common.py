"""What the behaviour-cloning scripts share: safe reads of recordings, the action encoding, the simulator.

A recording is what `PandaSim.save_run` appends to `recordings/panda/<task>.hdf5`: per 50 Hz tick the simulator
state, robomimic's observations, and as the action the pose the arm controller was following on that tick
(position, rotation vector, gripper), with the controller's name on each run. Policies are trained on those runs
and rolled out in the same simulator code, under the same controller, that recorded them.
"""
import os

# Never take a lock on a file the recorder may be appending to: a held lock makes its next save fail.
os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')

import json  # noqa: E402
import logging  # noqa: E402
import pathlib  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import h5py  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / 'out'
# robomimic's action units (robosuite's OSC_POSE): one unit is 5 cm, or 0.5 rad, toward the target.
STEP_M, STEP_RAD = .05, .5
# What the robomimic paper's state-input policies see.
OBS_KEYS = ('robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos', 'object')


def skip_language_model():
    """Call before importing anything from robomimic.

    robomimic loads a 1.6 GB CLIP text model the moment it is imported, to embed task descriptions for
    language-conditioned datasets. State-input behaviour cloning never asks it for anything, and the model is not
    on this machine, so a stand-in module takes its place: the same names, and an error if an embedding is ever
    asked for. The networks and the training are untouched.
    """
    import types

    import robomimic.utils
    name = 'robomimic.utils.lang_utils'
    if name not in sys.modules:
        def missing(*args, **kwargs):
            raise RuntimeError('the language model is not loaded (bc/common.py skip_language_model)')
        stand_in = types.ModuleType(name)
        stand_in.LANG_EMB_OBS_KEY, stand_in.get_lang_emb, stand_in.get_lang_emb_shape = 'lang_emb', missing, missing
        sys.modules[name] = robomimic.utils.lang_utils = stand_in


def snapshot(source, folder):
    """A private copy of a recording that may still be growing. Only the copy is ever opened."""
    source, folder = pathlib.Path(source).resolve(), pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    copy = folder / f'source-{source.parents[2].name}-{source.name}'
    for _ in range(20):
        before = source.stat()
        shutil.copyfile(source, copy)
        after = source.stat()
        if (before.st_mtime_ns, before.st_size) == (after.st_mtime_ns, after.st_size):
            try:
                with h5py.File(copy, 'r') as file:
                    len(file['data'])
                return copy
            except (OSError, KeyError):
                pass  # caught in the middle of a save: copy again
        time.sleep(.3)
    raise RuntimeError(f'{source} kept changing while it was being copied')


def runs(file):
    """The names of a recording's runs, in the order they were saved."""
    return sorted(file['data'], key=lambda name: int(name.split('_')[1]))


# The furthest ahead of the gripper a policy's action may put the target, in action units (40 cm). The hand was
# at most 32 cm ahead in the recordings; this only stops a policy that has gone wrong from asking for metres.
MOST = 8.
# Two episodes start from the same arm pose when no joint differs by more than this (start-pose noise is 0.02 rad).
START_RAD = .15


def encode(target_p, target_r, eef_p, eef_r, closed):
    """The action that asks for a target pose, in robomimic's form: the step from the gripper to the target in
    units of 5 cm and 0.5 rad, then the gripper (-1 open, +1 closed). Takes one pose or a row of them.

    robosuite's controller clips such a step to one unit; ours follows the target itself, however far ahead, so
    the step is kept whole. Cutting it at one unit was tried: replayed, only 4 of 12 recorded Lift runs still
    succeeded, because our arm moves faster the further ahead the target is.
    """
    move = (np.asarray(target_p, float) - eef_p) / STEP_M
    turn = Rotation.from_matrix(np.asarray(target_r, float) @ np.swapaxes(np.asarray(eef_r, float), -1, -2)).as_rotvec()
    grip = np.where(np.asarray(closed, bool), 1., -1.)
    return np.concatenate([move, turn / STEP_RAD, grip[..., None]], axis=-1)


def decode(action, eef_p, eef_r):
    """The target pose an action asks for from where the gripper is now: (position, rotation matrix, closed)."""
    action = np.nan_to_num(np.asarray(action, float), posinf=MOST, neginf=-MOST)
    move = np.clip(action[:3], -MOST, MOST)
    return eef_p + STEP_M * move, Rotation.from_rotvec(STEP_RAD * action[3:6]).as_matrix() @ eef_r, bool(action[6] > 0)


def load_sim(sim_dir, task, controller):
    """The simulator from the checkout that made a recording, running the controller the recording names."""
    sim_dir = pathlib.Path(sim_dir).resolve()
    module = sys.modules.get('panda_sim')
    if module is None:
        logging.disable(logging.WARNING)  # robosuite's notices about controllers this robot does not have
        sys.path.insert(0, str(sim_dir))
        import panda_sim as module
    if pathlib.Path(module.__file__).resolve().parent != sim_dir:
        raise RuntimeError(f'this process already runs the simulator from {module.__file__}, not {sim_dir}')
    # Its own empty folder for saved runs: the real recordings are never opened or written from here.
    return module.PandaSim(task, controller=controller, recordings=tempfile.mkdtemp(prefix='bc-sim-'))


def task_of(sim_dir, env_name):
    """The harness's name for a robosuite environment ('PickPlaceCan' is 'Can')."""
    load = sys.modules.get('panda_sim')
    if load is None:
        logging.disable(logging.WARNING)
        sys.path.insert(0, str(pathlib.Path(sim_dir).resolve()))
        import panda_sim as load
    for name, spec in load.TASKS.items():
        if spec['env'] == env_name:
            return name
    raise KeyError(f'no task in {sim_dir} runs {env_name}')


def command(sim, target_p, target_r, closed):
    """Hand the simulator a target as a recording holds it: the pose its controller follows on the next tick."""
    target_p, target_r = np.array(target_p, float), np.array(target_r, float)
    if sim.controller == 'camteleop':
        # Its own entry point keeps the finger pads off the table, as it did while recording. The page also sent
        # the target's velocity for the controller to lead with; a recording does not hold it, so it is worked
        # out from how far the target has moved since the last tick.
        last, now, lead = getattr(sim, 'bc_last', None), float(sim.data.time), None
        if last is not None and 0 < now - last[0] < .1:
            span = now - last[0]
            lead = dict(linear=((target_p - last[1]) / span).tolist(), ms=2000 * span,
                        angular=(Rotation.from_matrix(target_r @ last[2].T).as_rotvec() / span).tolist())
        sim.bc_last = now, target_p, target_r
        sim.set_target_camteleop(target_p, target_r, not closed, lead)
    elif sim.controller == 'ours':
        sim.target_p, sim.target_r, sim.closed, sim.following = target_p, target_r, bool(closed), True
        if sim.started is None:
            sim.started = float(sim.data.time)
    else:
        raise ValueError(f'no rollouts under the {sim.controller!r} controller: robomimic\'s own trainer covers it')


def look_again(sim):
    """Observations as a running simulator has them.

    robosuite works out an object's pose relative to the gripper from values it cached on its previous look, so on
    the first look after a reset those entries are zeros (on Can: 7 of the 14 object numbers), or still describe
    the pose before a restore. A recording never holds that look, because it starts at the operator's first
    command, ticks later; a rollout would feed it to the policy as its first observation.
    """
    sim.obs = sim.env._get_observations(force_update=True)
    sim.bc_last = None


def start_from(sim, state, xml):
    """Put the simulator at a recorded run's first state, in that run's own model."""
    sim.demo = dict(dataset='recording', index=0, seconds=0., state=np.asarray(state), xml=xml)
    sim.reset()
    look_again(sim)


def start_fresh(sim, seed):
    """A new episode as the recorder starts one: the same start pose, the task's own random placement."""
    np.random.seed(seed % 2 ** 32)
    rng = getattr(sim.env, 'rng', None)
    if rng is not None:  # in place: the placement samplers hold this same generator
        rng.bit_generator.state = np.random.default_rng(seed).bit_generator.state
    sim.demo = None
    sim.reset()
    look_again(sim)


def match_start(sim, joints):
    """Make new episodes start from the arm pose the recorded runs started from.

    A task's start pose is a setting of the simulator and has changed between sessions (Can's did, mid-evening),
    so the pose is taken from the runs themselves: the simulator is tried as it is, then with robosuite's own
    start, then with the tucked start, until a fresh episode begins within start-pose noise of `joints`.
    """
    ways = (lambda: None, lambda: setattr(sim, 'tucked', False),
            lambda: (setattr(sim, 'tucked', True), setattr(sim, 'spec', {**sim.spec, 'tucked': True})))
    for way in ways:
        way()
        start_fresh(sim, 0)
        if np.abs(sim.observation()['robot0_joint_pos'] - joints).max() < START_RAD:
            return
    raise RuntimeError(f'no start pose of this simulator is the one the recorded runs began from ({joints})')


def observe(sim, keys=OBS_KEYS):
    """What the policy sees: the same observations, built by the same code, as the recorder saved."""
    seen = sim.observation()
    return {key: np.asarray(seen[key], float) for key in keys}


def gripper_poses(sim, states):
    """The grip point's position and rotation at each recorded simulator state (time, joint positions, speeds)."""
    import mujoco
    model, data = sim.model, sim.data
    states = np.asarray(states)
    if states.shape[1] != 1 + model.nq + model.nv:
        raise ValueError(f'states of width {states.shape[1]} do not fit this task ({1 + model.nq + model.nv})')
    keep = data.qpos.copy()
    positions, rotations = np.empty((len(states), 3)), np.empty((len(states), 3, 3))
    for k, state in enumerate(states):
        data.qpos[:] = state[1:1 + model.nq]
        mujoco.mj_kinematics(model, data)
        positions[k], rotations[k] = sim.eef()
    data.qpos[:] = keep
    mujoco.mj_kinematics(model, data)
    return positions, rotations


def read_meta(dataset):
    """What prepare.py wrote about a training file: task, controller, tick rate, simulator checkout, sources."""
    with h5py.File(dataset, 'r') as file:
        return json.loads(file['data'].attrs['bc'])
