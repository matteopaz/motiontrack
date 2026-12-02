"""Panda arm driven by the block-task hand pipeline, using robomimic's controller.

Runs in `.venv-panda` (robosuite), separate from the iiwa pipeline in `.venv`.
The browser sends the same spring-filtered hand pose the block task draws; here
it becomes a robosuite OSC_POSE delta action at the benchmark's 20 Hz.
"""
import json
import os
import pathlib
import time
import h5py
import numpy as np
import mujoco
import robosuite
import robosuite.macros
from robosuite.controllers import load_composite_controller_config
from robosuite.environments.manipulation.lift import Lift
from robosuite.models.arenas import TableArena
from robosuite.models.objects import BoxObject
from robosuite.models.tasks import ManipulationTask
from scipy.spatial.transform import Rotation
import demos
from panda_control import OurController
from camteleop_control import CamTeleopController

# Images are stored top row first, as robomimic's datasets are.
robosuite.macros.IMAGE_CONVENTION = 'opencv'
RECORDINGS = pathlib.Path(__file__).resolve().parent / 'recordings' / 'panda'
# What the robomimic paper trains on: 84 px front and wrist views (Tool Hang: 240 px side and wrist views).
CAMERAS = dict(names=('agentview', 'robot0_eye_in_hand'), size=84)
# Low-dim observations saved per step, under robomimic's names.
LOW_DIM = ('robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos', 'robot0_gripper_qvel',
           'robot0_joint_pos', 'robot0_joint_vel')
# Steps kept after the first success, as in robomimic's files.
SUCCESS_TAIL = 4
# Longest run kept in memory: 5 minutes.
MAX_RUN_STEPS = 15000

# Start pose for unpaired episodes: arm tucked back with the elbow folded, gripper straight down 10 cm above
# the table at x about -0.24 (robosuite's own start is 20 cm up and 14 cm further out, over the middle of the
# table). The elbow is 12 degrees from its fold limit. Paired starts restore the demo's pose.
START_QPOS = np.array([0., .439, 0., -2.855, 0., 3.294, .785])
CONTROL_HZ = 20
OUR_HZ = 50
# robosuite OSC_POSE delta limits for a full-scale (+-1) action.
MAX_STEP_M = .05
MAX_STEP_RAD = .5
# Hand frame from the block task: +Y along the fingers, +Z out of the palm.
# Palm down with fingers forward is the pose that maps to the gripper at reset.
PALM_DOWN = np.array([[0., 1, 0], [1, 0, 0], [0, 0, -1]])
# Grip-site target limits over the table, relative to the table top.
REACH = dict(x=(-.42, .45), y=(-.50, .50), z=(.015, .50))
# Largest allowed distance from the shoulder to the wrist of a target pose (the fingertips reach about 0.2 m
# further). A straight elbow is 0.719; robomimic's controller jams there and cannot bend the elbow again.
# scripts/reach_check.py: no jams at 0.67, jams from 0.69. Human demos on Can and Square go to 0.719.
REACH_RADIUS = .67
# The arm is straight with the elbow (joint 4) near -28 degrees; its limit beyond that is -4.
ELBOW_PAST_STRAIGHT = np.radians(-24)
UNJAM_STEPS = (12, 10)  # control steps pushing out, then resting
REACH_RADIUS_OURS = .715
# On our controller the gripper is not tipped automatically at the FAR edge: with tipping, low far targets ended
# 5 to 39 cm short with a wrist joint on its stop (2026-12-01). Near the base it is tipped back (EDGE_TILT[0]),
# which is what lets the gripper come back to the near edge of the table.
EDGE_TILT_OUT_OURS = 0
# Closest the wrist may come to the vertical line through the shoulder.
REACH_INNER = .20
# How far the gripper may be tipped automatically at the edges of the reach, degrees: (toward the base, outward).
EDGE_TILT = (40, 70)
# Largest lean of the gripper from straight down, degrees (Tool Hang needs more to hook the tool).
MAX_TILT = 30
# Lean cap on our controller, as in the 21:02 Square success on 11-30. 180 (no cap) was tried on 2026-12-01 late
# and withdrawn with the pitch calibration it went with.
MAX_TILT_OURS = 45

# The block task's five blocks, shrunk to fit the Panda's 8 cm gripper and
# pulled in to stay inside its reach. (name, rgb, full size, x, y)
BLOCKS = [
    ('teal block', (.22, .61, .57), (.046, .046, .046), -.055, .147),
    ('coral block', (.85, .47, .39), (.044, .044, .044), -.068, -.119),
    ('gold block', (.89, .70, .31), (.040, .062, .032), .017, .014),
    ('blue block', (.31, .49, .76), (.046, .046, .046), .100, -.161),
    ('green block', (.51, .65, .38), (.042, .042, .042), .108, .175),
]


class PandaBlocks(Lift):
    """Table with the block task's blocks. There is no success criterion."""

    def _load_model(self):
        # Skip Lift's cube, keep the robot/arena setup it does.
        super(Lift, self)._load_model()
        xpos = self.robots[0].robot_model.base_xpos_offset['table'](self.table_full_size[0])
        self.robots[0].robot_model.set_base_xpos(xpos)
        arena = TableArena(table_full_size=self.table_full_size, table_friction=self.table_friction,
                           table_offset=self.table_offset)
        arena.set_origin([0, 0, 0])
        self.blocks = [BoxObject(name=f'block{i}', size=[s / 2 for s in size], rgba=[*rgb, 1])
                       for i, (_, rgb, size, _, _) in enumerate(BLOCKS)]
        self.model = ManipulationTask(mujoco_arena=arena,
                                      mujoco_robots=[robot.robot_model for robot in self.robots],
                                      mujoco_objects=self.blocks)

    def _setup_references(self):
        super(Lift, self)._setup_references()
        self.block_body_ids = [self.sim.model.body_name2id(block.root_body) for block in self.blocks]

    def _reset_internal(self):
        super(Lift, self)._reset_internal()
        top = self.table_offset[2]
        for block, (_, _, size, x, y) in zip(self.blocks, BLOCKS):
            self.sim.data.set_joint_qpos(block.joints[0], np.array([x, y, top + size[2] / 2 + .002, 1, 0, 0, 0]))

    def reward(self, action=None):
        return 0.

    def _check_success(self):
        return False


# The smoke-test scene plus the single-arm robomimic tasks (Transport needs two
# arms). robomimic tasks keep robosuite's default start-pose noise and object
# placement so episodes are drawn the way the human demonstrations were.
TASKS = {
    # Not a benchmark task, so it runs our controller (panda_control.py) at 50 Hz instead of robomimic's at 20.
    'Blocks': dict(env=PandaBlocks, label='Blocks', goal='Free play: move the blocks around.', noise=None,
                   controller='ours'),
    'Lift': dict(env='Lift', label='Lift', goal='Lift the cube off the table.'),
    'Can': dict(env='PickPlaceCan', label='Can', goal='Move the can into its compartment of the other bin.',
                reach=dict(y=(-.50, .50)),
                # Starts from robosuite's own pose, where robomimic's Can demonstrations started, not tucked back.
                tucked=False,
                ),
    'Square': dict(env='NutAssemblySquare', label='Square', goal='Put the square nut on the square peg.'),
    'ToolHang': dict(env='ToolHang', label='Tool Hang', max_tilt=80,
                     goal='Insert the hook into the stand, then hang the wrench on it.',
                     cameras=dict(names=('sideview', 'robot0_eye_in_hand'), size=240)),
}


def rotation_vector(matrix):
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(matrix, float).ravel())
    if quat[0] < 0:
        quat = -quat
    norm = np.linalg.norm(quat[1:])
    if norm < 1e-9:
        return np.zeros(3)
    return quat[1:] / norm * 2 * np.arctan2(norm, quat[0])


def quat_matrix(wxyz):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, np.asarray(wxyz, float) / np.linalg.norm(wxyz))
    return matrix.reshape(3, 3)


def pose_action(target_p, target_r, eef_p, eef_r, closed):
    """Normalized OSC_POSE delta action that moves the gripper toward a target pose.

    Inside one step's range the controller goal equals the target; beyond it the
    action saturates, exactly as a human demonstrator's device input would.
    """
    position = np.clip((np.asarray(target_p) - eef_p) / MAX_STEP_M, -1, 1)
    rotation = np.clip(rotation_vector(np.asarray(target_r) @ np.asarray(eef_r).T) / MAX_STEP_RAD, -1, 1)
    return np.r_[position, rotation, 1. if closed else -1.]


def texture_color(model, material):
    """Mean color of a material's texture, so textured surfaces draw as flat colors."""
    rgba = model.mat_rgba[material].copy()
    textures = model.mat_texid[material]
    texture = int(textures[textures >= 0][0]) if np.any(textures >= 0) else -1
    if texture >= 0:
        channels = int(model.tex_nchannel[texture])
        count = int(model.tex_width[texture]) * int(model.tex_height[texture]) * channels
        start = int(model.tex_adr[texture])
        pixels = np.asarray(model.tex_data[start:start + count], float).reshape(-1, channels)
        rgba[:3] *= pixels[:, :3].mean(axis=0) / 255
    return rgba


CONTROLLERS = ('ours', 'robomimic', 'camteleop')
# Controllers that take the target pose itself and set joint torques on every physics step.
TORQUE_CONTROLLERS = dict(ours=OurController, camteleop=CamTeleopController)
TABLE_CLEARANCE = .002  # m the fingertip pads are kept above the table under cam-teleop's mapping, as in its playground


class PandaSim:
    def __init__(self, task='Blocks', images=False, recordings=RECORDINGS, controller=None, tucked=True):
        # tucked: unpaired episodes start from START_QPOS instead of robosuite's pose over the table's middle.
        self.tucked = tucked
        # Instant joints (PANDA_INSTANT=1, our controller only, off by default): the inverse-kinematics solution
        # is written straight to the joints every tick, with no arm dynamics and no speed limits.
        self.instant = os.environ.get('PANDA_INSTANT') == '1'
        # controller: 'ours' (panda_control.py, 50 Hz), 'robomimic' (robosuite's OSC_POSE, 20 Hz) or 'camteleop'
        # (cam-teleop's differential IK, camteleop_control.py; targets are then taken as cam-teleop's mapping
        # gives them). Default from PANDA_CONTROLLER, else ours (user decision 2026-11-30).
        self.default_choice = self.choice = controller or os.environ.get('PANDA_CONTROLLER', 'ours')
        assert self.choice in CONTROLLERS
        # images: also render the benchmark's camera views each step and save them. Off: the comparison is state only.
        self.images, self.recordings = images, pathlib.Path(recordings)
        self.config = load_composite_controller_config(controller='BASIC', robot='Panda')
        arm = self.config['body_parts']['right']
        assert arm['type'] == 'OSC_POSE' and arm['input_type'] == 'delta', arm
        assert max(arm['output_max'][:3]) == MAX_STEP_M and max(arm['output_max'][3:]) == MAX_STEP_RAD, arm
        self.epoch = 0
        self.model_id = 0
        self.env = None
        self.load(task)

    def load(self, task):
        spec = TASKS[task]
        scored = task != 'Blocks'
        cameras = spec.get('cameras', CAMERAS) if scored and self.images else None
        options = dict(robots='Panda', controller_configs=self.config, has_renderer=False,
                       has_offscreen_renderer=bool(cameras), use_camera_obs=bool(cameras), use_object_obs=scored,
                       control_freq=CONTROL_HZ, ignore_done=True,
                       initialization_noise=spec.get('noise', 'default'))
        if cameras:
            options.update(camera_names=list(cameras['names']), camera_heights=cameras['size'],
                           camera_widths=cameras['size'])
        env = spec['env'](**options) if isinstance(spec['env'], type) else robosuite.make(spec['env'], **options)
        if self.env is not None:
            self.env.close()
        self.env, self.task, self.spec, self.scored, self.options = env, task, spec, scored, options
        # Blocks is not a benchmark task: it never runs robomimic's controller.
        self.controller = spec.get('controller', self.choice) if self.choice == 'robomimic' else self.choice
        # Ticks per second: how often targets are read, state is published and a run step is recorded.
        self.rate = spec.get('rate', OUR_HZ if self.controller in TORQUE_CONTROLLERS else CONTROL_HZ)
        self.geom_count = None
        # Paired start: the robomimic demo whose first state each reset restores (None = random start).
        self.demo = None
        self.demos = demos.available(task)
        self.saved_count = self.count_saved()
        self.reset()

    def use_controller(self, name=None):
        """Switch the arm controller (None: back to this process's default) and start a new episode."""
        name = name or self.default_choice
        if name not in CONTROLLERS:
            return False
        if name != self.choice:
            self.choice = name
            self.load(self.task)
        return True

    def recenter(self):
        """cam-teleop's Recenter: the arm returns to its start joints; the hand is taken up afresh after it."""
        if not isinstance(self.ours, CamTeleopController):
            return False
        self.following = False
        self.ours.feedforward = None
        self.ours.recenter()
        return True

    @property
    def recentering(self):
        return isinstance(self.ours, CamTeleopController) and self.ours.joint_goal is not None

    def pair(self, dataset=None, index=0):
        """Start episodes from a robomimic demo's first state; dataset None returns to random starts."""
        if dataset is None:
            self.demo = None
        else:
            if dataset not in self.demos or not isinstance(index, int) or not 0 <= index < self.demos[dataset]:
                return False
            demo = demos.load(self.task, dataset, index)
            self.demo = dict(dataset=dataset, index=index, seconds=demo['seconds'],
                             state=demo['states'][0], xml=demo['xml'])
        self.reset()
        return True

    def reset(self):
        # robosuite rebuilds its robot on every reset from this config. A paired start keeps robosuite's own
        # start joints: the demo's state is restored anyway, and robomimic's controller uses the start joints as
        # the posture it pulls toward, which must stay as it was when the demo was made.
        tucked = self.tucked and self.spec.get('tucked', True) and not self.demo
        self.env.robot_configs[0]['initial_qpos'] = START_QPOS.copy() if tucked else None
        self.obs = self.env.reset()
        if self.demo:
            # robomimic's own restore: the demo's model, then its first simulator state.
            self.env.reset_from_xml_string(self.env.edit_model_xml(self.demo['xml']))
            self.env.sim.reset()
            self.env.sim.set_state_from_flattened(self.demo['state'])
            self.env.sim.forward()
            self.obs = self.env._get_observations(force_update=True)
        self.model = self.env.sim.model._model
        self.data = self.env.sim.data._data
        self.site = self.env.robots[0].eef_site_id['right']
        self.home_p, self.home_r = self.eef()
        # Hand rotation -> gripper rotation is the identity (user requirement 2026-11-30): the hand's frame IS the
        # gripper's. Hand frame: +z out of the palm, +y along the fingers, +x = y cross z, which points to the
        # operator's left with the palm down. Gripper frame: +z along its fingers (the approach direction), and
        # with the gripper straight down in its usual spin +x is world +y (left) and +y is world +x (forward).
        # So the direction along the gripper's fingers is always the palm's normal. (The start pose leans a few
        # degrees and is spun by the start-pose noise; the first command squares it up.)
        self.hand_to_grip = np.eye(3)
        table = getattr(self.env, 'table_offset', None)
        if table is None:
            table = self.env.bin1_pos  # PickPlace has two bins instead of one table
        self.table_z = float(table[2])
        self.shoulder = self.data.body('robot0_link2').xpos.copy()
        self.elbow = self.env.robots[0]._ref_joint_pos_indexes[3]
        self.unjam = None
        # Our controller does not jam with the arm straight, so it may extend fully: wrist out to 0.715 m and
        # the gripper tipped up to level, in line with the arm (scripts/reach_check.py style test: 0 of 15 stuck).
        ours = self.controller == 'ours'
        self.reach_radius = self.spec.get('reach_radius', REACH_RADIUS_OURS if ours else REACH_RADIUS)
        self.edge_out = self.spec.get('edge_out', EDGE_TILT_OUT_OURS if ours else EDGE_TILT[1])
        self.edge_in = EDGE_TILT[0]
        self.max_tilt = np.radians(self.spec.get('max_tilt', MAX_TILT_OURS if self.controller == 'ours' else MAX_TILT))
        # The wrist (where the last three joint axes meet) seen from the grip site, in the gripper's frame.
        self.wrist_local = self.home_r.T @ (self.data.body('robot0_link6').xpos - self.home_p)
        self.target_p, self.target_r, self.closed = self.home_p.copy(), self.home_r.copy(), False
        self.ours = None
        if self.controller in TORQUE_CONTROLLERS:
            robot = self.env.robots[0]
            self.ours = TORQUE_CONTROLLERS[self.controller](
                self.model, self.data, self.site, robot._ref_arm_joint_vel_indexes,
                robot._ref_arm_joint_pos_indexes, robot._ref_arm_joint_actuator_indexes, robot.torque_limits)
            self.pads = [geom for geom in range(self.model.ngeom)
                         if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom) or '').endswith('pad_collision')]
            self.feed_until = 0.
            self.fingers = np.asarray(robot._ref_joint_gripper_actuator_indexes['right'], dtype=int)
            self.last_target = self.target_p.copy()
            self.target_velocity = np.zeros(3)
        self.following = False
        self.visual = [i for i in range(self.model.ngeom)
                       if self.model.geom_group[i] == 1 and self.geom_rgba(i)[3] > .05]
        self.epoch += 1
        # Pages rebuild their scene only when the set of drawn geoms changes.
        if len(self.visual) != self.geom_count:
            self.geom_count = len(self.visual)
            self.model_id += 1
        # Episode clock in simulated seconds: starts at the first command,
        # stops the first time the task's own success check passes.
        self.started = self.finished = None
        # The current run, kept in memory only; nothing is written until save_run().
        self.run = dict(states=[], actions=[], rewards=[], obs={})
        self.saved = False

    def eef(self):
        return self.data.site_xpos[self.site].copy(), self.data.site_xmat[self.site].reshape(3, 3).copy()

    def geom_rgba(self, geom):
        material = self.model.geom_matid[geom]
        return texture_color(self.model, material) if material >= 0 else self.model.geom_rgba[geom]

    def limits(self):
        reach = {**REACH, **self.spec.get('reach', {})}
        return {axis: (low + (self.table_z if axis == 'z' else 0), high + (self.table_z if axis == 'z' else 0))
                for axis, (low, high) in reach.items()}

    def set_target_camteleop(self, position, rotation, grip_open, feed):
        """A target from cam-teleop's mapping: taken as given (the controller's own limits do the rest), except that
        the fingertip pads are kept off the table, as `clampTableTarget` does in its playground. `feed`: the
        target's own velocity, {linear: m/s, angular: rad/s, ms: how long it holds}, or None."""
        if self.recentering:
            return False
        velocity = None
        if isinstance(feed, dict):
            linear, angular = np.asarray(feed['linear'], float), np.asarray(feed['angular'], float)
            span = float(feed['ms'])
            if linear.shape == (3,) and angular.shape == (3,) and np.all(np.isfinite(np.r_[linear, angular, span])):
                velocity = [linear, angular]
                self.feed_until = float(self.data.time) + np.clip(span, 0, 500) / 1000
        # The pads' corners in the gripper's frame, as the fingers are now.
        here_p, here_r = self.eef()
        limits = self.limits()
        lift = -np.inf
        for geom in self.pads:
            centre = here_r.T @ (self.data.geom_xpos[geom] - here_p)
            axes = here_r.T @ self.data.geom_xmat[geom].reshape(3, 3)
            for signs in np.ndindex(2, 2, 2):
                corner = position + rotation @ (centre + axes @ ((2 * np.array(signs) - 1) * self.model.geom_size[geom]))
                if limits['x'][0] <= corner[0] <= limits['x'][1] and limits['y'][0] <= corner[1] <= limits['y'][1]:
                    lift = max(lift, self.table_z + TABLE_CLEARANCE - corner[2])
        if lift >= -1e-9:
            position = position + [0, 0, max(0., lift)]
            if velocity:
                velocity[0][2] = max(0., velocity[0][2])
        self.ours.feedforward = velocity and tuple(velocity)
        self.target_p, self.target_r, self.closed = position, rotation, not grip_open
        self.following = True
        if self.started is None:
            self.started = float(self.data.time)
        return True

    def set_target(self, position, hand_quat, grip_open, feed=None):
        """position: grip-site target in world metres. hand_quat: block-task hand rotation, xyzw."""
        position = np.asarray(position, float)
        x, y, z, w = np.asarray(hand_quat, float)
        if position.shape != (3,) or not np.all(np.isfinite(np.r_[position, x, y, z, w])) or \
                np.linalg.norm([x, y, z, w]) < .1:
            return False
        if self.controller == 'camteleop':
            return self.set_target_camteleop(position, quat_matrix([w, x, y, z]), grip_open, feed)
        limits = self.limits()
        target = np.array([np.clip(position[i], *limits[axis]) for i, axis in enumerate('xyz')])
        self.target_r = quat_matrix([w, x, y, z]) @ self.hand_to_grip
        # Keep the gripper within max_tilt of straight down, tipped toward the side the hand asks for. Further
        # than that the arm has to fold or turn around to follow, and robomimic's controller runs into joint limits.
        axis = self.target_r[:, 2]
        tilt = np.arccos(np.clip(-axis[2], -1, 1))
        if tilt > self.max_tilt:
            hinge = np.cross(axis, [0, 0, -1.])
            size = np.linalg.norm(hinge)
            # Pointing straight up has no side to tip toward: tip it back the way it came from the start pose.
            hinge = hinge / size if size > 1e-6 else np.array([0., 1, 0])
            self.target_r = Rotation.from_rotvec(hinge * (tilt - self.max_tilt)).as_matrix() @ self.target_r
        # The arm's reach is set by its wrist, not its fingertips. At the far edge the gripper tips outward, in line
        # with the arm, so the fingertips reach on while the wrist stays inside REACH_RADIUS; close to the base it
        # tips back toward the base, so the wrist stays outside REACH_INNER. Only when tipping is used up is the
        # target itself moved.
        out = target[:2] - self.shoulder[:2]
        out = np.r_[out / max(np.linalg.norm(out), 1e-9), 0]
        hinge = np.cross([0, 0, -1.], out)  # turning about this tips a downward gripper outward

        # The edge tip is worked out for the hand's turn alone (its lean taken out), and the hand's lean is then
        # put back on top, so tilting the hand always tilts the gripper, also at the edges of the reach.
        axis = self.target_r[:, 2]
        lean_axis = np.cross([0, 0, -1.], axis)
        size = np.linalg.norm(lean_axis)
        lean = Rotation.from_rotvec(lean_axis / size * np.arccos(np.clip(-axis[2], -1, 1))).as_matrix() \
            if size > 1e-6 else np.eye(3)
        level = lean.T @ self.target_r

        def wrist_of(angle):
            rotation = Rotation.from_rotvec(hinge * angle).as_matrix() @ level
            return lean @ rotation, target + rotation @ self.wrist_local - self.shoulder

        rotation, offset = wrist_of(0)
        if np.linalg.norm(offset) > self.reach_radius:
            for angle in np.radians(np.arange(2, self.edge_out + 1, 2)):
                rotation, offset = wrist_of(angle)
                if np.linalg.norm(offset) <= self.reach_radius:
                    break
        elif np.linalg.norm(offset[:2]) < REACH_INNER:
            for angle in np.radians(np.arange(2, self.edge_in + 1, 2)):
                rotation, offset = wrist_of(-angle)
                if np.linalg.norm(offset[:2]) >= REACH_INNER:
                    break
        self.target_r = rotation
        offset = target + rotation @ self.wrist_local - self.shoulder  # with the hand's lean back on
        horizontal = np.linalg.norm(offset[:2])
        allowed = np.sqrt(max(self.reach_radius ** 2 - offset[2] ** 2, 0))
        if horizontal > allowed or horizontal < min(REACH_INNER, allowed):
            keep = min(allowed, max(horizontal, REACH_INNER))
            offset[:2] = (offset[:2] / horizontal if horizontal > 1e-9 else out[:2]) * keep
            target = self.shoulder + offset - self.target_r @ self.wrist_local
        self.target_p = target
        self.closed = not grip_open
        self.following = True
        if self.started is None:
            self.started = float(self.data.time)
        return True

    def forward_reach(self):
        wrist = PALM_DOWN @ self.wrist_local  # grip-to-wrist offset with the gripper straight down
        height = self.home_p[2] + wrist[2] - self.shoulder[2]
        return float(self.shoulder[0] + np.sqrt(max(self.reach_radius ** 2 - height ** 2, 0)) - wrist[0])

    def hold(self):
        self.following = False
        if isinstance(self.ours, CamTeleopController):
            self.ours.feedforward = None

    def step_ours(self):
        """One tick of our controller: the control law runs on every physics step."""
        tick = 1 / self.rate
        # Target velocity for feedforward, from how far the target moved since the last tick.
        moved = (self.target_p - self.last_target) / tick if self.following else np.zeros(3)
        self.target_velocity += .5 * (moved - self.target_velocity)
        speed = np.linalg.norm(self.target_velocity)
        if speed > .8:
            self.target_velocity *= .8 / speed
        self.last_target = self.target_p.copy()
        low, high = self.model.actuator_ctrlrange[self.fingers].T
        # Finger actuators are position servos: one end of each range is open, the other closed.
        self.data.ctrl[self.fingers] = np.where(np.abs(low) > np.abs(high), high, low) if self.closed \
            else np.where(np.abs(low) > np.abs(high), low, high)
        if isinstance(self.ours, CamTeleopController) and self.data.time > self.feed_until:
            self.ours.feedforward = None  # the hand's velocity only holds until its next sample was due
        if self.instant and self.following and isinstance(self.ours, OurController):
            # No arm dynamics: the inverse-kinematics solution for the target pose is written to the joints. They
            # arrive within this one tick, moving evenly through its physics steps with the matching velocity,
            # so a held object is carried along instead of being left behind by a teleport.
            before = self.data.qpos[self.ours.qpos].copy()
            joints = self.ours.snap(self.target_p, self.target_r)
            steps = round(tick / self.model.opt.timestep)
            velocity = (joints - before) / tick
            for k in range(steps):
                self.data.qpos[self.ours.qpos] = before + (joints - before) * (k + 1) / steps
                self.data.qvel[self.ours.dofs] = velocity
                mujoco.mj_step1(self.model, self.data)
                self.data.ctrl[self.ours.actuators] = self.data.qfrc_bias[self.ours.dofs]
                mujoco.mj_step2(self.model, self.data)
            self.data.qpos[self.ours.qpos] = joints
            self.data.qvel[self.ours.dofs] = 0
            mujoco.mj_forward(self.model, self.data)
            return
        for _ in range(round(tick / self.model.opt.timestep)):
            mujoco.mj_step1(self.model, self.data)
            self.ours.apply(self.target_p, self.target_r, self.target_velocity, self.following)
            mujoco.mj_step2(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def step(self):
        position, rotation = self.eef()
        if self.ours:
            # Our controller takes the target pose itself, so that is the recorded action:
            # position, rotation vector, gripper (-1 open, +1 closed).
            action = np.r_[self.target_p, Rotation.from_matrix(self.target_r).as_rotvec(), 1. if self.closed else -1.]
        elif self.following and self.unjam is None and self.data.qpos[self.elbow] > ELBOW_PAST_STRAIGHT:
            self.unjam = 0
        if self.ours:
            pass
        elif self.following and self.unjam is not None:
            # The elbow has gone through straight to its far side, where robomimic's controller pushes it
            # into its joint limit and stays stuck. Free it with the controller's own actions: push the wrist
            # straight out, which brings the elbow back to straight, then command no motion, which lets the
            # controller's pull toward its start posture bend it the right way. Then follow the target again.
            action = np.r_[np.zeros(6), 1. if self.closed else -1.]
            if self.unjam < UNJAM_STEPS[0]:
                out = self.data.body('robot0_link6').xpos - self.shoulder
                action[:3] = out / np.linalg.norm(out)
            self.unjam += 1
            if self.unjam >= sum(UNJAM_STEPS):
                self.unjam = None
        elif self.following:
            action = pose_action(self.target_p, self.target_r, position, rotation, self.closed)
        else:
            action = np.r_[np.zeros(6), 1. if self.closed else -1.]
        run = self.run
        record = (self.scored and self.started is not None and not self.saved
                  and len(run['actions']) < MAX_RUN_STEPS and sum(run['rewards']) <= SUCCESS_TAIL)
        if record:
            run['states'].append(self.env.sim.get_state().flatten())
            run['actions'].append(action)
            for key, value in self.observation().items():
                run['obs'].setdefault(key, []).append(value)
        if self.ours:
            self.step_ours()
            if self.scored:
                self.obs = self.env._get_observations(force_update=True)
        else:
            self.obs = self.env.step(action)[0]
        success = self.scored and self.env._check_success()
        if record:
            run['rewards'].append(float(success))
        if self.started is not None and self.finished is None and success:
            self.finished = float(self.data.time)
        return action

    def observation(self):
        """The current observation under robomimic's dataset names."""
        obs = {key: np.array(self.obs[key]) for key in LOW_DIM}
        obs['object'] = np.array(self.obs['object-state'])
        obs.update({key: np.array(value) for key, value in self.obs.items() if key.endswith('_image')})
        return obs

    def recording_path(self):
        return self.recordings / f'{demos.FILES[self.task]}.hdf5'

    def count_saved(self):
        if not self.scored or not self.recording_path().exists():
            return 0
        with h5py.File(self.recording_path(), 'r') as file:
            return len(file['data'])

    def save_run(self, source=''):
        """Append the current run to recordings/panda/<task>.hdf5 in robomimic's layout. Returns its name."""
        run = self.run
        if not self.scored or self.saved or not run['actions']:
            return None
        self.recordings.mkdir(parents=True, exist_ok=True)
        steps = len(run['actions'])
        with h5py.File(self.recording_path(), 'a') as file:
            data = file.require_group('data')
            if 'env_args' not in data.attrs:
                data.attrs['env_args'] = json.dumps(dict(
                    env_name=self.spec['env'], env_version=robosuite.__version__, type=1,
                    env_kwargs=self.options))
            name = f'demo_{len(data)}'
            demo = data.create_group(name)
            demo['states'] = np.array(run['states'])
            demo['actions'] = np.array(run['actions'])
            demo['rewards'] = np.array(run['rewards'])
            demo['dones'] = np.array(run['rewards'], dtype=np.int64)
            for key, values in run['obs'].items():
                values = np.array(values)
                demo.create_dataset(f'obs/{key}', data=values, compression='gzip' if values.ndim == 4 else None)
            demo.attrs.update(
                num_samples=steps, model_file=self.env.sim.model.get_xml(),
                success=self.finished is not None, source=str(source)[:20],
                # Our clock: first command to first success, in simulated seconds (run length if it failed).
                seconds=(self.finished if self.finished is not None else float(self.data.time)) - self.started,
                paired_dataset=self.demo['dataset'] if self.demo else '',
                paired_index=self.demo['index'] if self.demo else -1,
                paired_seconds=self.demo['seconds'] if self.demo else -1.,
                # 'ours': actions are absolute target poses at control_hz; 'robomimic': its delta actions at 20 Hz.
                controller=self.controller, control_hz=self.rate,
                saved_at=time.strftime('%Y-%m-%dT%H:%M:%S'))
            data.attrs['total'] = int(data.attrs.get('total', 0)) + steps
            self.saved_count = len(data)
        self.saved = True
        return name

    def used_meshes(self):
        m = self.model
        return sorted({int(m.geom_dataid[i]) for i in self.visual if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH})

    def mesh_bytes(self):
        m = self.model
        used = self.used_meshes()
        vertices = [m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]] for i in used]
        faces = [m.mesh_face[m.mesh_faceadr[i]:m.mesh_faceadr[i] + m.mesh_facenum[i]] for i in used]
        return (np.concatenate(vertices).astype('<f4').tobytes() if used else b'') + \
               (np.concatenate(faces).astype('<u4').tobytes() if used else b'')

    def description(self):
        m = self.model
        # Mesh data travels separately as one binary blob (see mesh_bytes):
        # float32 vertices for every used mesh, then uint32 faces.
        meshes, vertices, faces = {}, 0, 0
        for mesh in self.used_meshes():
            n, k = int(m.mesh_vertnum[mesh]), int(m.mesh_facenum[mesh])
            meshes[mesh] = dict(vertex=vertices, vertices=n, face=faces, faces=k)
            vertices += n
            faces += k
        for entry in meshes.values():
            entry['face'] += vertices
        geoms = [dict(type=int(m.geom_type[i]), mesh=int(m.geom_dataid[i]), size=m.geom_size[i].tolist(),
                      rgba=np.asarray(self.geom_rgba(i), float).tolist(),
                      body=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[i]) or '')
                 for i in self.visual]
        blocks = {}
        if hasattr(self.env, 'blocks'):
            blocks = {block.root_body: name for block, (name, *_) in zip(self.env.blocks, BLOCKS)}
        return dict(type='model', control_hz=self.rate, meshes=meshes,
                    tasks=[dict(name=name, label=spec['label']) for name, spec in TASKS.items()],
                    geoms=geoms, blocks=blocks, **self.state())

    def state(self):
        position, rotation = self.eef()
        quat = np.empty(4)
        poses = np.empty((len(self.visual), 7))
        for row, geom in enumerate(self.visual):
            mujoco.mju_mat2Quat(quat, self.data.geom_xmat[geom])
            poses[row, :3] = self.data.geom_xpos[geom]
            poses[row, 3:] = quat
        mujoco.mju_mat2Quat(quat, rotation.ravel())
        target = np.empty(4)
        mujoco.mju_mat2Quat(target, np.ascontiguousarray(self.target_r).ravel())
        home = np.empty(4)
        mujoco.mju_mat2Quat(home, self.home_r.ravel())
        end = self.finished if self.finished is not None else float(self.data.time)
        fingers = self.data.qpos[self.env.robots[0]._ref_gripper_joint_pos_indexes['right']]
        return dict(epoch=self.epoch, model_id=self.model_id, task=self.task, goal=self.spec['goal'],
                    scored=self.scored, controller=self.controller, instant=bool(self.instant and isinstance(self.ours, OurController)), demos=self.demos,
                    demo=self.demo and {key: self.demo[key] for key in ('dataset', 'index', 'seconds')},
                    run=dict(steps=len(self.run['actions']), saved=self.saved, count=self.saved_count),
                    elapsed=0. if self.started is None else end - self.started,
                    success=self.finished is not None, table_z=self.table_z, limits=self.limits(),
                    reach=dict(center=self.shoulder.tolist(),
                               # The page limits the fingertips: wrist limit plus the gripper in line with the arm.
                               radius=self.reach_radius + .9 * float(np.linalg.norm(self.wrist_local)),
                               # Furthest forward a straight-down gripper gets at the start height.
                               forward_x=self.forward_reach(),
                               # Grip-to-wrist offset for a vertical gripper; the page's clamp assumes it.
                               wrist=(PALM_DOWN @ self.hand_to_grip @ self.wrist_local).tolist()),
                    home=dict(p=self.home_p.tolist(), q=home.tolist()),
                    time=float(self.data.time), poses=np.round(poses, 5).ravel().tolist(),
                    eef=dict(p=position.tolist(), q=quat.tolist()),
                    target=dict(p=self.target_p.tolist(), q=target.tolist()),
                    following=self.following, closed=self.closed, recentering=self.recentering,
                    opening=float(np.abs(fingers).sum()))
