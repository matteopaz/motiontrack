"""Panda arm driven by the block-task hand pipeline, using robomimic's controller.

Runs in `.venv-panda` (robosuite), separate from the iiwa pipeline in `.venv`.
The browser sends the same spring-filtered hand pose the block task draws; here
it becomes a robosuite OSC_POSE delta action at the benchmark's 20 Hz.
"""
import numpy as np
import mujoco
import robosuite
from robosuite.controllers import load_composite_controller_config
from robosuite.environments.manipulation.lift import Lift
from robosuite.models.arenas import TableArena
from robosuite.models.objects import BoxObject
from robosuite.models.tasks import ManipulationTask

CONTROL_HZ = 20
# robosuite OSC_POSE delta limits for a full-scale (+-1) action.
MAX_STEP_M = .05
MAX_STEP_RAD = .5
# Hand frame from the block task: +Y along the fingers, +Z out of the palm.
# Palm down with fingers forward is the pose that maps to the gripper at reset.
PALM_DOWN = np.array([[0., 1, 0], [1, 0, 0], [0, 0, -1]])
# Grip-site target limits over the table, relative to the table top.
REACH = dict(x=(-.32, .30), y=(-.40, .40), z=(.015, .50))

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
    'Blocks': dict(env=PandaBlocks, label='Blocks', goal='Free play: move the blocks around.', noise=None),
    'Lift': dict(env='Lift', label='Lift', goal='Lift the cube off the table.'),
    'Can': dict(env='PickPlaceCan', label='Can', goal='Move the can into its compartment of the other bin.',
                reach=dict(y=(-.50, .50))),
    'Square': dict(env='NutAssemblySquare', label='Square', goal='Put the square nut on the square peg.'),
    'ToolHang': dict(env='ToolHang', label='Tool Hang',
                     goal='Insert the hook into the stand, then hang the wrench on it.'),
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


class PandaSim:
    def __init__(self, task='Blocks'):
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
        options = dict(robots='Panda', controller_configs=self.config, has_renderer=False,
                       has_offscreen_renderer=False, use_camera_obs=False, use_object_obs=False,
                       control_freq=CONTROL_HZ, ignore_done=True,
                       initialization_noise=spec.get('noise', 'default'))
        env = spec['env'](**options) if isinstance(spec['env'], type) else robosuite.make(spec['env'], **options)
        if self.env is not None:
            self.env.close()
        self.env, self.task, self.spec = env, task, spec
        self.geom_count = None
        self.reset()

    def reset(self):
        self.env.reset()
        self.model = self.env.sim.model._model
        self.data = self.env.sim.data._data
        self.site = self.env.robots[0].eef_site_id['right']
        self.home_p, self.home_r = self.eef()
        # Hand rotation -> gripper rotation, fixed so palm-down is the reset pose.
        self.hand_to_grip = PALM_DOWN.T @ self.home_r
        table = getattr(self.env, 'table_offset', None)
        if table is None:
            table = self.env.bin1_pos  # PickPlace has two bins instead of one table
        self.table_z = float(table[2])
        self.target_p, self.target_r, self.closed = self.home_p.copy(), self.home_r.copy(), False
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

    def eef(self):
        return self.data.site_xpos[self.site].copy(), self.data.site_xmat[self.site].reshape(3, 3).copy()

    def geom_rgba(self, geom):
        material = self.model.geom_matid[geom]
        return texture_color(self.model, material) if material >= 0 else self.model.geom_rgba[geom]

    def limits(self):
        reach = {**REACH, **self.spec.get('reach', {})}
        return {axis: (low + (self.table_z if axis == 'z' else 0), high + (self.table_z if axis == 'z' else 0))
                for axis, (low, high) in reach.items()}

    def set_target(self, position, hand_quat, grip_open):
        """position: grip-site target in world metres. hand_quat: block-task hand rotation, xyzw."""
        position = np.asarray(position, float)
        x, y, z, w = np.asarray(hand_quat, float)
        if position.shape != (3,) or not np.all(np.isfinite(np.r_[position, x, y, z, w])) or \
                np.linalg.norm([x, y, z, w]) < .1:
            return False
        limits = self.limits()
        self.target_p = np.array([np.clip(position[i], *limits[axis]) for i, axis in enumerate('xyz')])
        self.target_r = quat_matrix([w, x, y, z]) @ self.hand_to_grip
        self.closed = not grip_open
        self.following = True
        if self.started is None:
            self.started = float(self.data.time)
        return True

    def hold(self):
        self.following = False

    def step(self):
        position, rotation = self.eef()
        if self.following:
            action = pose_action(self.target_p, self.target_r, position, rotation, self.closed)
        else:
            action = np.r_[np.zeros(6), 1. if self.closed else -1.]
        self.env.step(action)
        if self.started is not None and self.finished is None and self.env._check_success():
            self.finished = float(self.data.time)
        return action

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
        return dict(type='model', control_hz=CONTROL_HZ, meshes=meshes,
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
                    scored=self.task != 'Blocks', elapsed=0. if self.started is None else end - self.started,
                    success=self.finished is not None, table_z=self.table_z, limits=self.limits(),
                    home=dict(p=self.home_p.tolist(), q=home.tolist()),
                    time=float(self.data.time), poses=np.round(poses, 5).ravel().tolist(),
                    eef=dict(p=position.tolist(), q=quat.tolist()),
                    target=dict(p=self.target_p.tolist(), q=target.tolist()),
                    following=self.following, closed=self.closed,
                    opening=float(np.abs(fingers).sum()))
