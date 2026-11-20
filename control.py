"""Calibrated workspace mapping and MuJoCo/Mink simulation controller."""
from pathlib import Path
import time
import numpy as np
import mujoco
import mink
from scipy.spatial.transform import Rotation
from workspace import FrontWorkspace, ReachEnvelope
from filtering import PoseFilter,GripperFilter,synchronize_jaws
from ik import RobustIK,TwistTask,WristReach
from calibration import BoxCalibration, CalibrationError

class Calibration:
    def __init__(self,envelope=None):
        self.envelope=envelope
        self.input_fraction=0.;self.last_limit=envelope.radius([1,0,0]) if envelope else .28/.95
        self.center=None; self.radius=0.; self.active=False; self.ready=False
        self.recent_reach = []
        self.confirmed_reach = 0.
        self.output_center=envelope.center.copy() if envelope else np.array([0.45,0.,0.55]); self.output_radius=.28
    def begin(self,p):
        self.center=np.array(p,dtype=float); self.radius=0.; self.active=True; self.ready=False
        self.recent_reach.clear()
        self.confirmed_reach = 0.
    def sample(self,p):
        if not self.active:
            return
        distance = float(np.linalg.norm(np.asarray(p) - self.center))
        self.recent_reach = [*self.recent_reach[-2:], distance]
        if len(self.recent_reach) == 3:
            # Measure peak sustained reach, so a single bad depth frame cannot
            # shrink the response for the remainder of a session.
            self.confirmed_reach = max(self.confirmed_reach, float(np.median(self.recent_reach)))
            self.radius = self.confirmed_reach
        else:
            self.radius = max(self.recent_reach)
    def finish(self):
        self.active=False; self.ready=self.radius>=.04
    def map(self,p):
        v=np.array(p)-self.center; d=np.linalg.norm(v); s=d/self.radius
        direction=v/d if d>1e-9 else v
        self.last_limit=self.envelope.radius(direction) if self.envelope else self.output_radius/.95
        self.input_fraction=float(s)
        # 95% of solved reach at the calibrated edge. The exponential tail
        # approaches the true boundary without ever exceeding it (C1 at s=1).
        fraction=.95*s if s<=1 else .95+.05*(1-np.exp(-19*(s-1)))
        return self.output_center+direction*self.last_limit*fraction


class ManualGain:
    """Relative hand movement, anchored when control is enabled."""
    def __init__(self, position, rotation, output, output_rotation, workspace, gain):
        self.center = np.asarray(position, dtype=float).copy()
        self.output_center = np.asarray(output, dtype=float).copy()
        self.correction = rotation.T @ output_rotation
        self.workspace = workspace
        self.gain = gain
        self.active = False
        self.ready = True
        self.radius = 0.
        self.input_fraction = 0.
        self.last_limit = workspace.radius([1, 0, 0])

    def map(self, position):
        candidate = self.output_center + self.gain * (np.asarray(position) - self.center)
        vector = candidate - self.workspace.center
        distance = np.linalg.norm(vector)
        if distance > 1e-9:
            self.last_limit = self.workspace.radius(vector / distance)
            self.input_fraction = float(distance / self.last_limit)
            if distance > self.last_limit * .95:
                candidate = self.workspace.center + vector / distance * self.last_limit * .95
        return candidate

    def map_rotation(self, rotation):
        return rotation @ self.correction

    def description(self):
        return {'mode': 'manual', 'gain': self.gain}


class Controller:
    dt=.005
    tracking_timeout = .12
    position_gain = 130.
    position_damping = .75
    position_feedforward = .9
    rotation_gain = 58.

    def __init__(self):
        self.model=mujoco.MjModel.from_xml_path(str(Path(__file__).parent/'models/scene.xml'))
        self.data=mujoco.MjData(self.model)
        self.data.qpos[:7]=[0,.6,0,-1.4,0,1.1,0]
        self.data.ctrl[:]=0.
        mujoco.mj_forward(self.model,self.data)
        self.config=mink.Configuration(self.model)
        self.task=TwistTask(self.model,self.data.qpos[:7])
        self.ik=RobustIK(self.model)
        self.wrist_reach = WristReach(self.model, self.data)
        self.envelope=ReachEnvelope.load(self.model,Path(__file__).parent/'models/workspace.json')
        self.front_workspace = FrontWorkspace(self.envelope)
        self.cal=Calibration(self.envelope); self.target=self.data.site('tcp').xpos.copy()
        self.guided_calibrating = False
        self.calibration_hand = None
        self.calibration_attempt = 0
        self.calibration_error = None
        self.rotation=self.data.site('tcp').xmat.reshape(3,3).copy()
        self.goal = self.target.copy()
        self.goal_rotation = self.rotation.copy()
        self.wrist_correction = 0.
        self.reference_posture = None
        self.posture_time = -1.
        self.reroute = None
        self.stall_time = 0.
        self.integral=np.zeros(3)
        self.tcp_velocity=np.zeros(3)
        self.measured_twist = np.zeros(6)
        self.joint_velocity_command=np.zeros(7);self.angular_command=np.zeros(3)
        self.pose_filter=PoseFilter();self.gripper_filter=GripperFilter()
        self.target_velocity=np.zeros(3);self.angular_feedforward=np.zeros(3)
        self.raw_target=self.target.copy();self.raw_rotation=self.rotation.copy();self.input_frame_ms=0.
        self.pid={name:np.zeros(3) for name in ('p','i','d','f','command')}
        self.control_active=False;self.physics_hz=0.
        self.last_input_position=None; self.last_input_rotation=None; self.last_input_hand=None
        self.sent=0.; self.last_seen=0.; self.enabled=False; self.grip=0.; self.ms=0.; self.error=None

    @property
    def calibrating(self):
        return self.guided_calibrating or self.cal.active

    def reset_calibration(self):
        self.cancel_guided_calibration()
        self.cal = Calibration(self.envelope)
        self.calibration_hand = None

    def start_guided_calibration(self):
        self.enabled = False
        self.last_seen = 0.
        self.cal.active = False
        self.guided_calibrating = True
        self.calibration_error = None

    def cancel_guided_calibration(self):
        self.enabled = False
        self.last_seen = 0.
        self.guided_calibrating = False
        self.calibration_error = None
        self.pose_filter.reset()

    def fit_guided_calibration(self, anchors, hand=None):
        if not self.guided_calibrating:
            return False
        self.calibration_attempt += 1
        try:
            fitted = BoxCalibration.fit(anchors, self.front_workspace)
        except CalibrationError as exc:
            self.calibration_error = {'step': exc.step, 'message': str(exc)}
            return False
        self.cal = fitted
        self.calibration_hand = hand if hand in ('Left', 'Right') else None
        self.cancel_guided_calibration()
        return True

    def calibration_description(self):
        if isinstance(self.cal, ManualGain):
            return self.cal.description()
        if isinstance(self.cal, BoxCalibration):
            return {**self.cal.description(), 'hand': self.calibration_hand}
        return {
            'mode': 'radial',
            'center': self.cal.center.tolist() if self.cal.center is not None else None,
            'radius': self.cal.radius,
            'ready': self.cal.ready,
            'active': self.cal.active,
        }

    def update_posture(self, position_error, angle_error):
        if self.reroute is not None:
            posture, goal, rotation = self.reroute
            changed = (np.linalg.norm(self.goal - goal) > .018 or
                       Rotation.from_matrix(self.goal_rotation @ rotation.T).magnitude() > .14)
            arrived = ((position_error < .006 and angle_error < .05) or
                       np.max(np.abs(self.data.qpos[:7] - posture)) < .025)
            if changed or arrived:
                self.reroute = None
                self.stall_time = 0.
            else:
                return posture

        if self.data.time - self.posture_time >= .035:
            self.posture_time = self.data.time
            self.reference_posture = self.wrist_reach.posture(self.goal, self.goal_rotation, self.data)
        pose_error = position_error + .20 * angle_error
        stalled = (pose_error > .055 and np.max(np.abs(self.joint_velocity_command)) < .26 and
                   np.linalg.norm(self.target_velocity) < .045 and np.linalg.norm(self.angular_feedforward) < .35)
        self.stall_time = self.stall_time + self.dt if stalled else 0.
        if self.stall_time >= .22:
            self.stall_time = 0.
            reference = self.reference_posture
            if reference is not None and self.wrist_reach.path_clear(self.data, reference):
                self.reroute = (reference, self.goal.copy(), self.goal_rotation.copy())
        return self.reference_posture

    def pose(self,p,r,grip,clutch,sample_time=None,hand=None):
        if self.guided_calibrating:
            return False
        if hand and self.calibration_hand and hand != self.calibration_hand:
            self.last_seen = 0.
            return False
        if clutch:
            if isinstance(self.cal, BoxCalibration):
                self.reset_calibration()
            if not self.cal.active:
                self.cal.begin(p)
                self.pose_filter.reset()
            self.cal.sample(p)
        elif self.cal.active:
            self.cal.finish()
        self.last_input_position = np.asarray(p).copy()
        self.last_input_rotation = Rotation.from_quat(r).as_matrix()
        self.last_input_hand = hand
        if self.cal.ready:
            target=self.cal.map(p);rotation=self.last_input_rotation
            if isinstance(self.cal, (BoxCalibration, ManualGain)):
                rotation = self.cal.map_rotation(rotation)
            self.raw_target=target.copy();self.raw_rotation=rotation.copy()
            self.input_frame_ms=sample_time*1000 if sample_time is not None else 0.
            self.target,self.rotation=self.pose_filter.update(target,rotation,sample_time if sample_time is not None else time.monotonic())
            self.target_velocity = self.pose_filter.velocity.copy()
            self.angular_feedforward = self.pose_filter.angular_velocity.copy()
            self.grip=float(np.clip(grip,0,1))
        self.last_seen=time.monotonic()
        return True
    def step(self):
        start=time.perf_counter()
        age = time.monotonic() - self.last_seen
        live = self.enabled and self.cal.ready and not self.calibrating and age < self.tracking_timeout
        self.control_active=bool(live)
        if live:
            self.config.update(self.data.qpos)
            actual = self.data.site('tcp').xpos
            actual_rotation = self.data.site('tcp').xmat.reshape(3,3)
            self.goal, self.goal_rotation, self.wrist_correction = self.wrist_reach.project(
                self.target, self.rotation, actual, actual_rotation)
            if isinstance(self.cal, (BoxCalibration, ManualGain)):
                self.goal = self.front_workspace.limit(self.goal)
            e = self.goal - actual
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE,
                                     self.task.site, self.measured_twist, 0)
            self.tcp_velocity += .4 * (self.measured_twist[3:] - self.tcp_velocity)
            self.pid['p'] = self.position_gain * e
            self.pid['i'] = .25 * self.integral
            self.pid['d'] = -self.position_damping * self.tcp_velocity
            freshness = np.clip((.090 - age) / .050, 0., 1.)
            feedforward = self.position_feedforward * freshness * self.target_velocity
            speed=np.linalg.norm(feedforward)
            if speed>.8:feedforward*=.8/speed
            self.pid['f']=feedforward.copy()
            requested = self.pid['p'] + self.pid['i'] + self.pid['d'] + feedforward
            velocity = np.clip(requested, -.9, .9)
            self.pid['command']=velocity.copy()
            rotation_error = Rotation.from_matrix(self.goal_rotation @ actual_rotation.T).as_rotvec()
            angular_feedforward = .9 * freshness * np.exp(-self.wrist_correction / .15)
            self.angular_command = (self.rotation_gain * rotation_error
                                    + angular_feedforward * self.angular_feedforward
                                    - .20 * self.measured_twist[:3])
            angular_speed=np.linalg.norm(self.angular_command)
            if angular_speed>2.5:self.angular_command*=2.5/angular_speed
            position_error = np.linalg.norm(e)
            posture = self.update_posture(position_error, np.linalg.norm(rotation_error))
            self.task.set_twist(self.data, velocity, self.angular_command, position_error, self.dt,
                                posture, reroute=self.reroute is not None,
                                wrist_correction=self.wrist_correction)
            dq = self.ik.solve(self.config, self.task, self.dt, self.joint_velocity_command)
            self.joint_velocity_command[:] = dq
            self.data.ctrl[:7] = dq
            # Integrate only where the commanded task-space velocity is
            # attainable. Drain stored error while speed/pose is constrained.
            residual = requested - self.task.jacobian[:3, :7] @ dq
            limited = ((np.abs(residual) > .035) & (residual * e > 0.)) | (self.reroute is not None)
            self.integral += self.dt * np.where(limited, -12. * self.integral, e - 2. * self.integral)
            if self.ik.status == 'bounded hold / retry':
                self.integral[:] = 0.
            self.data.ctrl[7:]=self.gripper_filter.update(self.grip,self.dt)
        else:
            self.integral[:]=0; self.tcp_velocity[:]=0
            self.angular_command[:]=0;self.joint_velocity_command[:]=0;self.data.ctrl[:7]=0
            self.goal = self.target
            self.goal_rotation = self.rotation
            self.wrist_correction = 0.
            self.reference_posture = None
            self.posture_time = -1.
            self.reroute = None
            self.stall_time = 0.
            for vector in self.pid.values():vector[:]=0
        self.data.qfrc_applied[:]=self.data.qfrc_bias
        previous_jaw = .5 * (self.data.qpos[7] + self.data.qpos[8])
        mujoco.mj_step(self.model,self.data)
        # Retain the common motion of the two simulated slides, including
        # contact response. Project out their differential motion without
        # injecting a soft equality force into the arm's velocity servo.
        synchronize_jaws(self.data.qpos[7:], self.data.qvel[7:], previous_jaw, self.dt)
        # mj_step leaves derived Cartesian geometry at the pre-integration pose.
        # Refresh before the next feedback/IK solve and before publishing state.
        mujoco.mj_forward(self.model,self.data)
        self.ms=(time.perf_counter()-start)*1000
    def scene(self):
        geoms=[]
        for i in range(self.model.ngeom):
            if self.model.geom_group[i]==3:continue
            geoms.append(dict(id=i,type=int(self.model.geom_type[i]),mesh=int(self.model.geom_dataid[i]),size=self.model.geom_size[i].tolist(),rgba=(self.model.mat_rgba[self.model.geom_matid[i]] if self.model.geom_matid[i]>=0 else self.model.geom_rgba[i]).tolist(),p=self.data.geom_xpos[i].tolist(),r=self.data.geom_xmat[i].tolist()))
        return geoms
    def motion_status(self):
        if self.error:return 'HOLD: controller error'
        if self.calibrating:return 'HOLD: calibrating'
        if not self.cal.ready:return 'HOLD: calibrate first'
        if not self.enabled:return 'HOLD: click Enable control'
        if time.monotonic()-self.last_seen>=self.tracking_timeout:return 'HOLD: hand tracking lost'
        if self.ik.status!='QP':return 'RUNNING: IK '+self.ik.status
        if self.reroute is not None:return 'RUNNING: changing arm posture'
        near=np.where((self.data.qpos[:7]-self.ik.bounds.lower<.06)|(self.ik.bounds.upper-self.data.qpos[:7]<.06))[0]
        if len(near):return 'RUNNING: joint '+','.join(str(i+1) for i in near)+' limit braking'
        if self.task.sigma_min is not None and self.task.sigma_min < self.task.singular_threshold:
            return 'RUNNING: singularity damping'
        if self.wrist_correction > .05:
            return 'RUNNING: wrist reach limited'
        return 'RUNNING: following hand'
    def state(self, *, include_geoms=True):
        tcp = self.data.site('tcp')
        return {
            'sim_time': float(self.data.time),
            **({'geoms': self.scene()} if include_geoms else {}),
            'tcp': tcp.xpos.tolist(),
            'tcp_rotation': tcp.xmat.tolist(),
            'qpos': self.data.qpos.tolist(),
            'qvel': self.data.qvel.tolist(),
            'ctrl': self.data.ctrl.tolist(),
            'target': self.goal.tolist(),
            'rotation': self.goal_rotation.ravel().tolist(),
            'raw_target': self.raw_target.tolist(),
            'raw_rotation': self.raw_rotation.ravel().tolist(),
            'input_frame_ms': self.input_frame_ms,
            'target_velocity': self.target_velocity.tolist(),
            'motion_confidence': self.pose_filter.motion_confidence,
            'angular_command': self.angular_command.tolist(),
            'grip_raw': self.grip,
            'grip_filtered': self.gripper_filter.smoothed,
            'pid': {name: vector.tolist() for name, vector in self.pid.items()},
            'solver_status': self.ik.status,
            'solver_recoveries': self.ik.failures,
            'solver_last_error': self.ik.last_error,
            'jacobian_sigma_min': self.task.sigma_min,
            'rotation_weight': self.task.rotation_weight,
            'wrist_correction_rad': self.wrist_correction,
            'physics_hz': self.physics_hz,
            'ms': self.ms,
            'sent': self.sent,
            'input_fraction': self.cal.input_fraction,
            'output_radius': .95 * self.cal.last_limit,
            'reach_limit': self.cal.last_limit,
            'calibration_center': self.cal.center.tolist() if self.cal.center is not None else None,
            'calibrating': self.calibrating,
            'calibrated': self.cal.ready,
            'calibration': {
                'mode': 'manual' if isinstance(self.cal, ManualGain) else 'box' if isinstance(self.cal, BoxCalibration) else 'radial',
                'hand': self.calibration_hand,
            },
            'calibration_attempt': self.calibration_attempt,
            'calibration_error': self.calibration_error,
            'radius': self.cal.radius,
            'enabled': self.enabled,
            'control_active': self.control_active,
            'motion_status': self.motion_status(),
            'tracking': time.monotonic() - self.last_seen < self.tracking_timeout,
            'error': self.error,
        }
