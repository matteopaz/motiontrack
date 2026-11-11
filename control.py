"""Calibrated workspace mapping and MuJoCo/Mink simulation controller.

Data flow per camera sample (Controller.pose):
    hand position --Calibration.map--> TCP target --PoseFilter--> filtered target
    finger extension --GripperFilter.classify--> open / closed

Per 5 ms physics tick (Controller.step):
    Cartesian PID + feedforward on (target - FK)  ->  desired TCP twist
    -> one differential-IK QP (Mink/DAQP, joint-velocity bounds)
    -> joint velocities to the arm's velocity actuators
    -> rate-limited jaw setpoint to the gripper's position actuators
    -> mj_step
"""
from pathlib import Path
import time
import numpy as np
import mujoco
import mink
from scipy.spatial.transform import Rotation
from workspace import ReachEnvelope
from filtering import PoseFilter,GripperFilter
from ik import RobustIK

# Arm home pose (rad): elbow-up, tool pointing down over the table.
HOME=[0,.6,0,-1.4,0,1.1,0]
# A pose sample older than this means tracking is lost: arm velocity -> 0.
TRACKING_TIMEOUT=.2

class Calibration:
    """Clutch calibration: maps the operator's hand sweep onto the robot's reach.

    While Space is held, the keydown hand position becomes the center and the
    largest distance reached becomes the input radius. Afterwards, a hand at
    fraction s of that radius along some direction maps to 0.95*s of the
    robot's solved reach along the same direction. Beyond the calibrated
    edge the gain decays exponentially, so the target approaches, but never
    crosses, the true reach boundary (and the table, which is its floor).
    """
    def __init__(self,envelope=None):
        self.envelope=envelope
        self.input_fraction=0.;self.last_limit=envelope.radius([1,0,0]) if envelope else .28/.95
        self.center=None; self.radius=0.; self.active=False; self.ready=False
        # Fallback sphere (no envelope) is only used by unit tests/benchmarks.
        self.output_center=envelope.center.copy() if envelope else np.array([0.45,0.,0.55]); self.output_radius=.28
    def begin(self,p):
        """Clutch pressed: this hand position is the new workspace center."""
        self.center=np.array(p,dtype=float); self.radius=0.; self.active=True; self.ready=False
    def sample(self,p):
        """While the clutch is held, grow the input radius to the farthest reach."""
        if self.active: self.radius=max(self.radius,float(np.linalg.norm(np.array(p)-self.center)))
    def finish(self):
        """Clutch released. Reject sweeps under 4 cm: too small to define a scale."""
        self.active=False; self.ready=self.radius>=.04
    def map(self,p):
        """Hand position (camera-derived, robot axes, m) -> TCP target (robot base frame, m)."""
        v=np.array(p)-self.center; d=np.linalg.norm(v); s=d/self.radius
        direction=v/d if d>1e-9 else v
        self.last_limit=self.envelope.radius(direction) if self.envelope else self.output_radius/.95
        self.input_fraction=float(s)
        # 95% of solved reach at the calibrated edge. The exponential tail
        # approaches the true boundary without ever exceeding it (C1 at s=1:
        # slope 0.05*19 = 0.95 matches the linear part).
        fraction=.95*s if s<=1 else .95+.05*(1-np.exp(-19*(s-1)))
        return self.output_center+direction*self.last_limit*fraction


class Controller:
    """Owns the MuJoCo model and runs one control+physics tick per step()."""
    dt=.005
    def __init__(self):
        self.model=mujoco.MjModel.from_xml_path(str(Path(__file__).parent/'models/scene.xml'))
        self.data=mujoco.MjData(self.model)
        self.data.qpos[:7]=HOME
        self.data.ctrl[:]=0.
        # Robot DOFs (7 arm + 2 jaws) get gravity compensation; the block's
        # free joint must not, or it would float.
        self.robot_dofs=np.array([self.model.jnt_dofadr[j] for j in range(self.model.njnt)
                                  if self.model.jnt_type[j]!=mujoco.mjtJoint.mjJNT_FREE])
        self.block_joint=self.model.joint('block') if 'block' in [self.model.joint(j).name for j in range(self.model.njnt)] else None
        self.block_home=self.data.qpos[self.block_joint.qposadr[0]:self.block_joint.qposadr[0]+7].copy() if self.block_joint else None
        mujoco.mj_forward(self.model,self.data)
        self.config=mink.Configuration(self.model)
        # Position is weighted above orientation: if both cannot be met (near
        # joint limits), the TCP stays where the hand points.
        self.task=mink.FrameTask('tcp','site',position_cost=1.,orientation_cost=.5,lm_damping=.05)
        self.ik=RobustIK(self.model)
        self.envelope=ReachEnvelope.load(self.model,Path(__file__).parent/'models/workspace.json')
        self.cal=Calibration(self.envelope); self.target=self.data.site('tcp').xpos.copy()
        self.rotation=self.data.site('tcp').xmat.reshape(3,3).copy()
        self.integral=np.zeros(3); self.previous=np.zeros(3)
        self.previous_tcp=self.data.site('tcp').xpos.copy();self.tcp_velocity=np.zeros(3)
        self.joint_velocity_command=np.zeros(7);self.angular_command=np.zeros(3)
        self.pose_filter=PoseFilter();self.gripper_filter=GripperFilter()
        self.target_velocity=np.zeros(3);self.angular_feedforward=np.zeros(3)
        # Unfiltered target, kept for latency telemetry.
        self.raw_target=self.target.copy();self.raw_rotation=self.rotation.copy();self.input_frame_ms=0.
        # Latest PID terms (m/s), published for the in-scene vector overlay.
        self.pid={name:np.zeros(3) for name in ('p','i','d','f','command')}
        self.control_active=False;self.physics_hz=0.
        # grip = last raw finger-extension score (0 fist .. 1 flat), telemetry only;
        # the jaw command comes from gripper_filter's binary state.
        self.sent=0.; self.last_seen=0.; self.enabled=False; self.grip=0.; self.ms=0.; self.error=None
    def pose(self,p,r,grip,clutch,sample_time=None):
        """Ingest one tracked hand sample from the browser.

        p: hand position (m, robot axes), r: palm orientation quaternion (x,y,z,w),
        grip: finger-extension score, clutch: Space held, sample_time: camera
        frame time in s (browser clock) used for filter timing and lag metrics.
        """
        # Clutch edges drive calibration: press = begin, hold = sample, release = finish.
        if clutch and not self.cal.active:self.cal.begin(p)
        self.cal.sample(p)
        if not clutch and self.cal.active:self.cal.finish()
        if self.cal.ready:
            target=self.cal.map(p);rotation=Rotation.from_quat(r).as_matrix()
            self.raw_target=target.copy();self.raw_rotation=rotation.copy()
            self.input_frame_ms=sample_time*1000 if sample_time is not None else 0.
            self.target,self.rotation=self.pose_filter.update(target,rotation,sample_time if sample_time is not None else time.monotonic())
            # Feed forward only the part of the hand's velocity that looks deliberate.
            self.target_velocity=self.pose_filter.velocity.copy()*self.pose_filter.axis_confidence;self.angular_feedforward=self.pose_filter.angular_velocity.copy()*self.pose_filter.angular_axis_confidence
            self.grip=float(np.clip(grip,0,1))
            # Once per camera sample, so frame confirmation counts frames, not ticks.
            self.gripper_filter.classify(self.grip)
        self.last_seen=time.monotonic()
    def reset_block(self):
        """Put the block back at its starting spot on the table, at rest."""
        if self.block_joint is None:return
        a=self.block_joint.qposadr[0];v=self.block_joint.dofadr[0]
        self.data.qpos[a:a+7]=self.block_home;self.data.qvel[v:v+6]=0
        mujoco.mj_forward(self.model,self.data)
    def step(self):
        """One 5 ms tick: control law (if live), then one physics step."""
        start=time.perf_counter()
        # Motion requires: user enabled, a valid calibration that is not in
        # progress, and a fresh hand sample. Anything else holds the arm.
        live=self.enabled and self.cal.ready and not self.cal.active and time.monotonic()-self.last_seen<TRACKING_TIMEOUT
        self.control_active=bool(live)
        if live:
            self.config.update(self.data.qpos)
            actual=self.data.site('tcp').xpos.copy(); e=self.target-actual
            # Translation: Cartesian PID on FK error -> TCP linear velocity (m/s).
            self.integral=np.clip(self.integral+e*self.dt,-.04,.04)
            measured_velocity=(actual-self.previous_tcp)/self.dt
            # D acts on measured TCP velocity (20 ms low-pass), not on the error,
            # so a target step causes no derivative kick.
            self.tcp_velocity+=(1-np.exp(-self.dt/.02))*(measured_velocity-self.tcp_velocity)
            self.pid['p']=60*e
            self.pid['i']=.25*self.integral
            self.pid['d']=-.8*self.tcp_velocity
            # Feedforward the filtered hand velocity so the arm leads instead of
            # waiting for error to build up (this is most of the latency win).
            feedforward=1.05*self.target_velocity.copy()
            speed=np.linalg.norm(feedforward)
            if speed>.8:feedforward*=.8/speed
            self.pid['f']=feedforward.copy()
            velocity=np.clip(self.pid['p']+self.pid['i']+self.pid['d']+feedforward,-.9,.9)
            self.pid['command']=velocity.copy()
            desired=actual+velocity*self.dt
            # Orientation: proportional twist on the SO(3) error plus angular
            # feedforward, capped so a fast wrist turn cannot starve position.
            actual_rotation=self.data.site('tcp').xmat.reshape(3,3)
            rotation_error=Rotation.from_matrix(self.rotation@actual_rotation.T).as_rotvec()
            self.angular_command=25*rotation_error+1.2*self.angular_feedforward
            angular_speed=np.linalg.norm(self.angular_command)
            if angular_speed>2.5:self.angular_command*=2.5/angular_speed
            desired_rotation=Rotation.from_rotvec(self.angular_command*self.dt).as_matrix()@actual_rotation
            # The IK target is one tick ahead of the current pose. DiffIK then
            # solves for the joint velocity producing that twist, subject to
            # joint-limit braking bounds.
            self.task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(desired_rotation),desired))
            dq=self.ik.solve(self.config,self.task,self.dt)
            lower,upper=self.ik.bounds.velocities(self.data.qpos,self.dt)
            # 40 rad/s^2 acceleration ramp for smoothness, skipped when IK falls
            # back to a hold (that must take effect immediately).
            if self.ik.status=='bounded hold / retry':self.joint_velocity_command=dq.copy()
            else:self.joint_velocity_command+=np.clip(dq-self.joint_velocity_command,-40*self.dt,40*self.dt)
            # Limit braking wins over the comfort acceleration ramp. Otherwise
            # a stale outward command can drive past a joint stop after IK brakes.
            self.joint_velocity_command=np.clip(self.joint_velocity_command,lower,upper)
            self.data.ctrl[:7]=self.joint_velocity_command
            if self.ik.status=='bounded hold / retry':self.integral[:]=0
            # Both jaw actuators get the same setpoint (they are also coupled).
            self.data.ctrl[7:9]=self.gripper_filter.update(self.dt)
        else:
            # Hold: zero arm velocity and clear controller memory so resuming
            # does not release a stale integral or derivative. The jaw setpoint
            # is left alone so a held block stays held.
            self.integral[:]=0; self.previous[:]=0;self.tcp_velocity[:]=0
            self.angular_command[:]=0;self.joint_velocity_command[:]=0;self.data.ctrl[:7]=0
            for vector in self.pid.values():vector[:]=0
        self.previous_tcp=self.data.site('tcp').xpos.copy()
        # Ideal gravity/Coriolis compensation on the robot only; the actuators
        # then only have to produce motion.
        self.data.qfrc_applied[:]=0
        self.data.qfrc_applied[self.robot_dofs]=self.data.qfrc_bias[self.robot_dofs]
        mujoco.mj_step(self.model,self.data)
        # mj_step leaves derived Cartesian geometry at the pre-integration pose.
        # Refresh before the next feedback/IK solve and before publishing state.
        mujoco.mj_forward(self.model,self.data)
        self.ms=(time.perf_counter()-start)*1000
    def scene(self):
        """Pose and appearance of every visible geom (collision group 3 skipped), for Three.js."""
        geoms=[]
        for i in range(self.model.ngeom):
            if self.model.geom_group[i]==3:continue
            geoms.append(dict(id=i,type=int(self.model.geom_type[i]),mesh=int(self.model.geom_dataid[i]),size=self.model.geom_size[i].tolist(),rgba=(self.model.mat_rgba[self.model.geom_matid[i]] if self.model.geom_matid[i]>=0 else self.model.geom_rgba[i]).tolist(),p=self.data.geom_xpos[i].tolist(),r=self.data.geom_xmat[i].tolist()))
        return geoms
    def motion_status(self):
        """One human-readable line explaining why the arm is or is not moving."""
        if self.error:return 'HOLD: controller error'
        if self.cal.active:return 'HOLD: calibrating (release Space when done)'
        if not self.cal.ready:return 'HOLD: calibrate with Space first'
        if not self.enabled:return 'HOLD: click Enable control'
        if time.monotonic()-self.last_seen>=TRACKING_TIMEOUT:return 'HOLD: hand tracking lost'
        if self.ik.status!='QP':return 'RUNNING: IK '+self.ik.status
        near=np.where((self.data.qpos[:7]-self.ik.bounds.lower<.06)|(self.ik.bounds.upper-self.data.qpos[:7]<.06))[0]
        if len(near):return 'RUNNING: joint '+','.join(str(i+1) for i in near)+' limit braking'
        return 'RUNNING: following hand'
    def state(self):
        """Everything the browser HUD, overlays, recordings and replay need, as JSON-able values."""
        block=self.data.body('block').xpos.tolist() if self.block_joint is not None else None
        return dict(calibration_center=self.cal.center.tolist() if self.cal.center is not None else None,tcp_rotation=self.data.site('tcp').xmat.tolist(),motion_confidence=self.pose_filter.motion_confidence,raw_target=self.raw_target.tolist(),raw_rotation=self.raw_rotation.ravel().tolist(),input_frame_ms=self.input_frame_ms,target_velocity=self.target_velocity.tolist(),solver_status=self.ik.status,solver_recoveries=self.ik.failures,solver_last_error=self.ik.last_error,physics_hz=self.physics_hz,angular_command=self.angular_command.tolist(),grip_raw=self.grip,grip_filtered=self.gripper_filter.held,grip_closed=self.gripper_filter.closed,block=block,sim_time=float(self.data.time),qpos=self.data.qpos.tolist(),qvel=self.data.qvel.tolist(),ctrl=self.data.ctrl.tolist(),motion_status=self.motion_status(),input_fraction=self.cal.input_fraction,output_radius=.95*self.cal.last_limit,reach_limit=self.cal.last_limit,sent=self.sent,geoms=self.scene(),target=self.target.tolist(),rotation=self.rotation.ravel().tolist(),tcp=self.data.site('tcp').xpos.tolist(),pid={name:vector.tolist() for name,vector in self.pid.items()},control_active=self.control_active,ms=self.ms,calibrating=self.cal.active,calibrated=self.cal.ready,radius=self.cal.radius,enabled=self.enabled,tracking=time.monotonic()-self.last_seen<TRACKING_TIMEOUT,error=self.error)
