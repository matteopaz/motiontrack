"""cam-teleop's arm controller on the harness's Panda: a port of `ArmIK` in its playground/diff-ik.js
(github.com/matteopaz/cam-teleop, commit 60a90c4).

Every control tick (100 Hz) a box-constrained least-squares problem turns the gripper's pose error into joint
velocities: minimise |J dq - twist|^2 (the turn part weighted by `rotation_scale`) + damping^2 |dq|^2, subject
to each joint's speed limit, its acceleration limit from the last commanded speed, and the speed from which it
can still stop before its end stop. With `strict` the spare degree of freedom is then moved along the Jacobian's
null direction toward higher manipulability sqrt(det(J J^T)), without changing the gripper motion just solved for.
Every physics step the commanded speed is ramped at the acceleration limit, integrated into a joint reference,
and followed by a joint servo: Kp (reference - q) + Kd (speed - dq) + gravity and Coriolis.

What differs from the playground, because the arm model does: there the servo is the Menagerie Panda's position
actuators; robosuite's Panda has torque motors, so the same law is written out as a torque with the same Kp and
Kd and clipped to robosuite's torque limits (80 N m on the first five joints, 12 on the last two; Menagerie has
87 on the first four and 12 on the last three). The gripper frame is robosuite's grip site instead of the
playground's `tcp` site.
"""
import numpy as np
import mujoco
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation

# Nominal Panda limits in rad/s and rad/s^2 (libfranka 0.9.2 rate_limiting.h), as in diff-ik.js.
MAX_SPEED = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])
MAX_ACCEL = np.array([15., 7.5, 10, 12.5, 15, 20, 20])
# The Menagerie Panda's position actuators (playground/panda/panda.xml): gainprm and -biasprm[2].
KP = np.array([4500., 4500, 3500, 3500, 2000, 2000, 2000])
KD = np.array([450., 450, 350, 350, 200, 200, 200])


class CamTeleopController:
    # The playground's defaults (`parameters` in diff-ik.js).
    position_gain = 16.      # 1/s
    rotation_gain = 15.      # 1/s
    rotation_scale = .25     # m/rad: how much a radian of turn error counts against a metre
    damping = .035
    posture = .015           # manipulability weight C
    speed = 1.9              # rad/s ceiling on every joint
    acceleration = 1.        # times the Panda's nominal joint acceleration limits
    feedforward_gain = .6    # share of the hand's own velocity added to the requested gripper velocity
    rate = 100               # control ticks per second
    strict = True            # "Prioritize tracking": manipulability only in the freedom tracking leaves

    def __init__(self, model, data, site, dofs, qpos, actuators, torque_limits):
        self.model, self.data, self.site = model, data, site
        self.dofs, self.qpos, self.actuators = np.asarray(dofs), np.asarray(qpos), np.asarray(actuators)
        self.torque_low, self.torque_high = torque_limits
        self.posture_joints = data.qpos[self.qpos].copy()  # the start joints: where Recenter returns to
        self.lower, self.upper = model.jnt_range[model.dof_jntid[self.dofs]].T
        self.probe = mujoco.MjData(model)
        self.jacobian = np.zeros((6, model.nv))
        self.every = max(1, round(1 / (self.rate * model.opt.timestep)))  # physics steps per control tick
        self.feedforward = None   # (linear m/s, angular rad/s) of the target, or None
        self.joint_goal = None    # joint angles to drive to instead of a pose (Recenter)
        self.reset()

    def reset(self):
        self.reference = self.data.qpos[self.qpos].copy()
        self.servo_velocity = np.zeros(7)
        self.velocity = np.zeros(7)
        self.holding = True
        self.count = 0
        self.volume = 0.

    def recenter(self):
        """Drive the joints back to the start posture; `joint_goal` is cleared on arrival."""
        self.joint_goal = self.posture_joints.copy()

    def measure(self, data):
        """The gripper's 6x7 Jacobian for `data`'s joint angles."""
        mujoco.mj_kinematics(self.model, data)
        mujoco.mj_comPos(self.model, data)
        mujoco.mj_jacSite(self.model, data, self.jacobian[:3], self.jacobian[3:], self.site)
        return self.jacobian[:, self.dofs].copy()

    def manipulability(self, J):
        return float(np.sqrt(max(np.linalg.det(J @ J.T), 0.)))

    def manipulability_slope(self, direction):
        """Rate of change of the manipulability as the joints move along `direction` (central difference)."""
        h = np.cbrt(np.finfo(float).eps)
        q = self.data.qpos
        values = []
        for sign in (1, -1):
            self.probe.qpos[:] = q
            self.probe.qpos[self.qpos] += sign * h * direction
            values.append(self.manipulability(self.measure(self.probe)))
        return (values[0] - values[1]) / (2 * h)

    def solve(self, target_p, target_r, dt):
        d = self.data
        J = self.measure_current()
        rotation = d.site_xmat[self.site].reshape(3, 3)
        linear = self.position_gain * (target_p - d.site_xpos[self.site])
        angular = self.rotation_gain * Rotation.from_matrix(target_r @ rotation.T).as_rotvec()
        if self.feedforward is not None:
            linear = linear + self.feedforward_gain * self.feedforward[0]
            angular = angular + self.feedforward_gain * self.feedforward[1]
        twist = np.r_[linear, angular]
        weight = np.r_[np.ones(3), np.full(3, self.rotation_scale ** 2)]
        hessian = J.T @ (weight[:, None] * J) + self.damping ** 2 * np.eye(7)
        cost = -J.T @ (weight * twist)
        if not self.strict and self.posture > 0:
            cost -= .5 * self.posture * np.array([self.manipulability_slope(axis) for axis in np.eye(7)])
        q = d.qpos[self.qpos]
        cap = np.minimum(self.speed, MAX_SPEED)
        accel = MAX_ACCEL * self.acceleration
        lower_room, upper_room = np.maximum(0, q - self.lower), np.maximum(0, self.upper - q)
        slowest = -np.minimum(np.minimum(cap, lower_room / dt), np.sqrt(2 * accel * lower_room))
        fastest = np.minimum(np.minimum(cap, upper_room / dt), np.sqrt(2 * accel * upper_room))
        # Only speeds the servo can reach this tick, from the speed it was last asked for.
        previous = np.clip(self.servo_velocity, slowest, fastest)
        low, high = np.maximum(slowest, previous - accel * dt), np.minimum(fastest, previous + accel * dt)
        dq = np.clip(self.velocity, low, high).reshape(7, 1)
        if mujoco.mju_boxQP(dq, np.zeros((7, 14)), None, np.ascontiguousarray(hessian), cost, low, high) < 0:
            # The same problem as bounded least squares, for the rare case the QP reports failure.
            root = np.sqrt(weight)
            dq = lsq_linear(np.vstack((root[:, None] * J, self.damping * np.eye(7))), np.r_[root * twist, np.zeros(7)],
                            bounds=(low, np.maximum(high, low + 1e-12))).x
        dq = np.asarray(dq, float).ravel()
        if self.strict and self.posture > 0 and self.volume > 1e-12:
            # With the gripper motion fixed, what is left is a line: the Jacobian's null direction.
            n = np.linalg.svd(J)[2][-1]
            preferred = .5 * self.posture * self.manipulability_slope(n) / self.damping ** 2 - n @ dq
            moving = np.abs(n) >= 1e-14
            a, b = (low[moving] - dq[moving]) / n[moving], (high[moving] - dq[moving]) / n[moving]
            lo, hi = np.minimum(a, b).max(initial=-np.inf), np.maximum(a, b).min(initial=np.inf)
            dq = dq + n * min(hi, max(lo, preferred))
        return dq

    def measure_current(self):
        J = self.measure(self.data)
        self.volume = self.manipulability(J)
        return J

    def apply(self, target_p, target_r, target_velocity, following):
        """Set the arm torques for the next physics step. Call between mj_step1 and mj_step2.

        `target_velocity` (the harness's own estimate) is not used: the hand's velocity comes in `feedforward`.
        """
        m, d = self.model, self.data
        h = m.opt.timestep
        q, dq_now = d.qpos[self.qpos], d.qvel[self.dofs]
        if self.count % self.every == 0:
            dt = self.every * h
            active = True
            if self.joint_goal is not None:
                error = self.joint_goal - q
                if np.all(np.abs(error) < .005) and np.all(np.abs(dq_now) < .02):
                    self.joint_goal, active = None, False
                else:
                    cap = np.minimum(self.speed, MAX_SPEED)
                    self.velocity = np.clip(4 * error, -cap, cap)
            if self.joint_goal is None:
                active = active and following
                self.velocity = self.solve(target_p, target_r, dt) if active else np.zeros(7)
            # Re-anchor to the measured joints every tick. When there is nothing to follow, latch the measured
            # pose once and let the servo brake onto it.
            if active or not self.holding:
                self.reference = q.copy()
            self.holding = not active
            if self.holding:
                self.servo_velocity[:] = 0
        self.count += 1
        limit = MAX_ACCEL * self.acceleration * h
        self.servo_velocity += np.clip(self.velocity - self.servo_velocity, -limit, limit)
        self.reference = np.clip(self.reference + h * self.servo_velocity, self.lower, self.upper)
        torque = KP * (self.reference - q) + KD * (self.servo_velocity - dq_now) + d.qfrc_bias[self.dofs]
        d.ctrl[self.actuators] = np.clip(torque, self.torque_low, self.torque_high)
