"""Our controller, on the Panda: the control law of the iiwa pipeline (control.py).

Every physics step: Cartesian PID on the gripper pose with target-velocity
feedforward -> damped least-squares inverse kinematics -> joint velocity servo
with gravity compensation. robomimic's controller instead takes one clipped
pose step 20 times a second and lets a soft spring pull the arm there.
"""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation


class OurController:
    # Gains and limits carried over from the project's first (iiwa) controller, except position_gain: its 130
    # overshoots step targets by up to 18% on the Panda; 40 keeps it under 5%.
    position_gain = 40.
    position_damping = .75
    position_feedforward = .9
    rotation_gain = 58.
    max_speed = .9  # m/s
    max_turn = 5.  # rad/s; the gripper's orientation has to match the hand quickly
    # Joint velocity servo, as acceleration per unit of velocity error (1/s).
    # The iiwa model has velocity actuators; robosuite's Panda has torque motors.
    servo_gain = 200.
    # rad/s per joint: the real Panda's limits (2.175 on the first four joints, 2.61 on the last three).
    max_joint_speed = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])
    ik_damping = .05
    # Cost of moving each joint in the inverse kinematics. The last joint only spins the gripper, so it is
    # cheap: turning the hand turns that joint instead of swinging the arm.
    joint_cost = np.array([1., 1, 1, 1, 1, 1, .05])
    # Pull of the spare degree of freedom toward the reset posture. The last joint is left out, so it can
    # stay turned; 0 keeps the arm at the joint angles closest to where it is now.
    posture_gain = 2.
    blocked_turn_damping = .3
    limit_margin = .35  # rad; inside this the spare degree of freedom steers away from a joint limit

    def __init__(self, model, data, site, dofs, qpos, actuators, torque_limits):
        self.model, self.data, self.site = model, data, site
        self.dofs, self.qpos, self.actuators = np.asarray(dofs), np.asarray(qpos), np.asarray(actuators)
        self.torque_low, self.torque_high = torque_limits
        self.posture = data.qpos[self.qpos].copy()
        joints = model.dof_jntid[self.dofs]
        self.lower, self.upper = model.jnt_range[joints].T
        self.jacobian = np.zeros((6, model.nv))
        self.mass = np.zeros((model.nv, model.nv))
        self.integral = np.zeros(3)
        self.tcp_velocity = np.zeros(3)

    def reset(self):
        self.integral[:] = 0
        self.tcp_velocity[:] = 0

    def apply(self, target_p, target_r, target_velocity, following):
        """Set the arm torques for the next physics step. Call between mj_step1 and mj_step2."""
        m, d, dt = self.model, self.data, self.model.opt.timestep
        q, dq_now = d.qpos[self.qpos], d.qvel[self.dofs]
        command = np.zeros(len(self.dofs))
        if following:
            # --- 1. Where the gripper is and how it is moving ------------------------------------------------
            #   J(q): 6x7 Jacobian of the grip point,  [v; w] = J q'
            #   v^ <- v^ + 0.4 (J_p q' - v^)           low-passed linear velocity of the gripper
            mujoco.mj_jacSite(m, d, self.jacobian[:3], self.jacobian[3:], self.site)
            J = self.jacobian[:, self.dofs]
            twist_now = J @ dq_now
            self.tcp_velocity += .4 * (twist_now[:3] - self.tcp_velocity)
            # --- 2. Task-space law: the gripper velocity we want ---------------------------------------------
            #   e = p* - p
            #   v = Kp e + Ki z - Kd v^ + Kff v*         Kp = 40 /s, Ki = 0.25, Kd = 0.75, Kff = 0.9
            #       |v_i| <= 0.9 m/s per axis
            #   w = Kr log(R* R^T) - 0.2 w_now           Kr = 58 /s; log() is the rotation error as axis x angle
            #       |w| <= 5 rad/s
            error = target_p - d.site_xpos[self.site]
            velocity = (self.position_gain * error + .25 * self.integral
                        - self.position_damping * self.tcp_velocity + self.position_feedforward * target_velocity)
            requested = velocity.copy()
            np.clip(velocity, -self.max_speed, self.max_speed, out=velocity)
            rotation = d.site_xmat[self.site].reshape(3, 3)
            turn = self.rotation_gain * Rotation.from_matrix(target_r @ rotation.T).as_rotvec() - .2 * twist_now[3:]
            speed = np.linalg.norm(turn)
            if speed > self.max_turn:
                turn *= self.max_turn / speed
            # --- 3. Differential inverse kinematics: joint speeds that give that velocity --------------------
            #   minimise over q':  |J q' - [v; w]|^2 + lambda^2 q'^T W q'
            #   J# = W^-1 J^T (J W^-1 J^T + lambda^2 I)^-1      W = diag(1,1,1,1,1,1,0.05), lambda = 0.05
            #   q'_cmd = J# [v; w]
            # Damped least squares weighted by joint cost: of all joint motions that produce the requested
            # gripper motion, take the cheapest, i.e. the nearest joint angles with the wrist joint favoured.
            weighted = J.T / self.joint_cost[:, None]
            inverse = weighted @ np.linalg.inv(J @ weighted + self.ik_damping ** 2 * np.eye(6))
            command = inverse @ np.r_[velocity, turn]
            # --- 4. Null space: the one spare degree of freedom ----------------------------------------------
            #   s = 2 (q0 - q) on joints 1..6  +  4 max(q_low + 0.35 - q, 0) - 4 max(q - q_high + 0.35, 0)
            #   q'_cmd <- q'_cmd + (I - J# J) s          (I - J# J) projects s onto motions that leave [v; w] alone
            # The spare degree of freedom (motion that leaves the gripper still) holds the reset posture of
            # the first six joints and steers away from joint limits.
            spare = self.posture_gain * (self.posture - q)
            spare[-1] = 0
            spare += 4. * (np.maximum(self.lower + self.limit_margin - q, 0) - np.maximum(q - self.upper + self.limit_margin, 0))
            command += (np.eye(len(self.dofs)) - inverse @ J) @ spare
            # --- 5. Joint speed limits ----------------------------------------------------------------------
            #   k = max_i |q'_cmd,i| / q'_max,i ;  if k > 1:  q'_cmd <- q'_cmd / k
            fastest = (np.abs(command) / self.max_joint_speed).max()
            if fastest > 1:
                command /= fastest  # scaled as a whole, so the gripper keeps its direction of motion
            # --- 6. Joint position limits: solve again without a blocked joint, position first ---------------
            #   blocked_i: within 0.05 rad of a limit and commanded into it.  With F the free joints:
            #   q'_F = Jp#_F v + N1 (Jo_F N1)# (w - Jo_F Jp#_F v) + N2 s_F
            #   N1 = I - Jp#_F Jp_F,  N2 = N1 (I - (Jo_F N1)# Jo_F N1)     (position_first below)
            # A joint on its stop cannot take part. Solving as if it could and then zeroing it stalls the whole
            # arm (measured 2026-12-01: wrist joint 6 on its stop with a leaned gripper held the gripper 32 cm
            # below a rising target). So solve again with only the free joints, position first: the gripper goes
            # where it is asked, and the orientation gets what freedom is left.
            blocked = ((q - self.lower < .05) & (command < 0)) | ((self.upper - q < .05) & (command > 0))
            if blocked.any():
                command = self.position_first(J, velocity, turn, spare, ~blocked)
                fastest = (np.abs(command) / self.max_joint_speed).max()
                if fastest > 1:
                    command /= fastest
            # Brake into joint limits instead of pushing against them.
            command[(q - self.lower < .05) & (command < 0)] = 0
            command[(self.upper - q < .05) & (command > 0)] = 0
            # --- 7. Integral of the position error, with anti-windup -----------------------------------------
            #   z' = e - 2 z          while the gripper speed asked for is being delivered (within 3.5 cm/s)
            #   z' = -12 z            otherwise, so z drains instead of winding up against a limit
            # Integrate only while the requested speed is attainable.
            limited = np.abs(requested - (J @ command)[:3]) > .035
            self.integral += dt * np.where(limited, -12. * self.integral, error - 2. * self.integral)
        else:
            self.reset()
        # --- 8. Joint velocity servo with gravity compensation: the motor torques ----------------------------
        #   tau = g(q, q') + M(q) Ks (q'_cmd - q')        Ks = 200 /s;  g: gravity + Coriolis;  M: joint inertia
        #   tau clipped to the motors' limits
        mujoco.mj_fullM(m, self.mass, d.qM)
        inertia = self.mass[np.ix_(self.dofs, self.dofs)]
        torque = d.qfrc_bias[self.dofs] + inertia @ (self.servo_gain * (command - dq_now))
        d.ctrl[self.actuators] = np.clip(torque, self.torque_low, self.torque_high)

    def position_first(self, J, velocity, turn, spare, free):
        """Joint speeds using only the `free` joints: the gripper's linear velocity exactly (damped), then as much
        of its turn rate as the remaining freedom allows, then the posture pull."""
        cost = self.joint_cost[free]

        def inverse(A, damping):
            weighted = A.T / cost[:, None]
            return weighted @ np.linalg.inv(A @ weighted + damping ** 2 * np.eye(len(A)))

        Jp, Jo = J[:3, free], J[3:, free]
        P = inverse(Jp, self.ik_damping)
        move = P @ velocity
        left = np.eye(free.sum()) - P @ Jp
        # Heavily damped: with a joint out, the orientation is often barely reachable, and chasing it hard
        # swings the arm through wild postures.
        O = inverse(Jo @ left, self.blocked_turn_damping)
        move += left @ O @ (turn - Jo @ move)
        left = left @ (np.eye(free.sum()) - O @ Jo @ left)
        move += left @ spare[free]
        command = np.zeros(len(free))
        command[free] = move
        return command

    def snap(self, target_p, target_r, iterations=40):
        """Instant mode: solve the inverse kinematics for the target pose and write the answer straight to the
        joints (no dynamics, no speed limit, no smoothing). Returns the joint angles it set."""
        m, d = self.model, self.data
        start = d.qpos[self.qpos].copy()

        def solve(seed):
            d.qpos[self.qpos] = seed
            for _ in range(iterations):
                mujoco.mj_kinematics(m, d)
                mujoco.mj_comPos(m, d)
                mujoco.mj_jacSite(m, d, self.jacobian[:3], self.jacobian[3:], self.site)
                J = self.jacobian[:, self.dofs]
                rotation = d.site_xmat[self.site].reshape(3, 3)
                error = np.r_[target_p - d.site_xpos[self.site],
                              Rotation.from_matrix(target_r @ rotation.T).as_rotvec()]
                if np.linalg.norm(error[:3]) < 1e-4 and np.linalg.norm(error[3:]) < 1e-3:
                    break
                weighted = J.T / self.joint_cost[:, None]
                inverse = weighted @ np.linalg.inv(J @ weighted + self.ik_damping ** 2 * np.eye(6))
                q = d.qpos[self.qpos]
                spare = .1 * (self.posture - q)
                spare[-1] = 0
                step = inverse @ error + (np.eye(len(self.dofs)) - inverse @ J) @ spare
                d.qpos[self.qpos] = np.clip(q + np.clip(step, -.4, .4), self.lower + .01, self.upper - .01)
            # Position error in metres plus rotation error in radians, weighted so 1 cm counts like 3 degrees.
            return np.linalg.norm(error[:3]) + .2 * np.linalg.norm(error[3:]), d.qpos[self.qpos].copy()

        # From where the arm is (keeps the solution continuous); if that gets stuck, from the start posture.
        miss, joints = solve(start)
        if miss > .01:
            other = solve(self.posture)
            if other[0] < .5 * miss:
                miss, joints = other
        d.qpos[self.qpos] = joints
        d.qvel[self.dofs] = 0
        return joints
