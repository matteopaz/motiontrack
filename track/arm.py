"""Arm control for the hand-driven Panda.

A hundred times a second a small quadratic program turns "the gripper should be at this pose" into joint
velocities. Its order of importance is fixed: the gripper's position first, then its orientation with whatever
freedom the position leaves, then a comfortable posture. Joint angle, speed and acceleration limits are hard
constraints, so a pose the arm cannot take gives the nearest pose it can, never a jam: the moment the target is
reachable again the arm follows it. A joint-space servo tracks the result at every physics step.

    variables    v, the seven joint velocities

    first        minimise  |Jp v - v*|^2 + turn_worth |Jr v - w*|^2 + damping   (follow the position; the
                           small second term only matters where the position cannot be had)
    then         v = first + N z, with N spanning the joint motions that leave the gripper's position alone:
                 minimise  |Jr v - w*|^2                                 (turn the gripper)
                           + (v - d)' W (v - d)                          (stay near the drift d back to the start
                                                                          posture: spare freedom unwinds the arm)

    always       lo <= v <= hi, from each joint's speed limit, the room left before its angle limit, and what
                 its motor can accelerate; and the gripper's tip stays above the table

At the edge of its reach the arm therefore tips the gripper by itself where that brings the grip point closer,
so the far side of the table is reached without the operator tilting their hand. `turn_worth` sets the exchange
rate, so that a millimetre of reach is not bought with a wild turn of the gripper.
"""
import mujoco
import numpy as np
from quadprog import solve_qp
from scipy.spatial.transform import Rotation


class ArmQP:
    plan_every = 5           # physics steps between solves: 100 Hz at the simulator's 2 ms step
    reach_gain = 14.         # 1/s: gripper speed asked per metre of position error
    turn_gain = 12.          # 1/s: turning speed asked per radian of orientation error
    max_speed = 1.2          # m/s
    max_turn = 4.            # rad/s
    # What is asked of the gripper speeds up and slows down no harder than its motors can deliver (the last two
    # joints have 12 N m for nearly 1 kg m^2 each). Asking for more does not turn the gripper sooner; it only
    # makes the solver swing the whole arm to make up the difference.
    surge = 6.               # m/s^2
    braking = 3.             # m/s^2
    turn_surge = 8.          # rad/s^2
    turn_braking = 7.        # rad/s^2
    joint_speed = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])  # rad/s, the real Panda's limits
    limit_margin = .04       # rad kept clear of each joint limit
    limit_time = .1          # s: a joint may close the room left before its limit no faster than this
    # Part of each motor's torque counted on for acceleration; the rest holds the arm up against gravity.
    torque_share = np.array([.6, .6, .6, .6, .8, .8, .85])
    elbow_bend = .08         # rad the elbow stays short of dead straight, so the arm cannot fold the wrong way
    # The forearm's roll (joint 5) is kept within a quarter turn or so of the middle. Its full travel lets the
    # wrist go round its singularity: a hand that circles there turns joint 5 one way and joint 7 the other
    # until both are on their stops, and the only way back is to circle the other way. With less than half a
    # turn of roll there is no way round, so nothing to wind up.
    forearm_roll = 1.4       # rad
    # Position comes first, at this rate: giving up 1 rad/s of turning is worth 6 cm/s toward the target.
    turn_worth = .06 ** 2
    damping = 1e-3
    joint_cost = np.array([1., 1, 1, 1, .6, .6, .3])  # the wrist joints are the cheap ones to move
    # What it costs each joint to stray from its drift back to the start posture while turning the gripper.
    # The last joint is nearly free: its axis is the gripper's own, so spinning the gripper is its job alone.
    # The other two wrist joints are cheap next to the shoulder and elbow, so the wrist leans the gripper where
    # it can. That matters most near the wrist's singularity (forearm in line with the gripper, 11 degrees away
    # at the start pose): a sideways lean there takes about four times its angle in forearm roll (joint 5) with
    # an equal counter-turn of joint 7, which those two can do in step. Made dear, the solver swings the elbow
    # round instead (joints 1 and 3), which spins the gripper faster than joint 7 can cancel: a 55 degree lean
    # then left the gripper 150 degrees out in spin.
    turn_cost = np.array([.06, .06, .06, .06, .006, .01, .002])
    posture_gain = 1.5       # 1/s: how fast spare freedom drifts back to the start posture
    posture_speed = 1.       # rad/s at most
    stiffness = 900.         # 1/s^2: servo pull on joint angle error
    rate = 60.               # 1/s: servo pull on joint speed error
    lead = .06               # rad the servo's reference may run ahead of the arm (contact, a motor at its limit)
    # robosuite's Panda has air drag switched on, and its gripper bodies carry inertias that the drag model
    # reads as a box about a metre wide. Turning the gripper at 71 degrees a second then costs the last motor
    # its whole 12 N m, so in the stock physics no controller can turn it faster. True cancels the drag on the
    # arm's own joints (objects still feel it). It is a change to the benchmark's physics: demonstrations made
    # with it show wrist speeds the stock arm cannot reach.
    still_air = True

    def __init__(self, model, data, site, dofs, qpos, actuators, torque_limits, floor=None):
        self.model, self.data, self.site, self.floor = model, data, site, floor
        self.dofs, self.qpos, self.actuators = np.asarray(dofs), np.asarray(qpos), np.asarray(actuators)
        self.torque_low, self.torque_high = np.asarray(torque_limits[0], float), np.asarray(torque_limits[1], float)
        joints = model.dof_jntid[self.dofs]
        self.lower, self.upper = model.jnt_range[joints].T.copy()
        self.upper[3] = min(self.upper[3], self.straight_elbow() - self.elbow_bend)
        self.lower[4], self.upper[4] = max(self.lower[4], -self.forearm_roll), min(self.upper[4], self.forearm_roll)
        self.home = data.qpos[self.qpos].copy()
        self.jacobian = np.zeros((6, model.nv))
        self.mass = np.zeros((model.nv, model.nv))
        self.reset()

    def reset(self):
        self.reference = self.data.qpos[self.qpos].copy()
        self.velocity = np.zeros(len(self.dofs))
        self.steps = 0
        self.asked = np.zeros(6)  # the gripper velocity asked for last tick: along x, y, z and about them
        # How far the gripper is from the pose asked for (m, rad), which joints the last solve held at a bound of
        # any kind, and which are at the end of their travel.
        self.report = dict(position=0., turn=0., limited=[], stops=[])

    def straight_elbow(self):
        """The elbow angle at which upper arm and forearm are in line (shoulder to wrist farthest apart)."""
        m, d = self.model, self.data
        keep = d.qpos.copy()
        shoulder, wrist = m.dof_bodyid[self.dofs[1]], m.dof_bodyid[self.dofs[5]]
        angles = np.linspace(self.lower[3], self.upper[3], 400)
        reach = []
        for angle in angles:
            d.qpos[self.qpos[3]] = angle
            mujoco.mj_kinematics(m, d)
            reach.append(np.linalg.norm(d.xpos[wrist] - d.xpos[shoulder]))
        d.qpos[:] = keep
        mujoco.mj_kinematics(m, d)
        return float(angles[int(np.argmax(reach))])

    def bounds(self, q, inertia, dt):
        """Slowest and fastest each joint may be asked to go this tick."""
        margin = np.minimum(self.limit_margin, .45 * (self.upper - self.lower))
        low = np.clip((self.lower + margin - q) / self.limit_time, -self.joint_speed, self.joint_speed)
        high = np.clip((self.upper - margin - q) / self.limit_time, -self.joint_speed, self.joint_speed)
        # What the motors can do from the speed commanded last tick.
        step = self.torque_share * np.minimum(-self.torque_low, self.torque_high) / np.diag(inertia) * dt
        slow, fast = self.velocity - step, self.velocity + step
        # A joint already outside the allowed band (thrown past its margin) heads back as hard as it can.
        return np.where(fast < low, fast, np.where(slow > high, slow, np.maximum(low, slow))), \
            np.where(fast < low, fast, np.where(slow > high, slow, np.minimum(high, fast)))

    def plan(self, target_p, target_r, target_v, following):
        """Choose joint velocities for the next ticks. Call after mj_step1, so positions are current."""
        m, d = self.model, self.data
        dt = self.plan_every * m.opt.timestep
        q = d.qpos[self.qpos]
        mujoco.mj_fullM(m, self.mass, d.qM)
        low, high = self.bounds(q, self.mass[np.ix_(self.dofs, self.dofs)], dt)
        if not following:
            self.velocity = np.clip(0., low, high)  # stop as fast as the motors allow
            self.asked[:] = 0
            return
        mujoco.mj_jacSite(m, d, self.jacobian[:3], self.jacobian[3:], self.site)
        Jp, Jr = self.jacobian[:3, self.dofs], self.jacobian[3:, self.dofs]
        position, rotation = d.site_xpos[self.site], d.site_xmat[self.site].reshape(3, 3)

        offset = np.asarray(target_p) - position
        distance = np.linalg.norm(offset)
        speed = min(self.reach_gain * distance, np.sqrt(2 * self.braking * distance), self.max_speed)
        velocity = (offset / distance * speed if distance > 1e-9 else np.zeros(3)) + target_v
        fastest = np.linalg.norm(velocity)
        if fastest > self.max_speed:
            velocity *= self.max_speed / fastest
        twist = Rotation.from_matrix(np.asarray(target_r) @ rotation.T).as_rotvec()
        # Spinning the gripper about its own axis is the last joint's job, so no more spin is asked for than
        # that joint has travel left, and (below) none faster than it can turn. The rest is dropped, not handed
        # to the other joints, which would twist the whole arm up to supply it and leave it wound up. It is
        # taken up again the moment the target turns back.
        axis = Jr[:, 6]
        spin = twist @ axis
        most = max(self.upper[6] - self.limit_margin - q[6], 0.)
        least = min(self.lower[6] + self.limit_margin - q[6], 0.)
        twist -= (spin - np.clip(spin, least, most)) * axis
        angle = np.linalg.norm(twist)
        turn = twist / angle * min(self.turn_gain * angle, np.sqrt(2 * self.turn_braking * angle), self.max_turn) \
            if angle > 1e-9 else np.zeros(3)
        for wanted, part, limit in ((velocity, slice(0, 3), self.surge * dt), (turn, slice(3, 6), self.turn_surge * dt)):
            change = wanted - self.asked[part]
            size = np.linalg.norm(change)
            self.asked[part] += change if size <= limit else change * limit / size
        velocity, turn = self.asked[:3], self.asked[3:]
        spin = turn @ axis
        turn = turn + (np.clip(spin, -self.joint_speed[6], self.joint_speed[6]) - spin) * axis

        eye = np.eye(len(q))
        limits, least = [eye, -eye], [low, -high]
        if self.floor is not None:
            # The grip point may sink toward the table no faster than closes the gap in limit_time.
            limits.append(Jp[2][:, None])
            least.append([(self.floor - position[2]) / self.limit_time])
        C, b = np.hstack(limits), np.concatenate(least)
        cost = self.damping * np.diag(self.joint_cost)
        try:
            first = np.clip(solve_qp(Jp.T @ Jp + self.turn_worth * Jr.T @ Jr + cost,
                                     Jp.T @ velocity + self.turn_worth * Jr.T @ turn, C, b)[0], low, high)
            free = np.linalg.svd(Jp)[2][3:].T  # joint motions that do not move the grip point
            A, W = Jr @ free, np.diag(self.turn_cost)
            drift = np.clip(self.posture_gain * (self.home - q), -self.posture_speed, self.posture_speed)
            drift[6] = 0  # where the last joint sits is the spin that was asked for, not a posture to undo
            z = solve_qp(
                A.T @ A + free.T @ W @ free + 1e-9 * np.eye(free.shape[1]),
                A.T @ (turn - Jr @ first) + free.T @ W @ (drift - first),
                np.hstack([free.T, -free.T]), np.concatenate([low - first, first - high]))[0]
            second = first + free @ z
        except ValueError:  # limits that cannot all hold at once (a joint thrown far outside them): just brake
            second = np.clip(0., low, high)
        self.velocity = np.clip(second, low, high)
        tight = (self.velocity <= low + 1e-6) | (self.velocity >= high - 1e-6)
        ended = (q < self.lower + 1.5 * self.limit_margin) | (q > self.upper - 1.5 * self.limit_margin)
        self.report = dict(position=float(distance), turn=float(angle), limited=np.flatnonzero(tight).tolist(),
                           stops=np.flatnonzero(ended).tolist())

    def servo(self):
        """Set the arm's motor torques for this physics step. Call between mj_step1 and mj_step2."""
        m, d = self.model, self.data
        q, speed = d.qpos[self.qpos], d.qvel[self.dofs]
        self.reference = q + np.clip(self.reference + self.velocity * m.opt.timestep - q, -self.lead, self.lead)
        mujoco.mj_fullM(m, self.mass, d.qM)
        inertia = self.mass[np.ix_(self.dofs, self.dofs)]
        torque = d.qfrc_bias[self.dofs] + inertia @ (self.stiffness * (self.reference - q) + self.rate * (self.velocity - speed))
        d.ctrl[self.actuators] = np.clip(torque, self.torque_low, self.torque_high)
        d.qfrc_applied[self.dofs] = -d.qfrc_fluid[self.dofs] if self.still_air else 0.

    def step(self, target_p, target_r, target_v, following):
        """One physics step's worth of control: plan when due, then drive the motors."""
        if self.steps % self.plan_every == 0:
            self.plan(target_p, target_r, target_v, following)
        self.steps += 1
        self.servo()
