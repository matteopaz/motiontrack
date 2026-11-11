"""Feasible arm-only IK bounds, with bounded numerical recovery."""
import numpy as np
import mink
import mujoco
from mink.tasks import BaseTask, Objective
from qpsolvers.exceptions import SolverError
from scipy.linalg import cholesky,solve_triangular
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation


class WristReach:
    """Feasible shoulder-to-wrist distance for the iiwa elbow and TCP offset."""

    def __init__(self, model, data):
        self.shoulder = data.xanchor[1].copy()
        self.upper = np.linalg.norm(data.xanchor[3] - self.shoulder)
        self.forearm = np.linalg.norm(data.xanchor[5] - data.xanchor[3])
        self.tool = np.linalg.norm(data.site('tcp').xpos - data.xanchor[5])
        elbow_stop = min(abs(model.jnt_range[3])) - .085
        self.inner = self._distance(elbow_stop)
        self.outer = self._distance(.24)
        self.lower = model.jnt_range[:7, 0] + .04
        self.upper_limit = model.jnt_range[:7, 1] - .04
        self.swivel = np.linspace(0., 2 * np.pi, 32, endpoint=False)
        self.swivel_cos = np.cos(self.swivel)[:, None]
        self.swivel_sin = np.sin(self.swivel)[:, None]
        self.model = model
        self.probe = mujoco.MjData(model)

    def _distance(self, elbow):
        return np.sqrt(self.upper**2 + self.forearm**2 + 2 * self.upper * self.forearm * np.cos(elbow))

    def project(self, position, rotation, actual_position, actual_rotation):
        ray = position - self.shoulder
        distance = np.linalg.norm(ray)
        if distance < 1e-8:
            ray = actual_position - self.shoulder
        radial = ray / max(np.linalg.norm(ray), 1e-8)
        # Preserve the TCP position whenever a change in tilt suffices.
        reach = np.clip(distance, self.inner - self.tool + .001, self.outer + self.tool - .001)
        if reach != distance:
            position = self.shoulder + radial * reach
        normal = rotation[:, 2]
        cosine = np.clip(normal @ radial, -1., 1.)
        pivot = reach**2 + self.tool**2
        denom = 2 * self.tool * reach
        low = (pivot - self.outer**2) / denom
        high = (pivot - self.inner**2) / denom
        feasible = np.clip(cosine, low, high)
        if feasible == cosine:
            return position, rotation, 0.

        # Select a stable side of the cone near collinearity.
        tangent = normal - cosine * radial
        if np.linalg.norm(tangent) < .06:
            tangent = actual_rotation[:, 2] - (actual_rotation[:, 2] @ radial) * radial
            if np.linalg.norm(tangent) < .06:
                tangent = rotation[:, 1] - (rotation[:, 1] @ radial) * radial
        tangent /= np.linalg.norm(tangent)
        feasible = np.clip(feasible, -1., 1.)
        wanted = radial * feasible + tangent * np.sqrt(1. - feasible**2)
        axis = np.cross(normal, wanted)
        sine = np.linalg.norm(axis)
        turn = np.arctan2(sine, normal @ wanted)
        projected = Rotation.from_rotvec(axis * (turn / max(sine, 1e-12))).as_matrix() @ rotation
        return position, projected, float(turn)

    @staticmethod
    def _zyz(rotations, first):
        """Both Z-Y-Z branches, in joint coordinates."""
        sine = np.hypot(rotations[:, 0, 2], rotations[:, 1, 2])
        a = np.arctan2(rotations[:, 1, 2], rotations[:, 0, 2])
        b = np.arctan2(sine, rotations[:, 2, 2])
        c = np.arctan2(rotations[:, 2, 1], -rotations[:, 2, 0])
        straight = (sine < 1e-7) & (b < 1e-6)
        a[straight] = first
        c[straight] = np.arctan2(rotations[straight, 1, 0], rotations[straight, 0, 0]) - first
        return np.column_stack((a, b, c)), np.column_stack((a + np.pi, -b, c + np.pi))

    def posture(self, position, rotation, data):
        """Find a nearby joint-limit-feasible elbow swivel for this tool pose."""
        q = data.qpos[:7]
        wrist = position - self.tool * rotation[:, 2] - self.shoulder
        distance = np.linalg.norm(wrist)
        if not self.inner - 1e-8 <= distance <= self.outer + 1e-8:
            return None
        direction = wrist / distance
        tangent = data.xanchor[3] - self.shoulder
        tangent -= direction * (tangent @ direction)
        if np.linalg.norm(tangent) < 1e-6:
            tangent = np.cross(direction, np.eye(3)[np.argmin(np.abs(direction))])
        tangent /= np.linalg.norm(tangent)
        across = np.cross(direction, tangent)
        axial = (self.upper**2 + distance**2 - self.forearm**2) / (2 * distance)
        radius = np.sqrt(max(0., self.upper**2 - axial**2))
        elbows = direction * axial + radius * (self.swivel_cos * tangent + self.swivel_sin * across)
        z = elbows / self.upper
        forearm = (wrist - elbows) / self.forearm
        cosine = np.clip((distance**2 - self.upper**2 - self.forearm**2) / (2 * self.upper * self.forearm), -1., 1.)
        elbow_angle = np.arccos(cosine) * (1. if q[3] > 0. else -1.)
        x = (forearm - cosine * z) / np.sin(-elbow_angle)
        shoulder = np.stack((x, np.cross(z, x), z), axis=2)
        elbow = shoulder @ Rotation.from_rotvec([0., -elbow_angle, 0.]).as_matrix()
        shoulders = self._zyz(shoulder, q[0])
        wrists = self._zyz(np.swapaxes(elbow, 1, 2) @ rotation, q[4])
        candidates = np.vstack([np.column_stack((s, np.full(len(s), elbow_angle), w))
                                for s in shoulders for w in wrists])
        candidates = (candidates + np.pi) % (2 * np.pi) - np.pi
        # Joint 7 has limits just inside ±pi. Use the physical difference
        # across those limits, since a wrap there would cross a hard stop.
        feasible = np.all((candidates >= self.lower) & (candidates <= self.upper_limit), axis=1)
        candidates = candidates[feasible]
        if not len(candidates):
            return None
        travel = np.abs(candidates - q)
        margins = np.minimum(candidates - self.lower, self.upper_limit - candidates)
        cost = np.max(travel, axis=1) + .16 * np.linalg.norm(travel, axis=1)
        cost += .40 * np.sum(np.maximum(0., .38 - margins)**2, axis=1) / .38**2
        self.probe.qpos[7:] = np.clip(data.qpos[7:], 0., .025)
        for index in np.argsort(cost)[:6]:
            candidate = candidates[index]
            if self._clear(candidate):
                return candidate
        return None

    def _clear(self, arm):
        self.probe.qpos[:7] = arm
        mujoco.mj_fwdPosition(self.model, self.probe)
        return not any(contact.dist < -.001 for contact in self.probe.contact)

    def path_clear(self, data, posture):
        self.probe.qpos[7:] = np.clip(data.qpos[7:], 0., .025)
        delta = posture - data.qpos[:7]
        samples = max(2, int(np.ceil(np.max(np.abs(delta)) / .14)) + 1)
        return all(self._clear(data.qpos[:7] + t * delta) for t in np.linspace(0., 1., samples))

class ArmBounds(mink.Limit):
    """Brake before joint stops; recover soft-physics overshoot at bounded speed.

    Unlike a one-step position correction intersected with a velocity limit,
    these bounds remain feasible when actual q is already beyond a stop.
    The gripper is controlled separately and has no rows in this constraint.
    """
    def __init__(self,model):
        self.model=model;self.projection=np.eye(model.nv)[:7]
        self.lower=model.jnt_range[:7,0]+.03;self.upper=model.jnt_range[:7,1]-.03
        self.velocity=1.5;self.braking=6.;self.recovery=.3
        self.previous_command = None
        self.acceleration = 40.
    def velocities(self,q,dt):
        q=np.asarray(q)[:7];below=q-self.lower;above=self.upper-q
        def approach(distance):
            return np.minimum(self.velocity,np.minimum(np.sqrt(2*self.braking*np.maximum(distance,0)),.8*np.maximum(distance,0)/dt))
        lower=-approach(below);upper=approach(above)
        low_out=below<0;high_out=above<0
        lower[low_out]=np.minimum(self.recovery,-.8*below[low_out]/dt)
        upper[high_out]=-np.minimum(self.recovery,-.8*above[high_out]/dt)
        return lower,upper
    def command_limits(self, q, dt):
        lower, upper = self.velocities(q, dt)
        if self.previous_command is not None:
            # When the previous command is outside the new feasible interval,
            # brake or recover immediately, then apply the acceleration limit.
            previous = np.clip(self.previous_command, lower, upper)
            change = self.acceleration * dt
            lower = np.maximum(lower, previous - change)
            upper = np.minimum(upper, previous + change)
        return lower, upper

    def compute_qp_inequalities(self,configuration,dt):
        lower,upper=self.command_limits(configuration.q,dt)
        return mink.Constraint(G=np.vstack([self.projection,-self.projection]),h=np.r_[upper,-lower]*dt)


class TwistTask(BaseTask):
    """Match a world-frame TCP twist with joint-space regularization."""

    rotation_length = .30  # m/rad, also used for the conditioning metric
    singular_threshold = .065
    full_rotation_weight = .36
    min_rotation_weight = .045
    position_priority_distance = .07
    posture_guide_weight = .065

    def __init__(self, model, neutral):
        self.model = model
        self.site = model.site('tcp').id
        self.neutral = neutral.copy()
        self.jacobian = np.zeros((6, model.nv))
        self.weights = np.empty((20, model.nv))
        self.desired = np.empty(20)
        self.arm_axes = np.eye(model.nv)[:7]
        self.sigma_min = None
        self.rotation_weight = self.rotation_length
        self.probe = mujoco.MjData(model)
        self.probe_jacobian = self.jacobian.copy()

    def _mobility(self, qpos):
        self.probe.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.probe)
        mujoco.mj_comPos(self.model, self.probe)
        jacobian = self.probe_jacobian
        mujoco.mj_jacSite(self.model, self.probe, jacobian[:3], jacobian[3:], self.site)
        jacobian[3:] *= self.rotation_length
        singular_values = np.linalg.svd(jacobian[:, :7], compute_uv=False)
        return .5 * np.log(singular_values**2 + .025**2).sum()

    def set_twist(self, data, linear, angular, position_error, dt, posture=None,
                  reroute=False, wrist_correction=0.):
        j = self.jacobian
        mujoco.mj_jacSite(self.model, data, j[:3], j[3:], self.site)
        j[3:] *= self.rotation_length
        _, singular_values, directions = np.linalg.svd(j[:, :7], full_matrices=True)
        self.sigma_min = float(singular_values[-1])
        weakness = np.maximum(0., 1. - singular_values / self.singular_threshold)

        # If the wrist is pulling the arm off a position it can reach, smoothly
        # give more of the available joint motion to translation.
        compatible = np.clip(1. - wrist_correction / .40, 0., 1.)
        weight = self.full_rotation_weight + .07 * compatible
        distance = self.position_priority_distance + .030 * compatible
        self.rotation_weight = self.min_rotation_weight + (weight - self.min_rotation_weight) / (
            1 + (position_error / distance)**2)
        orientation_priority = self.rotation_weight / self.rotation_length
        self.weights[:3] = j[:3]
        self.weights[3:6] = j[3:] * orientation_priority
        self.desired[:3] = linear * dt
        self.desired[3:6] = angular * self.rotation_weight * dt

        # Regularize the weak singular directions without slowing well
        # conditioned directions. Choose a useful posture in redundant motion.
        self.weights[6:12] = 0.
        self.weights[6:12, :7] = (.10 * weakness)[:, None] * directions[:6]
        q = data.qpos[:7]
        margin = np.minimum(q - self.model.jnt_range[:7, 0], self.model.jnt_range[:7, 1] - q)
        near_limit = np.clip(1. - margin / .55, 0., 1.)
        preferred = np.clip(-.65 * (q - self.neutral) - .65 * near_limit * np.sign(q), -.85, .85)
        # At exact rank loss, the weak-mode posture objective creates a
        # bend even if the manipulability gradient itself vanishes.
        self.desired[6:12] = .6 * weakness * (self.weights[6:12, :7] @ preferred) * dt
        null = directions[-1]
        self.weights[13:] = 0.
        self.desired[13:] = 0.
        if posture is not None:
            reference_speed = np.clip(2.5 * (posture - q), -1.35, 1.35)
            preferred = .35 * preferred + .65 * reference_speed
            # A weak reference helps the optimizer unwind a stopped joint
            # even if the exact instantaneous null direction is constrained.
            guide = self.posture_guide_weight * np.clip(max(near_limit), 0., 1.)
            self.weights[13:] = guide * self.arm_axes
            self.desired[13:] = guide * reference_speed * dt
        posture_speed = float(null @ preferred)
        if self.sigma_min < self.singular_threshold:
            # A directional derivative along the null vector suffices. Two
            # FK probes measure which redundant direction improves mobility.
            offset = np.r_[.004 * null, np.zeros(self.model.nq - 7)]
            gradient = (self._mobility(data.qpos + offset) - self._mobility(data.qpos - offset)) / .008
            posture_speed += weakness[-1] * np.clip(.25 * gradient, -.8, .8)
        self.weights[12] = 0.
        self.weights[12, :7] = .09 * null
        self.desired[12] = .09 * np.clip(posture_speed, -.85, .85) * dt
        if reroute:
            # Follow a screened joint path out of a stalled IK branch. Use a
            # common progress rate and the same feasible QP limits as normal.
            delta = posture - q
            twist = j[:, :7] @ delta
            rate = min(12., 1.5 / max(np.max(np.abs(delta)), 1e-8),
                       .9 / max(np.max(np.abs(twist[:3])), 1e-8),
                       2.5 * self.rotation_length / max(np.linalg.norm(twist[3:]), 1e-8))
            self.weights[:13] *= .08
            self.desired[:13] *= .08
            self.weights[13:] = self.arm_axes
            self.desired[13:] = rate * delta * dt

    def compute_qp_residual(self, configuration):
        return self.weights, self.desired, 0.

    def compute_qp_objective(self, configuration):
        return Objective(self.weights.T @ self.weights, -(self.desired @ self.weights))


class RobustIK:
    damping=4e-5
    def __init__(self,model):
        self.bounds=ArmBounds(model)
        self.freeze=mink.DofFreezingTask(model,list(range(7,model.nv)))
        self.status='QP';self.failures=0;self.last_error=None
    def solve(self,configuration,task,dt,previous_command=None):
        self.bounds.previous_command = previous_command
        lower,upper=self.bounds.command_limits(configuration.q,dt)
        try:
            velocity=mink.solve_ik(configuration,[task],dt,solver='daqp',damping=self.damping,limits=[self.bounds],constraints=[self.freeze],primal_tol=1e-10,dual_tol=1e-9,iter_limit=500)
            if not np.all(np.isfinite(velocity)):raise FloatingPointError('Non-finite QP result')
            # Check actual bounds rather than trusting a solver status flag.
            if np.any(velocity[:7]<lower-1e-5) or np.any(velocity[:7]>upper+1e-5):raise FloatingPointError('QP result violated arm bounds')
            self.status='QP';return np.clip(velocity[:7],lower,upper)
        except (mink.NoSolutionFound,SolverError,np.linalg.LinAlgError,FloatingPointError) as exc:
            self.failures+=1;self.last_error=str(exc)
        try:
            # Same Mink objective, reduced to the seven actuated arm DOFs.
            # Cholesky converts the regularized box QP into bounded least squares.
            objective=task.compute_qp_objective(configuration)
            H=objective.H[:7,:7]+self.damping*np.eye(7);c=objective.c[:7]
            L=cholesky(H,lower=True)
            b=solve_triangular(L,-c,lower=True)
            result=lsq_linear(L.T,b,bounds=(lower*dt,upper*dt),method='bvls',tol=1e-10,max_iter=100)
            if not result.success or not np.all(np.isfinite(result.x)):raise FloatingPointError('Bounded fallback did not converge')
            self.status='bounded fallback'
            return np.clip(result.x/dt,lower,upper)
        except (ValueError,np.linalg.LinAlgError,FloatingPointError):
            # One bad numerical step never latches control off or reuses stale
            # outgoing velocity. Retry on the next tick, within the same bounds.
            self.status='bounded hold / retry'
            # Numerical stop keeps the original joint braking/recovery bounds.
            lower, upper = self.bounds.velocities(configuration.q, dt)
            return np.clip(np.zeros(7),lower,upper)
