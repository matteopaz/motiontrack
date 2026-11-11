"""Continuous pose smoothing and bounded jaw motion."""
import numpy as np
from scipy.spatial.transform import Rotation

JAW_TRAVEL = .025
JAW_SPEED = .08


def smoothstep(x):
    x = np.clip(x, 0., 1.)
    return x * x * (3. - 2. * x)


class MotionFilter:
    """Adapt to a large innovation or coherent motion without a sticky deadband."""

    def __init__(self, noise, rest_tau):
        self.noise = noise
        self.rest_tau = rest_tau
        self.reset()

    def reset(self):
        self.velocity = np.zeros(3)
        self.energy = 0.
        self.confidence = 0.
        self.recent_increments = []

    def update(self, delta, error, dt):
        instant = delta / dt
        speed = np.linalg.norm(instant)
        preceding = max(0., float(self.velocity @ instant) / max(speed, 1e-9))
        alpha = -np.expm1(-dt / .065)
        self.velocity += alpha * (instant - self.velocity)
        self.energy += alpha * (speed - self.energy)
        coherent_speed = np.linalg.norm(self.velocity)
        coherence = coherent_speed / max(self.energy, 1e-9)
        consistent = smoothstep((coherence - .74) / .24)
        motion = consistent * smoothstep((coherent_speed * dt / self.noise - .12) / .75)
        innovation = smoothstep((np.linalg.norm(error) / self.noise - 3.2) / 1.8)
        rest = -np.expm1(-dt / self.rest_tau)
        self.recent_increments = [*self.recent_increments[-2:], speed * dt]
        if len(self.recent_increments) == 3:
            # When the observation is precise, even sub-millimeter changes
            # can be followed quickly. No fixed displacement is ignored.
            precision = smoothstep((1. - max(self.recent_increments) / self.noise) / .85)
            rest += precision * (-np.expm1(-dt / .026) - rest)
        self.confidence = float(motion)

        # A forecast stops immediately on a reversal or a stationary sample.
        # Keep the forecast out of the filter state so it cannot bias a hold.
        along = max(0., float(self.velocity @ instant) / max(coherent_speed, 1e-9))
        continuing = min(1., preceding / max(.4 * speed, 1e-9))
        feedforward = self.velocity * motion * continuing * min(1., along / max(coherent_speed, 1e-9))
        return rest + (.99 - rest) * max(motion, innovation), feedforward


class PoseFilter:
    def __init__(self):
        self.translation = MotionFilter(noise=.002, rest_tau=.46)
        self.attitude = MotionFilter(noise=np.deg2rad(.5), rest_tau=.28)
        self.reset()

    def reset(self):
        self.position = self.rotation = self.time = None
        self.raw_position = self.raw_rotation = None
        self.translation.reset()
        self.attitude.reset()
        self.velocity = np.zeros(3)
        self.angular_velocity = np.zeros(3)

    @property
    def motion_confidence(self):
        return self.translation.confidence

    def update(self, position, rotation, now):
        position = np.asarray(position, float)
        rotation = np.asarray(rotation, float)
        dt = now - self.time if self.time is not None else 0.
        if dt <= 0 or dt > .12:
            self.reset()
            self.position = position.copy()
            self.rotation = rotation.copy()
        else:
            error = position - self.position
            gain, self.velocity = self.translation.update(position - self.raw_position, error, dt)
            self.position += gain * error
            error = Rotation.from_matrix(rotation @ self.rotation.T).as_rotvec()
            delta = Rotation.from_matrix(rotation @ self.raw_rotation.T).as_rotvec()
            gain, self.angular_velocity = self.attitude.update(delta, error, dt)
            self.rotation = Rotation.from_rotvec(gain * error).as_matrix() @ self.rotation
        self.raw_position = position.copy()
        self.raw_rotation = rotation.copy()
        self.time = now
        return self.position.copy(), self.rotation.copy()


class GripperFilter:
    def __init__(self):
        self.smoothed = 0.
        self.intermediate = 0.
        self.position = 0.
        self.previous_raw = 0.
        self.derivative = 0.
        self.energy = 0.
        self.still_time = 0.

    def update(self, openness, dt):
        openness = float(np.clip(openness, 0, 1))
        delta = openness - self.previous_raw
        derivative = delta / dt
        self.still_time = self.still_time + dt if abs(delta) < .001 else 0.
        self.previous_raw = openness
        alpha = -np.expm1(-dt / .065)
        self.derivative += alpha * (derivative - self.derivative)
        self.energy += alpha * (abs(derivative) - self.energy)
        coherence = abs(self.derivative) / max(self.energy, 1e-9)
        motion = smoothstep((coherence - .68) / .29)
        gain = smoothstep((abs(self.derivative) - .08) / .32) * motion
        quiet = smoothstep((self.still_time - .055) / .050)
        slow_tau = .13 * (1. - quiet) + .026 * quiet
        tau = slow_tau * (1. - gain) + .004 * gain
        response = -np.expm1(-dt / tau)
        self.intermediate += response * (openness - self.intermediate)
        self.smoothed += response * (self.intermediate - self.smoothed)
        self.position += np.clip(self.smoothed * JAW_TRAVEL - self.position,
                                 -JAW_SPEED * dt, JAW_SPEED * dt)
        return self.position


def synchronize_jaws(position, velocity, previous, dt):
    """Project the two opposed jaw slides onto their shared stroke."""
    previous = min(JAW_TRAVEL, max(0., previous))
    travel = JAW_SPEED * dt
    lower = max(0., previous - travel)
    upper = min(JAW_TRAVEL, previous + travel)
    common = min(upper, max(lower, .5 * (position[0] + position[1])))
    position[:] = common
    velocity[:] = (common - previous) / dt
