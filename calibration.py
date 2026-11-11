"""Fit an operator frame and map its six limits into the iiwa's front work box."""

from collections.abc import Mapping

import numpy as np
from scipy.spatial.transform import Rotation

CALIBRATION_STEPS = ('center', 'left', 'right', 'up', 'down', 'near', 'far')
AXIS_PAIRS = (('near', 'far'), ('right', 'left'), ('down', 'up'))

PALM_DOWN = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])

# MediaPipe positions are approximate. Require more separation in depth,
# where the single-camera estimate is noisier than the image-plane position.
MIN_HALF_SPAN = np.array([.045, .025, .025])


class CalibrationError(ValueError):
    """A failed fit with the pose to recapture."""

    def __init__(self, step, message):
        super().__init__(message)
        self.step = step


class BoxCalibration:
    def __init__(self, anchors, basis, input_lower, input_upper, correction, workspace):
        self.anchors = anchors
        self.basis = basis
        self.input_lower = input_lower
        self.input_upper = input_upper
        self.correction = correction
        self.center = np.array(anchors['center']['p'])
        self.radius = float(np.max(np.r_[-input_lower, input_upper]))
        self.workspace = workspace
        self.output_center = workspace.center
        self.active = False
        self.ready = True
        self.input_fraction = 0.
        self.last_limit = workspace.radius(np.array([1., 0., 0.]))

    @classmethod
    def fit(cls, anchors, workspace):
        if not isinstance(anchors, Mapping):
            raise CalibrationError('center', 'Capture the center pose.')
        positions = {}
        quaternions = {}
        saved = {}
        for step in CALIBRATION_STEPS:
            anchor = anchors.get(step)
            if not isinstance(anchor, Mapping):
                raise CalibrationError(step, 'Capture this pose again.')
            try:
                position = np.asarray(anchor.get('p'), dtype=float)
            except (TypeError, ValueError, OverflowError) as exc:
                raise CalibrationError(step, 'Capture this pose again.') from exc
            if position.shape != (3,) or not np.all(np.isfinite(position)) or np.max(np.abs(position)) > 5:
                raise CalibrationError(step, 'Capture this pose again.')
            positions[step] = position
            saved[step] = {'p': position.tolist()}
            if step == 'center' or anchor.get('r') is not None:
                try:
                    quat = np.asarray(anchor.get('r'), dtype=float)
                    if quat.shape != (4,) or not np.all(np.isfinite(quat)) or not .5 <= np.linalg.norm(quat) <= 1.5:
                        raise ValueError('invalid quaternion')
                    quaternions[step] = Rotation.from_quat(quat)
                except (ValueError, TypeError, OverflowError) as exc:
                    raise CalibrationError(step, 'Raise your fingertips so the laptop can see your palm.') from exc
                saved[step]['r'] = quat.tolist()

        center = positions['center']
        directions = []
        for axis, (negative, positive) in enumerate(AXIS_PAIRS):
            difference = positions[positive] - positions[negative]
            span = np.linalg.norm(difference)
            if span < 2 * MIN_HALF_SPAN[axis] or difference[axis] < .5 * span:
                step = min((negative, positive), key=lambda name: (
                    positions[name][axis] - center[axis]) * (-1 if name == negative else 1))
                raise CalibrationError(step, 'Move farther in the indicated direction from center.')
            directions.append(difference / span)
        measured = np.column_stack(directions)
        alignment = np.abs(measured.T @ measured - np.eye(3))
        if np.max(alignment) > .55 or np.linalg.det(measured) <= 0:
            # Repeat the axis least aligned with the camera's nominal axes.
            axis = int(np.argmin(np.diag(measured)))
            raise CalibrationError(AXIS_PAIRS[axis][1], 'Move along one axis and keep the other two near center.')
        left, _, right = np.linalg.svd(measured)
        basis = left @ right

        lower, upper = np.zeros(3), np.zeros(3)
        for axis, (negative, positive) in enumerate(AXIS_PAIRS):
            for step, sign, bound in ((negative, -1, lower), (positive, 1, upper)):
                offset = basis.T @ (positions[step] - center)
                distance = sign * offset[axis]
                if distance < MIN_HALF_SPAN[axis]:
                    raise CalibrationError(step, 'Move farther in the indicated direction from center.')
                if distance < .65 * np.linalg.norm(offset):
                    raise CalibrationError(step, 'Keep the other two directions near center.')
                bound[axis] = offset[axis]

        palm_reference = quaternions['center']
        measured_palm = basis.T @ palm_reference.as_matrix()
        if measured_palm[2, 2] > -.30 or measured_palm[0, 1] < .45:
            raise CalibrationError('center', 'Start with your palm down, then raise your fingertips about 45°.')
        for step, rotation in quaternions.items():
            if (palm_reference.inv() * rotation).magnitude() > np.pi / 4:
                raise CalibrationError(step, 'Keep the same wrist tilt used at center.')

        # Correct the reference in tool coordinates. Relative rotations of
        # the hand still act about the same axes as relative translations.
        correction = measured_palm.T @ PALM_DOWN
        return cls(saved, basis, lower, upper, correction, workspace)

    def map(self, position):
        offset = self.basis.T @ (np.asarray(position) - self.center)
        extents = np.where(offset < 0, -self.input_lower, self.input_upper)
        normalized = offset / extents
        self.input_fraction = float(np.max(np.abs(normalized)))
        if self.input_fraction <= 1e-9:
            return self.output_center.copy()
        robot_extents = np.where(offset < 0, self.output_center - self.workspace.lower,
                                 self.workspace.upper - self.output_center)
        ray = np.clip(normalized, -1., 1.) * robot_extents
        direction = ray / np.linalg.norm(ray)
        self.last_limit = self.workspace.radius(direction)
        target = self.output_center + direction * self.last_limit * min(1., self.input_fraction)
        target[0] = max(0., target[0])
        return target

    def map_rotation(self, rotation):
        return self.basis.T @ rotation @ self.correction

    def description(self):
        return {
            'mode': 'box',
            'anchors': self.anchors,
            'basis': self.basis.tolist(),
            'input_lower': self.input_lower.tolist(),
            'input_upper': self.input_upper.tolist(),
            'robot_center': self.output_center.tolist(),
            'robot_lower': self.workspace.lower.tolist(),
            'robot_upper': self.workspace.upper.tolist(),
        }
