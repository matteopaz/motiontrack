import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from calibration import (
    AXIS_PAIRS,
    PALM_DOWN,
    BoxCalibration,
    CalibrationError,
)
from workspace import FrontWorkspace, ReachEnvelope


@pytest.fixture(scope="module")
def front():
    description = json.loads((Path(__file__).parents[1] / "models/workspace.json").read_text())
    return FrontWorkspace(ReachEnvelope(description))


def anchors():
    basis = Rotation.from_euler('xyz', [15, -24, 8], degrees=True).as_matrix()
    center = np.array([-.53, .06, -.08])
    tilt = Rotation.from_euler('y', -45, degrees=True).as_matrix()
    quaternion = Rotation.from_matrix(basis @ tilt @ PALM_DOWN).as_quat()
    samples = {'center': {'p': center.tolist(), 'r': quaternion.tolist()}}
    for axis, pair in enumerate(AXIS_PAIRS):
        for step, distance in zip(pair, (-.08 - .01 * axis, .17 + .02 * axis)):
            samples[step] = {'p': (center + basis[:, axis] * distance).tolist()}
    return samples, basis, quaternion


def test_tilted_camera_and_asymmetric_spans_reach_each_axis_boundary(front):
    samples, basis, _ = anchors()
    calibration = BoxCalibration.fit(samples, front)
    np.testing.assert_allclose(calibration.basis, basis, atol=1e-12)
    np.testing.assert_allclose(calibration.map(samples['center']['p']), front.center)
    for axis, (negative, positive) in enumerate(AXIS_PAIRS):
        for step, sign in ((negative, -1), (positive, 1)):
            direction = np.eye(3)[axis] * sign
            expected = front.center + direction * front.radius(direction)
            np.testing.assert_allclose(calibration.map(samples[step]['p']), expected, atol=1e-12)
            assert calibration.input_fraction == pytest.approx(1.)
    recovered = BoxCalibration.fit(calibration.description()['anchors'], front)
    np.testing.assert_allclose(recovered.basis, calibration.basis)


def test_palm_down_reference_and_relative_wrist_rotation(front):
    samples, basis, quaternion = anchors()
    calibration = BoxCalibration.fit(samples, front)
    reference = Rotation.from_quat(quaternion).as_matrix()
    np.testing.assert_allclose(calibration.map_rotation(reference), PALM_DOWN, atol=1e-12)
    turn = Rotation.from_euler('y', -37, degrees=True).as_matrix()
    measured_turn = basis @ turn @ basis.T
    np.testing.assert_allclose(calibration.map_rotation(measured_turn @ reference), turn @ PALM_DOWN, atol=1e-12)


@pytest.mark.parametrize('invalid, retry', [
    ('insufficient depth', 'near'),
    ('reversed left', 'left'),
    ('palm up', 'center'),
])
def test_unobservable_or_incorrect_anchors_are_rejected(invalid, retry, front):
    samples, basis, quaternion = anchors()
    if invalid == 'insufficient depth':
        samples['near']['p'] = (np.array(samples['center']['p']) - .01 * basis[:, 0]).tolist()
    elif invalid == 'reversed left':
        samples['left'] = samples['right']
    else:
        up = Rotation.from_quat(quaternion) * Rotation.from_euler('y', 180, degrees=True)
        samples['center']['r'] = up.as_quat().tolist()
    with pytest.raises(CalibrationError) as error:
        BoxCalibration.fit(samples, front)
    assert error.value.step == retry


def test_calibration_spans_front_surface_and_bounds_corner_commands(front):
    samples, basis, _ = anchors()
    cal = BoxCalibration.fit(samples, front)
    assert front.lower[0] == 0.
    assert front.upper[0] > 1.0
    assert front.upper[1] > .9 and front.lower[1] < -.9
    assert front.upper[2] > 1.3

    vertices = np.array(front.description['vertices'])
    assert len(front.description['faces']) > 0
    for point in vertices:
        offset = point - front.center
        output_extents = np.where(offset < 0, front.center - front.lower, front.upper - front.center)
        direction = offset / output_extents
        normalized = direction / np.max(np.abs(direction))
        input_extents = np.where(normalized < 0, -cal.input_lower, cal.input_upper)
        command = cal.center + basis @ (normalized * input_extents)
        np.testing.assert_allclose(cal.map(command), point, atol=1e-8)

    target = cal.map(cal.center + basis @ [5., -5., 5.])
    assert target[0] >= 0.
    assert np.all(target <= front.upper) and np.all(target >= front.lower)
    np.testing.assert_allclose(front.limit(target), target)
    assert np.linalg.norm(target - [front.upper[0], front.lower[1], front.upper[2]]) > .1
