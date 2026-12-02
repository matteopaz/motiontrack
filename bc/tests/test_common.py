"""The action encoding and the safe copy. Run: .venv-bc/bin/python -m pytest -q bc/tests -p no:cacheprovider"""
import pathlib
import sys

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import common  # noqa: E402


def poses(count, seed):
    random = np.random.default_rng(seed)
    return random.uniform(-.5, .5, (count, 3)), Rotation.random(count, random_state=seed).as_matrix()


def test_an_action_decodes_to_the_target_it_was_made_from():
    eef_p, eef_r = poses(200, 1)
    random = np.random.default_rng(2)
    target_p = eef_p + random.uniform(-.3, .3, (200, 3))          # up to 30 cm ahead, as in the recordings
    target_r = Rotation.from_rotvec(random.uniform(-1.5, 1.5, (200, 3))).as_matrix() @ eef_r
    closed = random.random(200) < .5
    actions = common.encode(target_p, target_r, eef_p, eef_r, closed)
    assert actions.shape == (200, 7)
    for k in range(200):
        position, rotation, grip = common.decode(actions[k], eef_p[k], eef_r[k])
        assert np.allclose(position, target_p[k], atol=1e-12)
        assert np.allclose(rotation, target_r[k], atol=1e-9)
        assert grip == closed[k]
        # One pose at a time gives the same action as a row of them.
        assert np.allclose(common.encode(target_p[k], target_r[k], eef_p[k], eef_r[k], closed[k]), actions[k])


def test_actions_are_in_robomimics_units():
    eef_p, eef_r = np.zeros(3), np.eye(3)
    quarter = Rotation.from_rotvec([0, 0, .25]).as_matrix()
    action = common.encode([.05, 0, -.1], quarter, eef_p, eef_r, True)
    assert np.allclose(action, [1, 0, -2, 0, 0, .5, 1])           # 5 cm and 0.5 rad are one unit each
    assert common.encode(eef_p, eef_r, eef_p, eef_r, False)[6] == -1


def test_a_policy_gone_wrong_cannot_ask_for_metres():
    position, rotation, grip = common.decode([1e6, -np.inf, np.nan, 0, np.nan, 1, np.inf], np.zeros(3), np.eye(3))
    assert np.allclose(position, [common.MOST * common.STEP_M, -common.MOST * common.STEP_M, 0])
    assert np.isclose(Rotation.from_matrix(rotation).magnitude(), common.STEP_RAD)   # a turn is whatever it says
    assert grip is True


def test_a_recording_is_read_from_a_copy(tmp_path):
    source = tmp_path / 'checkout' / 'recordings' / 'panda' / 'lift.hdf5'
    source.parent.mkdir(parents=True)
    with h5py.File(source, 'w') as file:
        for i in (10, 2, 0):
            file.create_group(f'data/demo_{i}')
    copy = common.snapshot(source, tmp_path / 'out')
    assert copy != source and copy.name == 'source-checkout-lift.hdf5'
    with h5py.File(copy, 'r') as file:
        assert common.runs(file) == ['demo_0', 'demo_2', 'demo_10']   # in the order they were saved
