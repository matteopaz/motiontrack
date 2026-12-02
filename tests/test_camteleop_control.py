"""cam-teleop's controller (camteleop_control.py) on the harness's Panda, through PandaSim."""
import numpy as np
import pytest

pytest.importorskip('robosuite')
from scipy.spatial.transform import Rotation

from camteleop_control import MAX_ACCEL, MAX_SPEED, CamTeleopController
from panda_sim import TABLE_CLEARANCE, PandaSim


@pytest.fixture(scope='module')
def sim():
    return PandaSim('Square', controller='camteleop')


def quat(matrix):
    return Rotation.from_matrix(matrix).as_quat()  # xyzw, as the page sends it


def follow(sim, position, rotation, seconds, feed=None, open_=True):
    errors, speeds = [], []
    for _ in range(round(seconds * sim.rate)):
        assert sim.set_target(position, quat(rotation), open_, feed)
        sim.step()
        at, turned = sim.eef()
        errors.append((np.linalg.norm(sim.target_p - at),
                       np.degrees(np.linalg.norm(Rotation.from_matrix(sim.target_r @ turned.T).as_rotvec()))))
        speeds.append(np.abs(sim.data.qvel[sim.ours.dofs]))
    return np.array(errors), np.array(speeds)


def test_it_is_the_harness_controller_when_chosen(sim):
    assert sim.controller == 'camteleop' and isinstance(sim.ours, CamTeleopController)
    assert sim.state()['controller'] == 'camteleop' and sim.state()['recentering'] is False
    # 100 Hz control on 2 ms physics.
    assert sim.ours.every == 5


@pytest.mark.parametrize('move, turn', [
    ([.10, 0, 0], np.eye(3)),
    ([0, .15, .06], np.eye(3)),
    ([0, 0, 0], Rotation.from_euler('z', 60, degrees=True).as_matrix()),
    ([0, 0, .05], Rotation.from_euler('y', 30, degrees=True).as_matrix()),
])
def test_reaches_settle_within_a_second_inside_the_joint_limits(sim, move, turn):
    sim.reset()
    errors, speeds = follow(sim, sim.home_p + move, turn @ sim.home_r, 1.5)
    settled = next(i for i in range(len(errors)) if np.all(errors[i:, 0] < .002) and np.all(errors[i:, 1] < 1))
    assert settled / sim.rate < 1.
    joints = sim.data.qpos[sim.ours.qpos]
    assert np.all(joints >= sim.ours.lower - 1e-3) and np.all(joints <= sim.ours.upper + 1e-3)
    # The joint speed ceiling (1.9 rad/s), with a little room for the servo's own overshoot.
    assert speeds.max() < 1.9 * 1.1 and np.all(speeds.max(axis=0) < MAX_SPEED)


def test_an_unreachable_target_is_approached_without_leaving_the_joint_limits(sim):
    sim.reset()
    follow(sim, sim.home_p + [1.5, .8, .6], Rotation.from_euler('x', 100, degrees=True).as_matrix() @ sim.home_r, 3.)
    joints = sim.data.qpos[sim.ours.qpos]
    assert np.all(joints >= sim.ours.lower - 1e-3) and np.all(joints <= sim.ours.upper + 1e-3)
    assert np.all(np.isfinite(sim.data.qpos))


def test_the_fingertips_are_kept_off_the_table(sim):
    sim.reset()
    follow(sim, [0., 0., sim.table_z - .10], sim.home_r, 2.)
    lowest = min(sim.data.geom_xpos[g][2] - np.abs(sim.data.geom_xmat[g].reshape(3, 3)[2] * sim.model.geom_size[g]).sum()
                 for g in sim.pads)
    assert sim.target_p[2] > sim.table_z
    assert lowest > sim.table_z - .002  # asked to stop TABLE_CLEARANCE above; contact and servo error allow a little
    assert TABLE_CLEARANCE == .002


def test_hand_velocity_is_fed_forward_and_expires(sim):
    sim.reset()
    target = sim.home_p + [.02, 0, 0]
    assert sim.set_target(target, quat(sim.home_r), True, dict(linear=[.3, 0, 0], angular=[0, 0, 0], ms=40))
    assert sim.ours.feedforward is not None and np.allclose(sim.ours.feedforward[0], [.3, 0, 0])
    for _ in range(4):  # 80 ms of sim time without a new velocity
        sim.step()
    assert sim.ours.feedforward is None
    # A malformed velocity is ignored, not fatal.
    assert sim.set_target(target, quat(sim.home_r), True, dict(linear=[1, 2], angular=[0, 0, 0], ms=40))
    assert sim.ours.feedforward is None


def test_hold_brakes_and_recenter_returns_to_the_start_joints(sim):
    sim.reset()
    start = sim.data.qpos[sim.ours.qpos].copy()
    follow(sim, sim.home_p + [.12, .1, .08], Rotation.from_euler('z', 40, degrees=True).as_matrix() @ sim.home_r, 1.)
    sim.hold()
    for _ in range(sim.rate):
        sim.step()
    assert np.abs(sim.data.qvel[sim.ours.dofs]).max() < .01
    held = sim.data.qpos[sim.ours.qpos].copy()
    for _ in range(sim.rate):
        sim.step()
    assert np.abs(sim.data.qpos[sim.ours.qpos] - held).max() < .002  # it stays where it stopped
    assert sim.recenter() and sim.recentering
    assert not sim.set_target(sim.home_p, quat(sim.home_r), True)  # the hand is ignored until the arm is back
    ticks = 0
    while sim.recentering:
        sim.step()
        ticks += 1
        assert ticks < 5 * sim.rate
    assert np.abs(sim.data.qpos[sim.ours.qpos] - start).max() < .01
    assert not sim.following


def test_the_controller_can_be_switched_and_blocks_runs_it_too(sim):
    other = PandaSim('Blocks', controller='camteleop')
    assert other.controller == 'camteleop'
    assert other.use_controller('ours') and other.controller == 'ours' and not other.recenter()
    assert other.use_controller('camteleop') and isinstance(other.ours, CamTeleopController)
    assert not other.use_controller('nonsense')
    assert other.use_controller(None) and other.controller == 'camteleop'  # None: the process's default


def test_a_block_can_be_picked_up(sim):
    blocks = PandaSim('Blocks', controller='camteleop')
    env = blocks.env
    body = blocks.model.body(env.blocks[0].root_body)
    at = blocks.data.xpos[body.id].copy()
    down = blocks.home_r
    follow(blocks, at + [0, 0, .12], down, 1.5)
    follow(blocks, at + [0, 0, .0], down, 1.5)
    follow(blocks, at + [0, 0, .0], down, .8, open_=False)
    follow(blocks, at + [0, 0, .15], down, 1.5, open_=False)
    assert blocks.data.xpos[body.id][2] > at[2] + .08
