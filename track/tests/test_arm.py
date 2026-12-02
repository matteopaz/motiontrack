"""The arm controller in the simulator. Run with `npm run test:arm` (needs `.venv-panda`)."""
import logging
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('robosuite')
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent.parent)]
logging.disable(logging.WARNING)  # robosuite's notices about controllers this robot does not have
import sim as server  # noqa: E402


@pytest.fixture
def sim():
    server.sim.reset()
    return server.sim


def quat(rotation):
    return Rotation.from_matrix(rotation).as_quat()


def off(rotation, target):
    """Degrees between two orientations."""
    return np.degrees(np.linalg.norm(Rotation.from_matrix(target @ rotation.T).as_rotvec()))


def run(sim, seconds, position, rotation, opening=1., watch=None):
    for _ in range(round(seconds * sim.rate)):
        sim.set_target(position, quat(rotation), opening)
        sim.step()
        if watch:
            watch()


def joints(sim):
    return sim.data.qpos[sim.ours.qpos].copy()


def spun(rotation, degrees):
    """The gripper orientation turned about its own axis."""
    return rotation @ Rotation.from_euler('z', degrees, degrees=True).as_matrix()


def leaning(degrees, heading, spin=0.):
    """A gripper leaning `degrees` from straight down toward `heading` (degrees from the world's x), then spun."""
    down = np.array([[0., 1, 0], [1, 0, 0], [0, 0, -1]])
    axis = Rotation.from_euler('z', heading, degrees=True).apply([0., -1, 0])
    return spun(Rotation.from_rotvec(np.radians(degrees) * axis).as_matrix() @ down, spin)


def test_follows_position_steps_without_overshoot(sim):
    start, rotation = sim.eef()
    for step in ([.05, 0, 0], [0, .1, 0], [0, 0, .1], [.12, -.12, .05]):
        sim.reset()
        start, rotation = sim.eef()
        goal, past = start + step, []
        way = np.asarray(step) / np.linalg.norm(step)
        run(sim, 1., goal, rotation, watch=lambda: past.append((sim.eef()[0] - goal) @ way))
        assert np.linalg.norm(sim.eef()[0] - goal) < .002
        assert max(past) < .005


def test_a_spin_is_the_last_joints_job(sim):
    start, rotation = sim.eef()
    before, drift = joints(sim), []
    target = spun(rotation, 90)
    run(sim, 1.2, start, target, watch=lambda: drift.append(np.linalg.norm(sim.eef()[0] - start)))
    moved = np.degrees(joints(sim) - before)
    assert off(sim.eef()[1], target) < 2
    assert abs(abs(moved[6]) - 90) < 3
    assert np.abs(moved[:6]).max() < 5
    assert max(drift) < .003


def test_a_spin_past_the_stop_does_not_wind_the_arm_up(sim):
    start, rotation = sim.eef()
    before, arm = joints(sim), sim.ours
    room = np.degrees(arm.upper[6] - before[6])  # the last joint's travel one way; about 121 degrees at the start pose
    asked = room + 40
    run(sim, 2.5, start, spun(rotation, asked))
    # It stops at the last joint's stop; the other joints have not twisted round to finish the turn.
    assert np.abs(np.degrees(joints(sim) - before)[:6]).max() < 15
    assert abs(off(sim.eef()[1], spun(rotation, asked)) - 40) < 8
    assert np.linalg.norm(sim.eef()[0] - start) < .003
    run(sim, 2., start, rotation)
    assert off(sim.eef()[1], rotation) < 1
    assert np.abs(np.degrees(joints(sim) - before)).max() < 5


def test_position_comes_before_orientation(sim):
    start, _ = sim.eef()
    # Leaning 55 degrees away from the base is more than the wrist can do here: the grip point stays put anyway.
    target = leaning(55, 0)
    run(sim, 2., start, target)
    assert np.linalg.norm(sim.eef()[0] - start) < .005
    assert off(sim.eef()[1], target) < 40


def test_wild_targets_leave_the_arm_as_it_started(sim):
    start, rotation = sim.eef()
    before, arm = joints(sim), sim.ours
    random = np.random.default_rng(3)
    worst = [0.]

    def within_limits():
        q = joints(sim)
        worst[0] = max(worst[0], (arm.lower - q).max(), (q - arm.upper).max())

    for _ in range(60):
        position = start + random.uniform([-.1, -.15, -.08], [.1, .15, .08])
        target = leaning(random.uniform(0, 55), random.uniform(0, 360), random.uniform(-170, 170))
        run(sim, random.uniform(.2, .5), position, target, watch=within_limits)
    run(sim, 3., start, rotation, watch=within_limits)
    assert worst[0] < .02  # rad past a joint limit, at most
    assert np.linalg.norm(sim.eef()[0] - start) < .002
    assert off(sim.eef()[1], rotation) < 1
    assert np.abs(np.degrees(joints(sim) - before)).max() < 15


def test_stops_when_told_to_hold(sim):
    start, rotation = sim.eef()
    run(sim, .2, start + [.15, .1, .05], rotation)
    sim.hold()
    for _ in range(round(.5 * sim.rate)):
        sim.step()
    assert np.abs(sim.data.qvel[sim.ours.dofs]).max() < .02


def test_the_grip_point_stays_above_the_table(sim):
    start, rotation = sim.eef()
    lowest = []
    run(sim, 1.5, [start[0], start[1], sim.table_z - .1], rotation, watch=lambda: lowest.append(sim.eef()[0][2]))
    assert min(lowest) > sim.table_z


def test_the_jaws_open_as_far_as_asked(sim):
    start, rotation = sim.eef()
    widths = {}
    for opening in (1., .5, 0.):
        run(sim, 1., start, rotation, opening)
        widths[opening] = sim.state()['opening']
    assert widths[1.] > .07 and abs(widths[.5] - .04) < .01 and widths[0.] < .005
    assert sim.state()['closed'] is True


def test_the_lead_on_a_moving_target_uses_the_times_it_is_given(sim):
    start, rotation = sim.eef()
    # A target moving at 0.2 m/s, sampled 30 times a second, handed over much faster than real time.
    for k in range(30):
        sim.set_target(start + [.2 * k / 30, 0, 0], quat(rotation), 1., stamp=10 + k / 30)
    assert abs(sim.target_velocity[0] - .2) < .02
    # Two poses 1 ms apart are a hiccup in delivery, not a speed of metres a second.
    sim.set_target(start + [.2 * 29 / 30 + .01, 0, 0], quat(rotation), 1., stamp=10 + 29 / 30 + .001)
    assert abs(sim.target_velocity[0] - .2) < .02
