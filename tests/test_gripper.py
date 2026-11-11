from itertools import product
import time

import mujoco
import numpy as np

from calibration import PALM_DOWN
from control import Controller
from filtering import JAW_SPEED, JAW_TRAVEL


def step_and_check_jaws(controller):
    controller.last_seen = time.monotonic()
    controller.step()
    jaws = controller.data.qpos[7:]
    velocity = controller.data.qvel[7:]
    assert jaws[0] == jaws[1]
    assert 0. <= jaws[0] <= JAW_TRAVEL
    assert velocity[0] == velocity[1]
    assert abs(velocity[0]) <= JAW_SPEED + 1e-12


def test_recorded_gripper_launch_remains_synchronized_during_arm_motion():
    # First enabled goal in recording ce76cc23d8d0458489430843306e201e.
    # With the old soft equality the first tick put the jaws at +9.56/-9.46 mm.
    controller = Controller()
    controller.cal.ready = controller.enabled = True
    controller.target = np.array([.2996770508, -.0600109804, .5900715436])
    controller.rotation = np.array([
        [-.0384385361, .9633594807, .2654448906],
        [.9977401006, .0223506585, .0633651305],
        [.0551105311, .2672806747, -.9620415117],
    ])
    controller.grip = .5505924100
    for _ in range(120):
        step_and_check_jaws(controller)
    assert abs(controller.data.qpos[7] - controller.grip * JAW_TRAVEL) < .001


def test_gripper_opens_and_closes_at_multiple_palm_down_poses():
    controller = Controller()
    controller.cal.ready = controller.enabled = True
    for corner in product((.44, .565), (-.215, .215), (.37, .54)):
        target = np.array(corner)
        posture = controller.wrist_reach.posture(target, PALM_DOWN, controller.data)
        assert posture is not None
        controller.data.qpos[:7] = posture
        controller.data.qvel[:] = 0.
        controller.joint_velocity_command[:] = 0.
        mujoco.mj_forward(controller.model, controller.data)
        controller.target = target
        controller.rotation = PALM_DOWN.copy()
        for grip in (1., 0.):
            controller.grip = grip
            for _ in range(140):
                step_and_check_jaws(controller)
            assert abs(controller.data.qpos[7] - grip * JAW_TRAVEL) < .0004
