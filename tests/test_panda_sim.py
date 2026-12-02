"""Run with `npm run test:panda` (needs `.venv-panda`); skipped in the main env."""
import numpy as np
import pytest

pytest.importorskip('robosuite')
import json
import panda_sim
from panda_sim import BLOCKS, PALM_DOWN, TASKS, PandaSim, pose_action, rotation_vector

HAND_PALM_DOWN = [np.sqrt(.5), np.sqrt(.5), 0, 0]  # xyzw, same constant as web/stereo-hand-control.js


@pytest.fixture(scope='module')
def sim():
    # robosuite's own start pose (gripper over the middle of the table), which the geometry below assumes.
    return PandaSim(tucked=False)


def run(sim, steps):
    for _ in range(steps):
        sim.step()


def move(sim, goal, hand, grip_open, steps):
    """Bring the target to goal over the given steps, as a hand would, then it is there."""
    start = sim.target_p.copy()
    for k in range(steps):
        sim.set_target(start + (np.asarray(goal) - start) * min(1, 2 * (k + 1) / steps), hand, grip_open)
        sim.step()


def test_pose_action_is_exact_inside_one_step_and_saturates_beyond():
    eye = np.eye(3)
    action = pose_action([.01, -.02, 0], eye, np.zeros(3), eye, closed=False)
    np.testing.assert_allclose(action, [.2, -.4, 0, 0, 0, 0, -1], atol=1e-9)
    far = pose_action([1, 0, 0], eye, np.zeros(3), eye, closed=True)
    np.testing.assert_allclose(far, [1, 0, 0, 0, 0, 0, 1], atol=1e-9)


def test_rotation_vector_takes_the_short_way():
    turn = np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]])
    np.testing.assert_allclose(rotation_vector(turn), [0, 0, np.pi / 2], atol=1e-9)
    np.testing.assert_allclose(rotation_vector(turn.T), [0, 0, -np.pi / 2], atol=1e-9)


def test_palm_down_constant_matches_the_browser_quaternion():
    np.testing.assert_allclose(panda_sim.quat_matrix([0, np.sqrt(.5), np.sqrt(.5), 0]), PALM_DOWN, atol=1e-9)


def test_palm_down_hand_points_the_gripper_straight_down(sim):
    sim.reset()
    sim.set_target(sim.home_p, HAND_PALM_DOWN, True)
    # The reset pose leans a few degrees; palm-down is the nearest truly vertical gripper.
    np.testing.assert_allclose(sim.target_r[:, 2], [0, 0, -1], atol=1e-9)
    assert np.linalg.norm(rotation_vector(sim.target_r @ sim.home_r.T)) < .2
    run(sim, 40)
    position, rotation = sim.eef()
    assert np.linalg.norm(position - sim.home_p) < .004
    assert np.linalg.norm(rotation_vector(rotation @ sim.target_r.T)) < .02


def test_gripper_follows_a_target_along_each_world_axis(sim):
    for axis in range(3):
        sim.reset()
        goal = sim.home_p.copy()
        goal[axis] += .10
        sim.set_target(goal, HAND_PALM_DOWN, True)
        run(sim, 40)
        position, _ = sim.eef()
        assert np.linalg.norm(position - goal) < .01, (axis, position - goal)


def test_hand_yaw_turns_the_gripper_about_vertical(sim):
    sim.reset()
    yaw = panda_sim.quat_matrix([np.cos(.3), 0, 0, np.sin(.3)])  # 0.6 rad about world Z
    hand = yaw @ PALM_DOWN
    quat = np.empty(4)
    panda_sim.mujoco.mju_mat2Quat(quat, hand.ravel())
    sim.set_target(sim.home_p, HAND_PALM_DOWN, True)
    run(sim, 40)
    _, straight = sim.eef()
    joints = np.asarray(sim.env.robots[0]._ref_joint_pos_indexes)
    before = sim.data.qpos[joints].copy()
    sim.set_target(sim.home_p, [*quat[1:], quat[0]], True)
    run(sim, 60)
    _, rotation = sim.eef()
    np.testing.assert_allclose(rotation_vector(rotation @ straight.T), [0, 0, .6], atol=.03)
    # The turn is made by the last joint, which spins the gripper; the rest of the arm stays put.
    moved = sim.data.qpos[joints] - before
    assert abs(abs(moved[6]) - .6) < .05 and np.abs(moved[:6]).max() < .03


def test_targets_are_kept_over_the_table(sim):
    sim.reset()
    sim.set_target([5, -5, 0], HAND_PALM_DOWN, True)
    limits = sim.limits()
    wrist = lambda: sim.target_p + sim.target_r @ sim.wrist_local - sim.shoulder
    lean = lambda: np.degrees(np.arccos(-sim.target_r[2, 2]))
    # The box's far corner is beyond the arm: the target is pulled in to the reach.
    assert sim.target_p[0] < limits['x'][1] and sim.target_p[1] > limits['y'][0]
    assert np.linalg.norm(wrist()) <= sim.reach_radius + 1e-9
    np.testing.assert_allclose(sim.target_r[:, 2], [0, 0, -1], atol=1e-9)  # no tipping at the far edge
    assert abs(sim.target_p[2] - limits['z'][0]) < 1e-9 and limits['z'][0] > sim.table_z
    # Close to the base it tips back toward the base and the wrist keeps its distance from the shoulder.
    sim.set_target([-5, 0, 5], HAND_PALM_DOWN, True)
    assert abs(sim.target_p[2] - limits['z'][1]) < 1e-9 and sim.target_r[0, 2] < 0
    assert np.linalg.norm(wrist()[:2]) >= panda_sim.REACH_INNER - 1e-9
    assert np.linalg.norm(wrist()) <= sim.reach_radius + 1e-9
    # Well inside the reach nothing is changed.
    sim.set_target(sim.home_p, HAND_PALM_DOWN, True)
    np.testing.assert_allclose(sim.target_p, sim.home_p, atol=1e-9)
    np.testing.assert_allclose(sim.target_r[:, 2], [0, 0, -1], atol=1e-9)
    assert not sim.set_target([np.nan, 0, 0], HAND_PALM_DOWN, True)
    assert not sim.set_target([0, 0, 1], [0, 0, 0, 0], True)


def test_hold_stops_following(sim):
    sim.reset()
    sim.set_target(sim.home_p + [0, .2, 0], HAND_PALM_DOWN, True)
    sim.hold()
    run(sim, 20)
    position, _ = sim.eef()
    assert np.linalg.norm(position - sim.home_p) < .01


@pytest.mark.parametrize('index', range(len(BLOCKS)))
def test_every_block_can_be_picked_up(sim, index):
    sim.reset()
    body = sim.env.block_body_ids[index]
    start = sim.data.xpos[body].copy()
    assert abs(start[2] - (sim.table_z + BLOCKS[index][2][2] / 2)) < .004
    above = start + [0, 0, .10]
    for goal, grip_open, steps in [(above, True, 50), (start, True, 40), (start, False, 15), (above, False, 50)]:
        move(sim, goal, HAND_PALM_DOWN, grip_open, steps)
    assert sim.data.xpos[body][2] - start[2] > .07, BLOCKS[index][0]


def test_description_and_state_are_json_and_consistent(sim):
    sim.reset()
    model = sim.description()
    json.dumps(model)
    assert len(model['poses']) == 7 * len(model['geoms'])
    assert set(model['blocks'].values()) == {name for name, *_ in BLOCKS}
    assert {geom['mesh'] for geom in model['geoms'] if geom['type'] == 7} == set(model['meshes'])
    last = max(model['meshes'].values(), key=lambda entry: entry['face'])
    # Offsets count 12-byte units: three float32 per vertex, three uint32 per face.
    assert len(sim.mesh_bytes()) == 12 * (last['face'] + last['faces'])
    epoch = model['epoch']
    sim.reset()
    assert sim.state()['epoch'] == epoch + 1


def test_server_streams_model_then_follows_poses_and_rejects_other_origins():
    from fastapi.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect
    import panda_server
    # The test client runs the app off the main thread, where macOS cannot create a render context.
    panda_server.sim.images = False
    with TestClient(panda_server.app) as client:
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect('/ws', headers={'origin': 'http://evil.example'}):
                pass
        with client.websocket_connect('/ws', headers={'origin': 'http://127.0.0.1:8000'}) as ws:
            model = ws.receive_json()
            assert model['type'] == 'model' and model['task'] == 'Blocks'
            assert len(ws.receive_bytes()) > 1000
            goal = [model['home']['p'][0], model['home']['p'][1] + .08, model['home']['p'][2]]
            # A pose from a previous episode is ignored.
            ws.send_json({'type': 'pose', 'epoch': model['epoch'] - 1, 'p': goal, 'q': HAND_PALM_DOWN, 'open': True})
            state = ws.receive_json()
            for _ in range(30):
                ws.send_json({'type': 'pose', 'epoch': model['epoch'], 'p': goal, 'q': HAND_PALM_DOWN, 'open': False})
                state = ws.receive_json()
            assert state['following'] and state['closed']
            assert abs(state['eef']['p'][1] - goal[1]) < .02
            ws.send_json({'type': 'reset'})
            while state['epoch'] == model['epoch']:
                state = ws.receive_json()
            assert not state['following'] and abs(state['eef']['p'][1] - model['home']['p'][1]) < .005
            # Changing task sends a new model for the new scene.
            ws.send_json({'type': 'task', 'name': 'Lift'})
            while state.get('type') != 'model':
                state = ws.receive_json()
            assert state['task'] == 'Lift' and state['scored'] and state['model_id'] != model['model_id']
            assert len(ws.receive_bytes()) > 1000
            ws.send_json({'type': 'task', 'name': 'Blocks'})


def object_position(sim, name):
    return sim.data.xpos[sim.env.sim.model.body_name2id(name)].copy()


def test_tasks_cover_robomimic_single_arm_benchmarks():
    assert set(TASKS) == {'Blocks', 'Lift', 'Can', 'Square', 'ToolHang'}


@pytest.mark.parametrize('controller', ['ours', 'robomimic'])
@pytest.mark.parametrize('task', ['Can', 'Square', 'ToolHang'])
def test_each_task_loads_follows_and_reports(task, controller):
    sim = PandaSim(task, controller=controller)
    state = sim.state()
    assert state['controller'] == controller and sim.rate == (50 if controller == 'ours' else 20)
    assert state['task'] == task and state['scored'] and not state['success'] and state['elapsed'] == 0
    json.dumps(sim.description())
    goal = sim.home_p + [.05, .05, .05]
    sim.set_target(goal, HAND_PALM_DOWN, True)
    run(sim, 40)
    assert np.linalg.norm(sim.eef()[0] - goal) < .01
    assert abs(sim.state()['elapsed'] - 40 / sim.rate) < .06 and not sim.state()['success']
    sim.env.close()


def test_lift_succeeds_with_the_teleop_action_mapping_and_stops_the_clock():
    sim = PandaSim('Lift')
    for _ in range(3):  # start pose and cube placement are randomized per episode
        cube = object_position(sim, sim.env.cube.root_body)
        above = cube + [0, 0, .10]
        for goal, grip_open, steps in [(above, True, 50), (cube, True, 40), (cube, False, 15), (above, False, 50)]:
            move(sim, goal, HAND_PALM_DOWN, grip_open, steps)
        state = sim.state()
        assert state['success'] and 0 < state['elapsed'] < 155 / 20
        run(sim, 20)
        assert sim.state()['elapsed'] == state['elapsed']
        model = sim.model_id
        sim.reset()
        assert sim.model_id == model and not sim.state()['success'] and sim.state()['elapsed'] == 0
    sim.env.close()


def test_can_succeeds_when_carried_to_its_bin():
    sim = PandaSim('Can')
    can = object_position(sim, sim.env.objects[sim.env.object_id].root_body)
    bin_xy = sim.env.target_bin_placements[sim.env.object_id][:2]
    grasp = can + [0, 0, .01]
    high = can + [0, 0, .25]
    over = np.r_[bin_xy, high[2]]
    # The bin is at the edge of the reach limit for a vertical gripper; tipping it 15 degrees forward gets there.
    tipped = panda_sim.quat_matrix([np.cos(np.radians(-7.5)), 0, np.sin(np.radians(-7.5)), 0]) @ PALM_DOWN
    quat = np.empty(4)
    panda_sim.mujoco.mju_mat2Quat(quat, tipped.ravel())
    tipped = [*quat[1:], quat[0]]
    for goal, hand, grip_open, steps in [
            (high, HAND_PALM_DOWN, True, 50), (grasp, HAND_PALM_DOWN, True, 50), (grasp, HAND_PALM_DOWN, False, 15),
            (high, HAND_PALM_DOWN, False, 50), (over, tipped, False, 100), (over, tipped, True, 30)]:
        move(sim, goal, hand, grip_open, steps)
    assert sim.state()['success'], (object_position(sim, sim.env.objects[sim.env.object_id].root_body), bin_xy)
    sim.env.close()


def test_paired_start_restores_the_demo_state_and_survives_reset(tmp_path):
    demos = pytest.importorskip('demos')
    if 'ph' not in demos.available('Lift'):
        pytest.skip('robomimic datasets not downloaded')
    sim = PandaSim('Lift', images=False, recordings=tmp_path)
    assert not sim.pair('ph', 10 ** 6) and not sim.pair('nope', 0)
    assert sim.pair('ph', 7)
    first = demos.load('Lift', 'ph', 7)['states'][0]
    assert np.array_equal(sim.env.sim.get_state().flatten(), first)
    sim.reset()
    assert np.array_equal(sim.env.sim.get_state().flatten(), first)
    assert sim.state()['demo'] == dict(dataset='ph', index=7, seconds=demos.load('Lift', 'ph', 7)['seconds'])
    assert sim.pair(None) and sim.state()['demo'] is None


def test_demo_replays_to_success_from_its_paired_start(tmp_path):
    demos = pytest.importorskip('demos')
    if 'ph' not in demos.available('Lift'):
        pytest.skip('robomimic datasets not downloaded')
    sim = PandaSim('Lift', images=False, recordings=tmp_path)
    for index in (0, 99, 199):
        assert sim.pair('ph', index)
        success = False
        for action in demos.load('Lift', 'ph', index)['actions']:
            sim.env.step(action)
            success = success or sim.env._check_success()
        assert success


def test_runs_are_only_written_by_save_run(tmp_path):
    h5py = pytest.importorskip('h5py')
    sim = PandaSim('Lift', recordings=tmp_path)
    assert sim.save_run() is None  # nothing commanded yet
    position, _ = sim.eef()
    sim.set_target(position + [0, 0, .05], [2 ** -.5, 2 ** -.5, 0, 0], True)
    for _ in range(10):
        sim.step()
    sim.reset()
    assert not list(tmp_path.iterdir())  # an unsaved run leaves no trace
    sim.set_target(sim.eef()[0] + [0, 0, .05], [2 ** -.5, 2 ** -.5, 0, 0], True)
    for _ in range(12):
        sim.step()
    assert sim.save_run('mouse') == 'demo_0' and sim.save_run('mouse') is None
    assert sim.state()['run'] == dict(steps=12, saved=True, count=1)
    with h5py.File(tmp_path / 'lift.hdf5') as file:
        demo = file['data/demo_0']
        assert demo['actions'].shape == (12, 7) and demo['states'].shape[0] == 12
        assert demo['obs/object'].shape == (12, 10)
        assert not [key for key in demo['obs'] if 'image' in key]  # state only
        assert not demo.attrs['success'] and demo.attrs['source'] == 'mouse'
        # Under our controller the saved action is the target pose itself.
        assert demo.attrs['controller'] == 'ours' and demo.attrs['control_hz'] == 50
        np.testing.assert_allclose(demo['actions'][-1, :3], sim.target_p)
        assert 'env_args' in file['data'].attrs
    assert PandaSim('Lift', images=False, recordings=tmp_path).state()['run']['count'] == 1


def test_gripper_tilt_is_capped(sim):
    sim.reset()
    for degrees, axis in [(90, [0, 1, 0]), (-90, [0, 1, 0]), (60, [1, 0, 0]), (180, [0, 1, 0])]:
        half = np.radians(degrees) / 2
        hand = panda_sim.quat_matrix([np.cos(half), *(np.sin(half) * np.array(axis))]) @ PALM_DOWN
        quat = np.empty(4)
        panda_sim.mujoco.mju_mat2Quat(quat, hand.ravel())
        sim.set_target(sim.home_p, [*quat[1:], quat[0]], True)
        lean = np.degrees(np.arccos(-sim.target_r[2, 2]))
        assert abs(lean - min(abs(degrees), np.degrees(sim.max_tilt))) < 1e-3
        if abs(degrees) < 180:  # it leans toward the side the hand asked for
            asked = (hand @ sim.hand_to_grip)[:2, 2]
            assert np.dot(asked, sim.target_r[:2, 2]) > 0
    half = np.radians(20) / 2  # inside the cap nothing changes
    hand = panda_sim.quat_matrix([np.cos(half), 0, np.sin(half), 0]) @ PALM_DOWN
    panda_sim.mujoco.mju_mat2Quat(quat, hand.ravel())
    sim.set_target(sim.home_p, [*quat[1:], quat[0]], True)
    np.testing.assert_allclose(sim.target_r, hand @ sim.hand_to_grip, atol=1e-9)


def test_benchmark_tasks_start_from_robosuites_pose_and_do_not_move_on_enable():
    sim = PandaSim('Square')
    arm = sim.env.robots[0]._ref_joint_pos_indexes
    # robosuite's own start joints, with its start-pose noise (0.02 rad a joint) on top.
    assert sim.env.robot_configs[0]['initial_qpos'] is None
    assert np.abs(sim.data.qpos[arm] - sim.env.robots[0].init_qpos).max() < .12
    middle = sim.home_p.copy()
    sim.set_target(sim.home_p, HAND_PALM_DOWN, True)
    run(sim, 50)
    assert np.linalg.norm(sim.eef()[0] - sim.home_p) < .02
    # The tucked start is still there for a task marked with it (as bc/common.py match_start does for runs
    # recorded from it): lower and further back.
    sim.spec = {**sim.spec, 'tucked': True}
    sim.reset()
    assert np.abs(sim.data.qpos[arm] - panda_sim.START_QPOS).max() < .12
    assert sim.home_p[0] < middle[0] - .08 and sim.home_p[2] < middle[2] - .05
    sim.set_target(sim.home_p, HAND_PALM_DOWN, True)
    run(sim, 50)
    assert np.linalg.norm(sim.eef()[0] - sim.home_p) < .02  # the reach limit near the base may nudge it out
    sim.env.close()


def test_blocks_keeps_the_tucked_start_and_the_switch_turns_it_off(sim):
    assert TASKS['Blocks']['tucked'] and not any(spec.get('tucked') for name, spec in TASKS.items() if name != 'Blocks')
    tucked = PandaSim()
    arm = tucked.env.robots[0]._ref_joint_pos_indexes
    np.testing.assert_allclose(tucked.data.qpos[arm], panda_sim.START_QPOS, atol=1e-9)
    sim.reset()  # the module's Blocks simulator was built with tucked=False
    np.testing.assert_allclose(sim.data.qpos[arm], sim.env.robots[0].init_qpos, atol=1e-9)
    tucked.env.close()
