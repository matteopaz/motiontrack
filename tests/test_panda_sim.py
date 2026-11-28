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
    return PandaSim()


def run(sim, steps):
    for _ in range(steps):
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


def test_palm_down_hand_holds_the_reset_pose(sim):
    sim.reset()
    sim.set_target(sim.home_p, HAND_PALM_DOWN, True)
    np.testing.assert_allclose(sim.target_r, sim.home_r, atol=1e-9)
    run(sim, 20)
    position, rotation = sim.eef()
    assert np.linalg.norm(position - sim.home_p) < .004
    assert np.linalg.norm(rotation_vector(rotation @ sim.home_r.T)) < .02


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
    sim.set_target(sim.home_p, [*quat[1:], quat[0]], True)
    run(sim, 40)
    _, rotation = sim.eef()
    np.testing.assert_allclose(rotation_vector(rotation @ sim.home_r.T), [0, 0, .6], atol=.03)


def test_targets_are_kept_over_the_table(sim):
    sim.reset()
    sim.set_target([5, -5, 0], HAND_PALM_DOWN, True)
    limits = sim.limits()
    assert sim.target_p[0] == limits['x'][1] and sim.target_p[1] == limits['y'][0]
    assert sim.target_p[2] == limits['z'][0] > sim.table_z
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
        sim.set_target(goal, HAND_PALM_DOWN, grip_open)
        run(sim, steps)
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


@pytest.mark.parametrize('task', ['Can', 'Square', 'ToolHang'])
def test_each_task_loads_follows_and_reports(task):
    sim = PandaSim(task)
    state = sim.state()
    assert state['task'] == task and state['scored'] and not state['success'] and state['elapsed'] == 0
    json.dumps(sim.description())
    goal = sim.home_p + [.05, .05, .05]
    sim.set_target(goal, HAND_PALM_DOWN, True)
    run(sim, 40)
    assert np.linalg.norm(sim.eef()[0] - goal) < .01
    assert abs(sim.state()['elapsed'] - 2.) < .06 and not sim.state()['success']
    sim.env.close()


def test_lift_succeeds_with_the_teleop_action_mapping_and_stops_the_clock():
    sim = PandaSim('Lift')
    for _ in range(3):  # start pose and cube placement are randomized per episode
        cube = object_position(sim, sim.env.cube.root_body)
        above = cube + [0, 0, .10]
        for goal, grip_open, steps in [(above, True, 50), (cube, True, 40), (cube, False, 15), (above, False, 50)]:
            sim.set_target(goal, HAND_PALM_DOWN, grip_open)
            run(sim, steps)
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
    for goal, grip_open, steps in [(high, True, 50), (grasp, True, 50), (grasp, False, 15), (high, False, 50),
                                   (over, False, 100), (over, True, 30)]:
        sim.set_target(goal, HAND_PALM_DOWN, grip_open)
        run(sim, steps)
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
        assert demo['obs/agentview_image'].shape == (12, 84, 84, 3)
        assert demo['obs/robot0_eye_in_hand_image'].shape == (12, 84, 84, 3)
        assert not demo.attrs['success'] and demo.attrs['source'] == 'mouse'
        assert 'env_args' in file['data'].attrs
    assert PandaSim('Lift', images=False, recordings=tmp_path).state()['run']['count'] == 1
