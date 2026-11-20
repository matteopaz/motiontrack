import time
import numpy as np
from control import Calibration,Controller

def test_calibration_and_decay():
 c=Calibration();c.begin([0,0,0]);c.sample([.2,0,0]);c.finish()
 assert c.ready
 assert np.allclose(c.map([0,0,0]),c.output_center)
 assert np.allclose(c.map([.1,0,0])-c.output_center,[.14,0,0])
 distances=[np.linalg.norm(c.map([x,0,0])-c.output_center) for x in [.2,.21,.4,2]]
 assert all(a<b for a,b in zip(distances,distances[1:]))
 assert distances[-1]<.303
 assert distances[2]-distances[1]<distances[1] # bounded tail

def test_small_calibration_rejected():
 c=Calibration();c.begin([0,0,0]);c.sample([.001,0,0]);c.finish();assert not c.ready

def test_one_bad_depth_frame_does_not_set_calibration_radius():
 c=Calibration();c.begin([0,0,0])
 for x in [0,.12,.16,1.9,.17,.14]:c.sample([x,0,0])
 c.finish()
 assert c.ready and np.isclose(c.radius,.17)

def test_controller_convergence_and_dropout():
 c=Controller();c.cal.begin([0,0,0]);c.cal.sample([.2,0,0]);c.cal.finish()
 c.enabled=True;c.target=c.data.site('tcp').xpos.copy()+[0,.04,.02]
 initial=np.linalg.norm(c.target-c.data.site('tcp').xpos)
 for _ in range(600):
  c.last_seen=time.monotonic();c.step()
 assert np.linalg.norm(c.target-c.data.site('tcp').xpos)<initial*.4
 assert np.all(c.data.qpos[:7]>=c.model.jnt_range[:7,0])
 assert np.all(c.data.qpos[:7]<=c.model.jnt_range[:7,1])
 held=c.data.qpos.copy();jaw_command=c.data.ctrl[7:].copy();c.last_seen=0;c.target+=.1
 for _ in range(40):c.step()
 assert np.allclose(c.data.ctrl[:7],0)
 assert np.allclose(c.data.ctrl[7:],jaw_command)
 assert np.max(abs(c.data.qpos[:7]-held[:7]))<1e-3
 assert np.all(np.isfinite(c.data.qpos))

def test_api():
 from fastapi.testclient import TestClient
 from server import app
 with TestClient(app) as client:
  assert client.get('/api/health').json()['engine']=='MuJoCo'
  assert len(client.get('/api/model').json()['meshes'])>0
  assert client.get('/').status_code==200
  assert client.get('/hand').status_code==200
  assert set(client.get('/api/model?view=hand').json())=={'control_workspace'}
  with client.websocket_connect('/ws?view=hand',headers={'origin':'http://localhost:8000'}) as hand:
   state=hand.receive_json()
   assert len(state['tcp'])==3 and len(state['tcp_rotation'])==9
   assert 'geoms' not in state and len(state['qpos'])>=9
  with client.websocket_connect('/ws',headers={'origin':'http://localhost:8000'}) as ws:
   ws.send_json({'type':'pose','p':[0,0,0],'r':[0,0,0,1],'grip':1,'clutch':True})
   state=ws.receive_json()
   assert 'geoms' in state
   times=[state['sim_time']]+[ws.receive_json()['sim_time'] for _ in range(5)]
   assert all(b>a for a,b in zip(times,times[1:]))

def test_orientation_and_gripper_commands():
 from scipy.spatial.transform import Rotation
 c=Controller(); c.cal.begin([0,0,0]);c.cal.sample([.2,0,0]);c.cal.finish()
 c.enabled=True;c.target=c.data.site('tcp').xpos.copy()
 c.rotation=Rotation.from_rotvec([0,0,.12]).as_matrix()@c.rotation
 c.grip=1.
 for _ in range(800):
  c.last_seen=time.monotonic();c.step()
 error=Rotation.from_matrix(c.rotation@c.data.site('tcp').xmat.reshape(3,3).T).magnitude()
 assert error<.02
 assert np.allclose(c.data.qpos[7:],.025,atol=.002)
 c.grip=0.
 for _ in range(400):
  c.last_seen=time.monotonic();c.step()
 assert np.allclose(c.data.qpos[7:],0,atol=.002)

def test_pid_telemetry_matches_command_and_clears_on_pause():
 c=Controller();c.cal.begin([0,0,0]);c.cal.sample([.2,0,0]);c.cal.finish()
 c.enabled=True;c.last_seen=time.monotonic()
 c.target=c.data.site('tcp').xpos.copy()+[.01,-.02,.03]
 c.step();s=c.state()
 assert s['control_active']
 assert np.allclose(s['pid']['p'],c.position_gain*np.array([.01,-.02,.03]))
 assert np.allclose(s['pid']['command'],np.clip(np.sum([s['pid'][n] for n in ['p','i','d','f']],axis=0),-.9,.9))
 c.enabled=False;c.step();s=c.state()
 assert not s['control_active']
 assert all(np.allclose(v,0) for v in s['pid'].values())

def test_tool_forward_axis_points_from_gripper_base_along_fingers():
 c=Controller()
 forward=c.data.site('tcp').xpos-c.data.body('gripper').xpos
 forward/=np.linalg.norm(forward)
 assert np.allclose(forward,c.data.site('tcp').xmat.reshape(3,3)[:,2])

def test_observer_disconnect_does_not_pause_the_controlling_page():
 from fastapi.testclient import TestClient
 from server import app
 with TestClient(app) as client:
  with client.websocket_connect('/ws',headers={'origin':'http://localhost:8000'}) as owner:
   for p,clutch in [([0,0,0],True),([.2,0,0],True),([0,0,0],False)]:
    owner.send_json(dict(type='pose',p=p,r=[0,0,0,1],grip=0,clutch=clutch))
   owner.send_json(dict(type='enable',value=True))
   for _ in range(100):
    if owner.receive_json()['enabled']:break
   else:assert False,'controller did not enable'
   with client.websocket_connect('/ws',headers={'origin':'http://localhost:8000'}) as observer:
    assert observer.receive_json()['enabled']
   assert client.get('/api/state').json()['enabled']
   owner.send_json(dict(type='enable',value=False))
   for _ in range(100):
    if not owner.receive_json()['enabled']:break
   assert not client.get('/api/state').json()['enabled']

def test_guided_calibration_retries_then_installs_box_without_enabling():
 from fastapi.testclient import TestClient
 from server import app

 center=np.array([-.55,0.,0.])
 palm_down=[2**-.5,2**-.5,0.,0.]
 offsets={
  'center':[0,0,0], 'left':[0,.16,0], 'right':[0,-.14,0],
  'up':[0,0,.14], 'down':[0,0,-.12], 'near':[-.15,0,0], 'far':[.17,0,0],
 }
 anchors={name:{'p':(center+offset).tolist(),'r':palm_down} for name,offset in offsets.items()}
 with TestClient(app) as client:
  with client.websocket_connect('/ws',headers={'origin':'http://localhost:8000'}) as ws:
   def until(predicate):
    for _ in range(100):
     state=ws.receive_json()
     if predicate(state):
      return state
    raise AssertionError('calibration state did not update')
   ws.send_json({'type':'reset'})
   ws.send_json({'type':'calibration_start'})
   state=until(lambda s:s['calibration_owner'] and s['calibrating'])
   attempt=state['calibration_attempt']
   ws.send_json({'type':'calibration_fit','anchors':{}})
   state=until(lambda s:s['calibration_attempt']>attempt)
   assert state['calibration_error']['step']=='center'
   assert state['calibrating'] and not state['enabled']
   ws.send_json({'type':'calibration_fit','anchors':anchors,'hand':'Right'})
   state=until(lambda s:s['calibrated'] and s['calibration']['mode']=='box')
   assert not state['enabled'] and not state['calibration_owner'] and not state['calibration_error']
   ws.send_json({'type':'enable','value':True})
   pose={'type':'pose','p':center.tolist(),'r':palm_down,'grip':.5,'sent':10.}
   ws.send_json({**pose,'hand':'Left'})
   state=until(lambda s:s['sent']==10.)
   assert not state['tracking'] and not state['enabled']
   ws.send_json({**pose,'hand':'Right','sent':20.})
   state=until(lambda s:s['tracking'])
   assert np.allclose(state['raw_target'], client.get('/api/model?view=hand').json()['control_workspace']['center'])
   ws.send_json({'type':'calibration_start'})
   until(lambda s:s['calibrating'])
   ws.send_json({'type':'calibration_cancel'})
   assert until(lambda s:not s['calibrating'])['calibration']['mode']=='box'
   ws.send_json({'type':'reset'})
   until(lambda s:not s['calibrated'])


def test_manual_gain_maps_relative_motion_and_reanchors_without_a_jump():
    from control import ManualGain
    class Workspace:
        center = np.array([0.5, 0., 0.5])
        def radius(self, direction):
            return 0.4
    workspace = Workspace()
    mapper = ManualGain([0., 0., 0.], np.eye(3), workspace.center, np.eye(3), workspace, 2.)
    np.testing.assert_allclose(mapper.map([.05, 0., 0.]), [.6, 0., .5])
    point = np.array([.05, 0., 0.])
    mapper.output_center = mapper.map(point)
    mapper.center = point.copy()
    mapper.gain = 3.
    np.testing.assert_allclose(mapper.map(point), [.6, 0., .5])
    assert np.linalg.norm(mapper.map([10., 0., 0.]) - workspace.center) <= .38 + 1e-9
