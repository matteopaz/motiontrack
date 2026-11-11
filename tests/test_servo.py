import time
import numpy as np
from scipy.spatial.transform import Rotation
from control import Controller
from filtering import PoseFilter

def active():
 c=Controller();c.enabled=True;c.cal.ready=True;return c

def test_position_and_rotation_do_not_starve_each_other():
 c=active();initial=c.data.site('tcp').xpos.copy();c.target=initial+[0,.08,.03]
 c.rotation=Rotation.from_rotvec([.6,0,0]).as_matrix()@c.rotation
 errors=[]
 for _ in range(100):
  c.last_seen=time.monotonic();c.step();errors.append(np.linalg.norm(c.target-c.data.site('tcp').xpos))
 assert errors[-1]<.01
 assert max(errors)<np.linalg.norm(c.target-initial)*1.15
 assert Rotation.from_matrix(c.rotation@c.data.site('tcp').xmat.reshape(3,3).T).magnitude()<.03
 assert np.linalg.norm(c.angular_command)<=2.5+1e-9

def test_gripper_ignores_30hz_openness_noise_inside_the_hysteresis_band():
 # Noise around half-open never crosses either threshold: the jaws hold their
 # state (open) without chatter and stay synchronized.
 c=active();jaw=[];command=[]
 for i in range(600):
  if i%7==0:c.gripper_filter.classify(.5+.06*(-1)**(i//7))  # one camera sample per 7 ticks (~30 Hz)
  c.last_seen=time.monotonic();c.step()
  jaw.append(c.data.qpos[7:9].copy());command.append(c.data.ctrl[7:9].copy())
 jaw=np.array(jaw[-200:]);command=np.array(command[-200:])
 assert not c.gripper_filter.closed
 assert np.max(np.ptp(jaw,axis=0))<.0003
 assert np.max(np.sum(abs(np.diff(command,axis=0)),axis=0))<.001
 assert np.max(abs(jaw[:,0]-jaw[:,1]))<.0001
 assert np.allclose(jaw,.025,atol=.001)

def test_setpoint_step_has_no_derivative_kick_and_state_fk_is_current():
 import mujoco
 c=active();c.target=c.data.site('tcp').xpos.copy()+[0,.08,0]
 c.last_seen=time.monotonic();c.step()
 assert np.allclose(c.pid['d'],0)
 published=c.data.site('tcp').xpos.copy();fresh=mujoco.MjData(c.model);fresh.qpos[:]=c.data.qpos
 mujoco.mj_forward(c.model,fresh)
 assert np.allclose(published,fresh.site('tcp').xpos)

def test_pose_filter_uses_shortest_rotation_and_resets_after_tracking_gap():
 f=PoseFilter();a=Rotation.from_euler('z',179,degrees=True).as_matrix();b=Rotation.from_euler('z',-179,degrees=True).as_matrix()
 f.update([0,0,0],a,1.)
 p,r=f.update([1,0,0],b,1.033)
 assert 0<p[0]<1
 assert Rotation.from_matrix(r@a.T).magnitude()<np.deg2rad(2)
 p,r=f.update([2,0,0],b,2.)
 assert np.allclose(p,[2,0,0]) and np.allclose(r,b)
