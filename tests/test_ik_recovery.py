import json,time
from pathlib import Path
import numpy as np
import mujoco
import mink
from control import Controller
from ik import ArmBounds

def active():
 c=Controller();c.cal.ready=True;c.enabled=True;c.last_seen=time.monotonic();return c

def test_actual_recorded_joint_limit_crash_recovers_without_disabling():
 snapshot=json.loads((Path(__file__).parents[1]/'validation/qp-failure.json').read_text())
 c=active();c.data.qpos[:]=snapshot['qpos'];c.data.qvel[:]=snapshot['qvel']
 mujoco.mj_forward(c.model,c.data);c.previous_tcp=c.data.site('tcp').xpos.copy()
 c.target=np.array(snapshot['target']);c.rotation=np.array(snapshot['rotation']).reshape(3,3)
 for _ in range(200):c.last_seen=time.monotonic();c.step()
 assert c.enabled and c.error is None and np.all(np.isfinite(c.data.qpos))
 assert c.data.qpos[5]<c.model.jnt_range[5,1]
 assert c.ik.failures==0

def test_bounds_remain_feasible_even_after_soft_joint_limit_overshoot():
 c=Controller();bounds=ArmBounds(c.model)
 for displacement in [0.,.001,.01,.1,1.]:
  for sign in [-1,1]:
   q=c.data.qpos.copy();q[:7]=(c.model.jnt_range[:7,0]-displacement if sign<0 else c.model.jnt_range[:7,1]+displacement)
   low,high=bounds.velocities(q,c.dt)
   assert np.all(low<=high) and np.all(low>=-1.5) and np.all(high<=1.5)
   assert np.all(low>0) if sign<0 else np.all(high<0)

def test_braking_bounds_override_a_stale_outward_acceleration_command():
 c=active();c.data.qpos[5]=c.model.jnt_range[5,1]-.005
 mujoco.mj_forward(c.model,c.data);c.target=c.data.site('tcp').xpos.copy();c.rotation=c.data.site('tcp').xmat.reshape(3,3).copy();c.previous_tcp=c.target.copy()
 c.joint_velocity_command[5]=1.5;c.step()
 assert c.data.ctrl[5]<0 and c.enabled

def test_passive_gripper_excursions_do_not_make_arm_ik_infeasible():
 c=active();c.data.qpos[7:]=[-.05,.08]
 mujoco.mj_forward(c.model,c.data);c.config.update(c.data.qpos)
 c.task.set_twist(c.data,np.zeros(3),np.zeros(3),0.,c.dt)
 velocity=c.ik.solve(c.config,c.task,c.dt)
 assert np.all(np.isfinite(velocity)) and c.ik.status=='QP'

def test_primary_solver_failure_uses_bounded_fallback_and_keeps_control(monkeypatch):
 c=active();c.target+=np.array([0,.08,.02])
 def fail(*args,**kwargs):raise mink.NoSolutionFound('injected failure')
 monkeypatch.setattr(mink,'solve_ik',fail)
 c.step()
 assert c.enabled and c.error is None
 assert c.ik.status=='bounded fallback' and c.ik.failures==1
 low,high=c.ik.bounds.velocities(c.config.q,c.dt)
 assert np.all(c.data.ctrl[:7]>=low-1e-8) and np.all(c.data.ctrl[:7]<=high+1e-8)

def test_double_numerical_failure_holds_and_retries_next_tick(monkeypatch):
 import ik
 c=active();c.target+=np.array([0,.08,.02]);c.joint_velocity_command[:]=.8
 def qp_fail(*a,**kw):raise mink.NoSolutionFound('injected failure')
 def fallback_fail(*a,**kw):raise ValueError('injected fallback failure')
 with monkeypatch.context() as patch:
  patch.setattr(mink,'solve_ik',qp_fail);patch.setattr(ik,'lsq_linear',fallback_fail)
  c.step()
  assert c.enabled and c.ik.status=='bounded hold / retry'
  assert np.allclose(c.data.ctrl[:7],0)
 c.last_seen=time.monotonic();c.step()
 assert c.enabled and c.ik.status=='QP' and c.error is None

def test_large_random_target_changes_keep_control_and_joint_limits():
 from scripts.stress_ik import stress
 report=stress(1000)
 assert report['enabled'] and report['max_arm_limit_penetration_rad']<.005
 assert report['max_command_rad_s']<=1.5+1e-8 and report['mujoco_warning_count']==0

def test_exact_straight_arm_recovers_axial_motion():
 c=active();c.data.qpos[:]=0.
 mujoco.mj_forward(c.model,c.data)
 c.target=np.array([0.,0.,1.26]);c.rotation=np.eye(3)
 for _ in range(350):
  c.last_seen=time.monotonic();c.step()
  assert np.max(np.abs(c.data.ctrl[:7]))<=1.5
 assert np.linalg.norm(c.data.site('tcp').xpos-c.target)<.003
 assert c.task.sigma_min>c.task.singular_threshold
 assert c.ik.failures==0

def test_wrist_projection_preserves_reachable_position_and_has_exact_posture():
 from scipy.spatial.transform import Rotation
 c=Controller();data=c.data
 position=np.array([.34,0.,.59])
 rotation=Rotation.from_euler('y',55,degrees=True).as_matrix()
 p,r,correction=c.wrist_reach.project(position,rotation,data.site('tcp').xpos,data.site('tcp').xmat.reshape(3,3))
 assert np.allclose(p,position) and correction>.1
 wrist=np.linalg.norm(p-c.wrist_reach.tool*r[:,2]-c.wrist_reach.shoulder)
 assert np.isclose(wrist,c.wrist_reach.inner)
 posture=c.wrist_reach.posture(p,r,data)
 assert posture is not None
 data.qpos[:7]=posture
 mujoco.mj_forward(c.model,data)
 assert np.allclose(data.site('tcp').xpos,p,atol=1e-8)
 assert np.allclose(data.site('tcp').xmat.reshape(3,3),r,atol=1e-8)

def test_recorded_pose_stall_can_leave_the_wrong_branch():
 from scipy.spatial.transform import Rotation
 c=active()
 # Arm pose and requested tool pose near 02:19 of recording 7675e987.
 c.data.qpos[:7]=[1.033502,-.956106,2.018259,-2.0644,-1.554882,2.06364,-.722273]
 c.target=np.array([.330415,.006925,.584913])
 c.rotation=Rotation.from_matrix(np.array([
  [-.101942,.980713,.166765],[-.908343,-.160118,.386361],[.405611,-.112093,.907146],
 ])).as_matrix()
 mujoco.mj_forward(c.model,c.data)
 for _ in range(1400):
  c.last_seen=time.monotonic();c.step()
 assert np.linalg.norm(c.data.site('tcp').xpos-c.target)<.008
 assert Rotation.from_matrix(c.goal_rotation @ c.data.site('tcp').xmat.reshape(3,3).T).magnitude()<.05
 assert c.ik.failures==0
