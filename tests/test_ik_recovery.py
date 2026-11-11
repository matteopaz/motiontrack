"""ik.ArmBounds / ik.RobustIK feasibility and numerical-recovery tests."""
import json,time
from pathlib import Path
import numpy as np
import mujoco
import mink
from control import Controller
from ik import ArmBounds

def active():
 """Calibrated, enabled controller with fresh tracking."""
 c=Controller();c.cal.ready=True;c.enabled=True;c.last_seen=time.monotonic();return c

def test_actual_recorded_joint_limit_crash_recovers_without_disabling():
 # Guards: a real recorded QP-failure state (validation/qp-failure.json) recovers with the primary QP and stays enabled.
 snapshot=json.loads((Path(__file__).parents[1]/'validation/qp-failure.json').read_text())
 c=active();c.data.qpos[:9]=snapshot['qpos'];c.data.qvel[:9]=snapshot['qvel']  # snapshot predates the block DOFs
 mujoco.mj_forward(c.model,c.data);c.previous_tcp=c.data.site('tcp').xpos.copy()
 c.target=np.array(snapshot['target']);c.rotation=np.array(snapshot['rotation']).reshape(3,3)
 for _ in range(200):c.last_seen=time.monotonic();c.step()
 assert c.enabled and c.error is None and np.all(np.isfinite(c.data.qpos))
 assert c.data.qpos[5]<c.model.jnt_range[5,1]
 assert c.ik.failures==0

def test_bounds_remain_feasible_even_after_soft_joint_limit_overshoot():
 # Guards: past any stop, the velocity box is non-empty, within 1.5 rad/s, and forces inward motion.
 c=Controller();bounds=ArmBounds(c.model)
 for displacement in [0.,.001,.01,.1,1.]:
  for sign in [-1,1]:
   q=c.data.qpos.copy();q[:7]=(c.model.jnt_range[:7,0]-displacement if sign<0 else c.model.jnt_range[:7,1]+displacement)
   low,high=bounds.velocities(q,c.dt)
   assert np.all(low<=high) and np.all(low>=-1.5) and np.all(high<=1.5)
   assert np.all(low>0) if sign<0 else np.all(high<0)

def test_braking_bounds_override_a_stale_outward_acceleration_command():
 # Guards: limit braking beats the acceleration ramp, reversing an outward command 5 mm from a stop.
 c=active();c.data.qpos[5]=c.model.jnt_range[5,1]-.005
 mujoco.mj_forward(c.model,c.data);c.target=c.data.site('tcp').xpos.copy();c.rotation=c.data.site('tcp').xmat.reshape(3,3).copy();c.previous_tcp=c.target.copy()
 c.joint_velocity_command[5]=1.5;c.step()
 assert c.data.ctrl[5]<0 and c.enabled

def test_passive_gripper_excursions_do_not_make_arm_ik_infeasible():
 # Guards: out-of-range gripper DOFs (not in ArmBounds) do not make the arm QP fail.
 c=active();c.data.qpos[7:9]=[-.05,.08]
 mujoco.mj_forward(c.model,c.data);c.config.update(c.data.qpos)
 c.task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(c.data.site('tcp').xmat.reshape(3,3)),c.data.site('tcp').xpos.copy()))
 velocity=c.ik.solve(c.config,c.task,c.dt)
 assert np.all(np.isfinite(velocity)) and c.ik.status=='QP'

def test_primary_solver_failure_uses_bounded_fallback_and_keeps_control(monkeypatch):
 # Guards: a DAQP failure falls back to bounded least squares whose output respects the bounds.
 c=active();c.target+=np.array([0,.08,.02])
 def fail(*args,**kwargs):raise mink.NoSolutionFound('injected failure')
 monkeypatch.setattr(mink,'solve_ik',fail)
 c.step()
 assert c.enabled and c.error is None
 assert c.ik.status=='bounded fallback' and c.ik.failures==1
 low,high=c.ik.bounds.velocities(c.config.q,c.dt)
 assert np.all(c.data.ctrl[:7]>=low-1e-8) and np.all(c.data.ctrl[:7]<=high+1e-8)

def test_double_numerical_failure_holds_and_retries_next_tick(monkeypatch):
 # Guards: if both solvers fail, the arm holds (zero command, no stale velocity) and the next tick retries the QP.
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
 # Guards: random envelope-edge jumps keep control enabled, joints within 5 mrad, commands <= 1.5 rad/s, no MuJoCo warnings.
 from scripts.stress_ik import stress
 report=stress(1000)
 assert report['enabled'] and report['max_arm_limit_penetration_rad']<.005
 assert report['max_command_rad_s']<=1.5+1e-8 and report['mujoco_warning_count']==0
