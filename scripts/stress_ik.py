"""Deterministic large-motion / joint-limit stress test, no camera required.

Every 40 ticks (200 ms) jumps the target to a random point at 98% of the
workspace envelope with a random orientation and grip, then checks that
control stays enabled, state stays finite, and records worst joint-limit
penetration (rad), peak arm command (rad/s) and step timing (ms).
Run directly to write validation/ik-stress.json; also used by
tests/test_ik_recovery.py.
"""
import sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.spatial.transform import Rotation
from control import Controller

def stress(steps=3000):
 """Run `steps` controller ticks (seed 41) and return a metrics dict."""
 c=Controller();c.cal.ready=True;c.enabled=True;rng=np.random.default_rng(41)
 violations=0.;max_velocity=0.;timings=[]
 for i in range(steps):
  if i%40==0:
   d=rng.normal(size=3);d/=np.linalg.norm(d)
   c.target=c.envelope.center+d*c.envelope.radius(d)*.98
   c.rotation=Rotation.random(random_state=rng).as_matrix();c.gripper_filter.classify(float(rng.random()))
  c.last_seen=time.monotonic();c.step()
  if not c.enabled or not np.all(np.isfinite(c.data.qpos)):raise AssertionError('Control stopped or state became non-finite')
  # Positive when a joint is beyond its range (rad); 0 or negative otherwise.
  violations=max(violations,float(np.max(np.maximum(c.model.jnt_range[:7,0]-c.data.qpos[:7],c.data.qpos[:7]-c.model.jnt_range[:7,1]))))
  max_velocity=max(max_velocity,float(np.max(abs(c.data.ctrl[:7]))));timings.append(c.ms)
 return dict(steps=steps,sim_seconds=steps*c.dt,primary_solver_recoveries=c.ik.failures,enabled=c.enabled,max_arm_limit_penetration_rad=violations,max_command_rad_s=max_velocity,step_ms_p95=float(np.percentile(timings,95)),step_ms_p99=float(np.percentile(timings,99)),mujoco_warning_count=sum(int(w.number) for w in c.data.warning))
if __name__=='__main__':
 result=stress();print(json.dumps(result,indent=2));Path('validation/ik-stress.json').write_text(json.dumps(result,indent=2)+'\n')
