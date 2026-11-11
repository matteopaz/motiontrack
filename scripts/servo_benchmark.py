"""Deterministic response and gripper-chatter measurements, no webcam required.

Runs the real controller for 600 ticks (3 s at 5 ms) after an 8 cm/3 cm
position step, optionally with a rotation step and a noisy grip command,
and prints settling time (s), errors (m, rad) and jaw motion statistics (m).
"""
import sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.spatial.transform import Rotation
from control import Controller

def run(rotation_step=0.,noise=False):
 """Step response for a position step plus an optional rotation step (rad about
 x). With noise=True the grip input alternates +-0.06 every 7 ticks to measure
 jaw chatter. Returns a dict of metrics."""
 c=Controller();c.cal.ready=True;c.enabled=True
 initial=c.data.site('tcp').xpos.copy();c.target=initial+[0,.08,.03]
 c.rotation=Rotation.from_rotvec([rotation_step,0,0]).as_matrix()@c.rotation
 errors=[];angles=[];jaws=[];commands=[]
 for i in range(600):
  c.last_seen=time.monotonic()
  # Square-wave grip noise (period 14 ticks) around half open.
  c.gripper_filter.classify(.5+(.06*(-1)**(i//7) if noise else 0.))
  c.step();errors.append(float(np.linalg.norm(c.target-c.data.site('tcp').xpos)))
  # Residual angle (rad) between commanded and actual TCP rotation.
  angles.append(Rotation.from_matrix(c.rotation@c.data.site('tcp').xmat.reshape(3,3).T).magnitude())
  jaws.append(c.data.qpos[7:9].copy());commands.append(c.data.ctrl[7:9].copy())
 # 90% settling: first time the error stays under 10% of the step for 50 ticks (250 ms).
 threshold=.1*np.linalg.norm(c.target-initial)
 settle=next((i*c.dt for i in range(len(errors)-50) if max(errors[i:i+50])<threshold),None)
 jaws=np.array(jaws);commands=np.array(commands)
 # Indices 49/99 are 250/500 ms; [-200:] is the last second.
 return dict(rotation_step_rad=rotation_step,position_90_percent_settle_s=settle,error_m_at_250ms=errors[49],error_m_at_500ms=errors[99],angle_rad_at_500ms=angles[99],jaw_peak_to_peak_last_second_m=np.ptp(jaws[-200:],axis=0).tolist(),jaw_command_travel_last_second_m=np.sum(abs(np.diff(commands[-200:],axis=0)),axis=0).tolist())
if __name__=='__main__':print(json.dumps({'position_only':run(),'position_plus_rotation':run(.6),'noisy_gripper':run(.6,True)},indent=2))
