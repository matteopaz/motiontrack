"""Deterministic response and gripper-chatter measurements, no webcam required."""
import sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.spatial.transform import Rotation
from control import Controller

def run(rotation_step=0.,noise=False):
 c=Controller();c.cal.ready=True;c.enabled=True
 initial=c.data.site('tcp').xpos.copy();c.target=initial+[0,.08,.03]
 c.rotation=Rotation.from_rotvec([rotation_step,0,0]).as_matrix()@c.rotation
 errors=[];angles=[];jaws=[];commands=[]
 for i in range(600):
  c.last_seen=time.monotonic()
  c.grip=.5+(.06*(-1)**(i//7) if noise else 0.)
  c.step();errors.append(float(np.linalg.norm(c.target-c.data.site('tcp').xpos)))
  angles.append(Rotation.from_matrix(c.rotation@c.data.site('tcp').xmat.reshape(3,3).T).magnitude())
  jaws.append(c.data.qpos[7:].copy());commands.append(c.data.ctrl[7:].copy())
 threshold=.1*np.linalg.norm(c.target-initial)
 settle=next((i*c.dt for i in range(len(errors)-50) if max(errors[i:i+50])<threshold),None)
 jaws=np.array(jaws);commands=np.array(commands)
 return dict(rotation_step_rad=rotation_step,position_90_percent_settle_s=settle,error_m_at_250ms=errors[49],error_m_at_500ms=errors[99],angle_rad_at_500ms=angles[99],jaw_peak_to_peak_last_second_m=np.ptp(jaws[-200:],axis=0).tolist(),jaw_command_travel_last_second_m=np.sum(abs(np.diff(commands[-200:],axis=0)),axis=0).tolist())
if __name__=='__main__':print(json.dumps({'position_only':run(),'position_plus_rotation':run(.6),'noisy_gripper':run(.6,True)},indent=2))
