"""One-shot local continuity for a paused controller during an update."""
import json
from pathlib import Path
import numpy as np
import mujoco

def restore(controller,path):
 path=Path(path)
 if not path.exists():return False
 data=json.loads(path.read_text())
 if data.get('workspace_signature')!=controller.envelope.description['signature']:
  path.rename(path.with_suffix('.incompatible'));return False
 q=np.asarray(data['qpos'],float);center=np.asarray(data['center'],float);radius=float(data['radius'])
 if q.shape!=(controller.model.nq,) or center.shape!=(3,) or not np.all(np.isfinite(np.r_[q,center,radius])) or radius<.04:
  path.rename(path.with_suffix('.invalid'));return False
 controller.data.qpos[:]=np.clip(q,controller.model.jnt_range[:,0],controller.model.jnt_range[:,1])
 controller.data.qvel[:]=0;controller.data.ctrl[:7]=0
 jaw=float(np.mean(controller.data.qpos[7:]));controller.data.ctrl[7:]=jaw
 controller.gripper_filter.position=jaw
 controller.gripper_filter.smoothed=controller.gripper_filter.intermediate=controller.gripper_filter.previous_raw=jaw/.025
 mujoco.mj_forward(controller.model,controller.data)
 controller.target=controller.data.site('tcp').xpos.copy();controller.raw_target=controller.target.copy()
 controller.rotation=controller.data.site('tcp').xmat.reshape(3,3).copy();controller.raw_rotation=controller.rotation.copy()
 controller.goal=controller.target.copy();controller.goal_rotation=controller.rotation.copy()
 controller.cal.center=center;controller.cal.radius=radius;controller.cal.ready=True
 controller.enabled=False;path.unlink();return True
