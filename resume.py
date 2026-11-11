"""One-shot local continuity for a paused controller during an update.

If .runtime/resume.json exists at server start, restore the arm pose and the
operator's calibration so a server restart does not force recalibration. The
file is consumed (deleted) on success. Motion never resumes automatically:
the operator must click Enable control again.
"""
import json
from pathlib import Path
import numpy as np
import mujoco

def restore(controller,path):
 """Apply a saved {qpos, center, radius, workspace_signature} snapshot. Returns True if applied.

 An incompatible snapshot (robot/envelope changed) or a malformed one is
 renamed aside rather than deleted, so it can be inspected.
 """
 path=Path(path)
 if not path.exists():return False
 data=json.loads(path.read_text())
 if data.get('workspace_signature')!=controller.envelope.description['signature']:
  path.rename(path.with_suffix('.incompatible'));return False
 q=np.asarray(data['qpos'],float);center=np.asarray(data['center'],float);radius=float(data['radius'])
 if q.shape!=(controller.model.nq,) or center.shape!=(3,) or not np.all(np.isfinite(np.r_[q,center,radius])) or radius<.04:
  path.rename(path.with_suffix('.invalid'));return False
 # Robot joints (arm + jaws) are the first 9 qpos and are clipped into their
 # limits. The block's free-joint pose (xyz + quaternion) is restored as-is.
 robot=9
 controller.data.qpos[:robot]=np.clip(q[:robot],controller.model.jnt_range[:robot,0],controller.model.jnt_range[:robot,1])
 controller.data.qpos[robot:]=q[robot:]
 controller.data.qvel[:]=0;controller.data.ctrl[:7]=0
 # Keep the jaws where they are and pick the binary state closest to them,
 # so a held block is not dropped by the restart.
 jaw=float(np.mean(controller.data.qpos[7:9]));controller.data.ctrl[7:9]=jaw
 controller.gripper_filter.position=jaw;controller.gripper_filter.set(jaw<controller.gripper_filter.OPEN_POSITION/2)
 mujoco.mj_forward(controller.model,controller.data)
 # Target = current pose, so enabling control starts with zero error.
 controller.target=controller.data.site('tcp').xpos.copy();controller.previous_tcp=controller.target.copy();controller.raw_target=controller.target.copy()
 controller.rotation=controller.data.site('tcp').xmat.reshape(3,3).copy();controller.raw_rotation=controller.rotation.copy()
 controller.cal.center=center;controller.cal.radius=radius;controller.cal.ready=True
 controller.enabled=False;path.unlink();return True
