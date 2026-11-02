import json
import numpy as np
from control import Controller
from resume import restore

def test_update_preserves_calibration_but_never_reenables_motion(tmp_path):
 c=Controller();path=tmp_path/'resume.json'
 path.write_text(json.dumps({'workspace_signature':c.envelope.description['signature'],'qpos':c.data.qpos.tolist(),'center':[-.6,0,0],'radius':.25}))
 assert restore(c,path)
 assert c.cal.ready and c.cal.radius==.25 and np.allclose(c.cal.center,[-.6,0,0])
 assert not c.enabled and np.allclose(c.data.ctrl[:7],0) and not path.exists()
