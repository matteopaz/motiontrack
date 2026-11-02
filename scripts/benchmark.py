import sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from control import Controller
c=Controller();c.cal.begin([0,0,0]);c.cal.sample([.2,0,0]);c.cal.finish();c.enabled=True
c.target=c.data.site('tcp').xpos.copy()+[0,.04,.02]
times=[]
for i in range(2200):
 c.last_seen=time.monotonic();c.step()
 if i>=200:times.append(c.ms)
print(json.dumps({'samples':len(times),'control_ms_p50':float(np.percentile(times,50)),'control_ms_p95':float(np.percentile(times,95)),'control_ms_p99':float(np.percentile(times,99)),'position_error_m':float(np.linalg.norm(c.target-c.data.site('tcp').xpos)),'scope':'Mink solve + MuJoCo step; excludes camera, inference, transport and rendering'},indent=2))
