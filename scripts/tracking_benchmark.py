"""Hand-sample → actual FK/render delay; camera/inference/display delays are modeled.

No claim of physical sensor-to-display latency: the real sensor's exposure and
capture buffering are not observable here. Values include explicit 30 Hz capture,
29 ms processing/transport (measured live p95 plus transport allowance), and 21.7 ms state publication/render allowance.
"""
import json,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.spatial.transform import Rotation
from control import Controller,Calibration

def run(kind='sine',frequency=1.,amplitude=.02,noise=.0,seconds=8.,rotation_amplitude=0.,rotation_noise=0.,gripper_amplitude=0.):
 c=Controller();c.cal=Calibration();c.cal.output_center=c.data.site('tcp').xpos.copy();c.cal.begin([0,0,0]);c.cal.sample([.2,0,0]);c.cal.finish();c.enabled=True
 origin=c.data.site('tcp').xpos.copy();orientation=c.rotation.copy();gain=.28/.2
 rng=np.random.default_rng(32);rotation_rng=np.random.default_rng(33);pending=[];next_capture=0.;ts=[];tcp=[];desired=[];rotation_actual=[];raw=[];jaws=[];grip=.5
 for i in range(int(seconds/c.dt)):
  t=i*c.dt
  if t+1e-8>=next_capture:
   capture=next_capture;next_capture+=1/30
   offset=amplitude*np.sin(2*np.pi*frequency*capture) if kind=='sine' else amplitude if kind=='step' and capture>=1 else 0.
   p=np.array([0,offset/gain,0])+rng.normal(0,noise/gain,3)
   rot=rotation_amplitude*np.sin(2*np.pi*frequency*capture)
   r=Rotation.from_rotvec(np.array([rot,0,0])+rotation_rng.normal(0,rotation_noise,3)).as_matrix()@orientation
   grip=.5+gripper_amplitude*np.sin(2*np.pi*frequency*capture)
   # Binary gripper test: open palm, fist at t=1 s, open palm again at t=2.5 s.
   if kind=='grip_step':grip=0. if 1<=capture<2.5 else 1.
   pending.append((capture+.029,capture,p,Rotation.from_matrix(r).as_quat(),grip))
  while pending and pending[0][0]<=t+1e-8:
   _,stamp,p,r,g=pending.pop(0);c.pose(p,r,g,False,sample_time=stamp+1.);raw.append(p*gain)
  c.last_seen=time.monotonic();c.step()
  ts.append(t+.0217);tcp.append(c.data.site('tcp').xpos.copy()-origin)
  desired.append(amplitude*np.sin(2*np.pi*frequency*t) if kind=='sine' else amplitude if kind=='step' and t>=1 else 0.)
  rotation_actual.append(Rotation.from_matrix(c.data.site('tcp').xmat.reshape(3,3)@orientation.T).as_rotvec());jaws.append(float(np.mean(c.data.qpos[7:9])/.025-.5))
 ts=np.array(ts);tcp=np.array(tcp);steady=ts>2.
 result={'frequency_hz':frequency,'amplitude_m':amplitude,'noise_rms_per_axis_m':noise}
 if kind=='sine' and amplitude>0:
  lags=np.arange(-.100,.401,.001)
  mse=[np.mean((tcp[steady,1]-amplitude*np.sin(2*np.pi*frequency*(ts[steady]-lag)))**2) for lag in lags]
  lag=float(lags[np.argmin(mse)])
  result.update(tracking_delay_ms=1000*lag,amplitude_ratio=float(np.std(tcp[steady,1])/(amplitude/np.sqrt(2))),delay_aligned_error_rms_m=float(np.sqrt(min(mse))))
 elif kind=='hold':
  result.update(tcp_jitter_rms_m=float(np.sqrt(np.mean(np.sum((tcp[steady]-tcp[steady].mean(0))**2,axis=1)))),raw_jitter_rms_m=float(np.sqrt(np.mean(np.sum((np.array(raw)-np.mean(raw,axis=0))**2,axis=1)))))
 elif kind=='step':
  times=ts-1.;errors=abs(tcp[:,1]-amplitude)
  settle=next((times[j] for j in range(len(ts)-50) if times[j]>0 and max(errors[j:j+50])<amplitude*.1),None)
  result['step_90_percent_rendered_settle_ms']=1000*settle if settle is not None else None
 elif kind=='grip_step':
  # From capture of the first fist / open-palm frame to rendered jaws at 90%
  # of their travel. Includes the 1-frame confirmation, modeled processing
  # and render delay, setpoint rate limit and jaw servo response.
  jaw=np.array(jaws)+.5  # 1 = open, 0 = closed
  closed=next((ts[j] for j in range(len(ts)) if ts[j]>1 and jaw[j]<=.1),None)
  opened=next((ts[j] for j in range(len(ts)) if ts[j]>2.5 and jaw[j]>=.9),None)
  result.update(gripper_close_ms=1000*(closed-1) if closed is not None else None,gripper_open_ms=1000*(opened-2.5) if opened is not None else None)
 if rotation_amplitude or gripper_amplitude:
  values=np.array(rotation_actual)[:,0] if rotation_amplitude else np.array(jaws)
  amp=rotation_amplitude or gripper_amplitude;lags=np.arange(-.100,.401,.001)
  scores=[np.mean((values[steady]-amp*np.sin(2*np.pi*frequency*(ts[steady]-lag)))**2) for lag in lags]
  result['rotation_delay_ms' if rotation_amplitude else 'gripper_delay_ms']=float(lags[np.argmin(scores)]*1000)
  result['motion_amplitude_ratio']=float(np.std(values[steady])/(amp/np.sqrt(2)))
 if kind=='hold':result['rotation_jitter_rms_rad']=float(np.sqrt(np.mean(np.sum((np.array(rotation_actual)[steady]-np.mean(np.array(rotation_actual)[steady],axis=0))**2,axis=1))))
 return result

def benchmark():
 return dict(scope='Modeled 30 Hz hand capture, 29 ms processing/transport (measured live p95 plus transport allowance), actual MuJoCo TCP, 21.7 ms publication/render allowance; not a physical webcam latency measurement',sine=[run(frequency=f) for f in [.5,1.,1.5]],orientation=[run(amplitude=0,frequency=f,rotation_amplitude=.15) for f in [.5,1.]],gripper=run(kind='grip_step',amplitude=0,seconds=4.),hold=run(kind='hold',amplitude=0,noise=.002,rotation_noise=np.deg2rad(.5)),small_step=run(kind='step',amplitude=.01),large_step=run(kind='step',amplitude=.08))
if __name__=='__main__':print(json.dumps(benchmark(),indent=2))
