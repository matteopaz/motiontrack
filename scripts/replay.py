"""Offline inspection + optional command replay of a locally recorded session."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

def analyze(folder,simulate=False):
 folder=Path(folder);meta=json.loads((folder/'metadata.json').read_text())
 events=[json.loads(line) for line in (folder/'events.jsonl').read_text().splitlines()]
 events.sort(key=lambda e:e.get('browser_ms',0))
 tracking=[e for e in events if e['type']=='tracking']
 robot=[e for e in events if e['type']=='robot']
 errors=[np.linalg.norm(np.array(e['state']['target'])-e['state']['tcp']) for e in robot]
 summary=dict(session=meta['session'],video=str(folder/meta['video']),video_bytes=(folder/meta['video']).stat().st_size if (folder/meta['video']).exists() else 0,closed=meta['closed'],tracking_frames=len(tracking),hand_detected_frames=sum(bool(e.get('landmarks')) for e in tracking),robot_samples=len(robot),input_commands=sum(e['type']=='input' for e in events),inference_ms_p50=float(np.median([e['inference_ms'] for e in tracking])) if tracking else None,position_error_m_p95=float(np.percentile(errors,95)) if errors else None)
 if simulate:
  from control import Controller
  from calibration import BoxCalibration
  c=Controller();initial=meta['details'].get('initial_state',{})
  for name in ['qpos','qvel','ctrl']:
   if name in initial:getattr(c.data,name)[:]=initial[name]
  if 'target' in initial:c.target=np.array(initial['target'])
  if 'rotation' in initial:c.rotation=np.array(initial['rotation']).reshape(3,3)
  calibration=meta['details'].get('calibration',{})
  if calibration.get('mode')=='box':
   c.cal=BoxCalibration.fit(calibration['anchors'], c.front_workspace)
   c.calibration_hand=calibration.get('hand')
  elif calibration.get('center') is not None:
   c.cal.center=np.array(calibration['center']);c.cal.radius=calibration['radius'];c.cal.ready=calibration['ready'];c.cal.active=calibration['active']
  import mujoco
  mujoco.mj_forward(c.model,c.data)
  # Advance the recorded number of physics steps rather than assuming the
  # event loop achieved exactly 200 Hz. State samples carry MuJoCo sim_time.
  last_pose_ms=-1e9;output=[];base=events[0]['browser_ms'] if events else 0
  sim_origin=initial.get('sim_time',0)
  for e in events:
   elapsed=e.get('browser_ms',base)-base
   if e['type']=='input':
    cmd=e['command'];kind=cmd['type']
    if kind=='pose':
     accepted=c.pose(cmd['p'],cmd['r'],cmd['grip'],cmd.get('clutch',False),sample_time=cmd.get('sent',0)/1000 or None,hand=cmd.get('hand'))
     last_pose_ms=elapsed if accepted else -1e9
    elif kind=='enable':c.enabled=bool(cmd['value']) and c.cal.ready and not c.calibrating
    elif kind=='calibration_start':
     c.start_guided_calibration()
     last_pose_ms=-1e9
    elif kind=='calibration_cancel':
     c.cancel_guided_calibration()
     last_pose_ms=-1e9
    elif kind=='calibration_fit':
     c.fit_guided_calibration(cmd.get('anchors'),cmd.get('hand'))
    elif kind=='release':
     if c.cal.active:c.cal.finish()
    elif kind=='tracking_lost':last_pose_ms=-1e9
    elif kind=='reset':
     c.reset_calibration()
     last_pose_ms=-1e9
   if e['type']=='robot':
    expected=max(0,e['state'].get('sim_time',sim_origin+elapsed/1000)-sim_origin)
    while c.data.time+c.dt/2<expected:
     c.last_seen=time.monotonic()-(elapsed-last_pose_ms)/1000;c.step()
    output.append(dict(browser_ms=e['browser_ms'],target=c.target.tolist(),tcp=c.data.site('tcp').xpos.tolist(),recorded_tcp=e['state']['tcp'],qpos=c.data.qpos.tolist(),solver_status=c.ik.status,solver_recoveries=c.ik.failures,enabled=c.enabled))
  (folder/'replay.json').write_text(json.dumps(output))
  summary['solver_recoveries']=c.ik.failures
  summary['replay']=str(folder/'replay.json');summary['replay_note']='Re-simulation with current code; inspect original raw landmarks/events to compare mapping fixes.'
 (folder/'report.json').write_text(json.dumps(summary,indent=2)+'\n')
 return summary

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('session',type=Path);parser.add_argument('--simulate',action='store_true');args=parser.parse_args()
 print(json.dumps(analyze(args.session,args.simulate),indent=2))
