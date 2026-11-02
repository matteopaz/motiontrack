"""Summarize live browser frame→rendered-FK lag estimates saved during capture."""
import argparse,json
from pathlib import Path
import numpy as np

def analyze(folder):
 folder=Path(folder);events=[]
 for line in (folder/'events.jsonl').read_text().splitlines():
  try:events.append(json.loads(line))
  except json.JSONDecodeError:continue # A live file can end in an in-progress write.
 rendered=[e for e in events if e['type']=='render']
 report={'session':folder.name,'render_samples':len(rendered),'scope':'Live raw hand frame timestamp to actual rendered FK/jaws, trajectory-matched estimate. Excludes earlier sensor exposure/capture buffering and physical display scanout.'}
 for key in ['position','orientation','gripper']:
  valid=[e['metrics'][key]['lagMs'] for e in rendered if (e.get('metrics') or {}).get(key,{}).get('status')=='tracking']
  report[key]={'valid_samples':len(valid),'p50_ms':float(np.median(valid)) if valid else None,'p95_ms':float(np.percentile(valid,95)) if valid else None}
 hold=[e['metrics']['position']['jitter']*1000 for e in rendered if (e.get('metrics') or {}).get('position',{}).get('status')=='hold']
 report['hold_jitter_rms_mm_p50']=float(np.median(hold)) if hold else None
 ages=[e['browser_ms']-e['command']['sent'] for e in events if e['type']=='input' and e.get('command',{}).get('type')=='pose' and e['command'].get('sent')]
 report['frame_to_command_ms_p50']=float(np.median(ages)) if ages else None
 report['frame_to_command_ms_p95']=float(np.percentile(ages,95)) if ages else None
 (folder/'live-latency.json').write_text(json.dumps(report,indent=2)+'\n')
 return report
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('session',type=Path);args=parser.parse_args()
 print(json.dumps(analyze(args.session),indent=2))
