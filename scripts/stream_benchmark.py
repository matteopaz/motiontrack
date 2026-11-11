"""Exercise the running loopback command/state path without a camera.

Requires `npm start` (server on 127.0.0.1:8000). Calibrates and enables
control over the websocket, streams synthetic pose commands at ~200 Hz and
measures state broadcast rate (Hz) and command->acknowledging-state latency
(ms, from the echoed `sent` stamp). Disables control at the end.
"""
import asyncio,json,time
import numpy as np
import websockets
async def main():
 async with websockets.connect('ws://127.0.0.1:8000/ws',origin='http://127.0.0.1:8000') as ws:
  async def send(p,clutch):
   await ws.send(json.dumps(dict(type='pose',p=p,r=[0,1,0,0],grip=.5,clutch=clutch,sent=time.perf_counter()*1000)))
  # Clutch (Space held) at origin, sweep 0.2 m, release: a minimal calibration.
  await send([0,0,0],True);await send([.2,0,0],True);await send([0,0,0],False)
  await ws.send(json.dumps(dict(type='enable',value=True)))
  async def producer():
   for _ in range(240):await send([0,0,0],False);await asyncio.sleep(.005)
  task=asyncio.create_task(producer());latencies=[];seen=0;count=0;start=time.perf_counter()
  while time.perf_counter()-start<1.:
   s=json.loads(await ws.recv());count+=1
   # Count only the first state that echoes each new command's `sent` stamp.
   if s['sent']!=seen and s['sent']:
    seen=s['sent'];latencies.append(time.perf_counter()*1000-seen)
  duration=time.perf_counter()-start
  await task
  await ws.send(json.dumps(dict(type='enable',value=False)))
  print(json.dumps(dict(state_hz=count/duration,ack_ms_p50=float(np.percentile(latencies,50)),ack_ms_p95=float(np.percentile(latencies,95)),samples=len(latencies),scope='synthetic pose send to state receipt; no camera, inference or rendering'),indent=2))
asyncio.run(main())
