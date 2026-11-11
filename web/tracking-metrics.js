/** Delay estimated from raw hand targets at frame time versus actual rendered FK.
 * Reject still/noisy/limit-bound windows instead of displaying misleading latency.
 * Browser-clock frame timestamps exclude prior sensor exposure/camera buffering.
 *
 * Pipeline position: app.js feeds every server state to TrackingMetrics.input()
 * and every rendered frame to TrackingMetrics.rendered(); the result drives the
 * HUD "frame→rendered TCP / jaw" values and is saved with render events.
 */

/** Estimate how far `outputs` lags `inputs` by trajectory matching.
 *
 * @param inputs  [{t: ms, v: number[]}] reference samples (raw hand targets at
 *                their camera-frame timestamps), sorted by t
 * @param outputs [{t: ms, v: number[]}] observed samples (rendered TCP/jaw), sorted by t
 * @param windowMs analysis window ending at the latest output (ms)
 * @param minMotion minimum RMS input motion (same units as v, e.g. m) to attempt a fit
 * @param maxOffset during a hold, max input/output mean distance still counted as 'hold'
 * @returns {status:'collecting'|'hold'|'limited'|'limited / noisy'|'tracking', lagMs?, residual?, motion?, jitter?}
 */
export function estimateLag(inputs,outputs,{windowMs=2500,minMotion=.004,maxOffset=.03}={}){
 if(inputs.length<15||outputs.length<20)return {status:'collecting'};
 const end=outputs.at(-1).t,start=end-windowMs;
 // Reference extends 350 ms before the window so shifts up to +300 ms still
 // have input coverage; observed stops 100 ms early so negative shifts
 // (down to -80 ms) do not run past the newest input.
 const reference=inputs.filter(p=>p.t>=start-350&&p.t<=end);
 const observed=outputs.filter(p=>p.t>=start&&p.t<=end-100);
 if(observed.length<20||reference.length<15||observed.at(-1).t-observed[0].t<1500)return {status:'collecting'};
 const n=reference[0].v.length;
 const mean=rows=>Array.from({length:n},(_,j)=>rows.reduce((a,p)=>a+p.v[j],0)/rows.length);
 const a=mean(reference),b=mean(observed);
 // rms: input motion amplitude about its mean. jitter: output spread about its mean.
 const rms=Math.sqrt(reference.reduce((s,p)=>s+p.v.reduce((q,x,j)=>q+(x-a[j])**2,0),0)/reference.length);
 const jitter=Math.sqrt(observed.reduce((s,p)=>s+p.v.reduce((q,x,j)=>q+(x-b[j])**2,0),0)/observed.length);
 const offset=Math.hypot(...a.map((x,j)=>x-b[j]));
 // Too little motion to identify a lag. If the output also sits near the input
 // it is a steady hold (report jitter); otherwise the target is unreachable.
 if(rms<minMotion)return {status:offset<maxOffset?'hold':'limited',jitter};
 // Brute-force lag search: for each candidate lag (-80..300 ms, 5 ms steps),
 // compare each output sample at time t with the input linearly interpolated
 // at t-lag, and keep the lag with the lowest mean squared error.
 let best={mse:Infinity,lagMs:null};
 for(let lag=-80;lag<=300;lag+=5){
  let index=0,sum=0,count=0;
  for(const p of observed){
   const t=p.t-lag;
   // Observed times are sorted, so the bracketing input index only advances.
   while(index+1<reference.length&&reference[index+1].t<t)index++;
   const x=reference[index],y=reference[index+1];
   if(!x||!y||t<x.t||t>y.t)continue;
   const f=(t-x.t)/(y.t-x.t);
   for(let j=0;j<n;j++)sum+=(p.v[j]-(x.v[j]+f*(y.v[j]-x.v[j])))**2;
   count++;
  }
  // Require 80% of outputs to be matched so edge lags cannot win on few samples.
  if(count>=observed.length*.8&&sum/count<best.mse)best={mse:sum/count,lagMs:lag};
 }
 // A residual above 40% of the motion means the output does not follow a
 // shifted copy of the input (saturation, joint limits, noise): no lag shown.
 if(!Number.isFinite(best.mse)||Math.sqrt(best.mse)>rms*.4)return {status:'limited / noisy'};
 return {status:'tracking',lagMs:best.lagMs,residual:Math.sqrt(best.mse),motion:rms};
}

/** Rolling 5 s buffers of input/output samples for position, orientation and
 * gripper, re-estimated at most every 500 ms. */
export class TrackingMetrics{
 constructor(){this.inputs=[];this.outputs=[];this.lastInput=0;this.updated=0;this.result=null;}
 /** Record the raw (pre-filter) target of server state `s` once per camera frame. */
 input(s){
  if(!s.input_frame_ms||s.input_frame_ms===this.lastInput||!s.raw_target)return;
  // Rotation is compared via the tool Z and Y axes (columns 2 and 1 of the
  // row-major 3x3), which avoids quaternion sign ambiguity.
  // Gripper input is the binary jaw command (1 open, 0 closed) that this frame
  // produced, so G lag is command -> rendered jaws. The 1-frame confirmation
  // inside the classifier is not included (scripts/tracking_benchmark.py
  // measures the full gesture -> jaw time).
  this.lastInput=s.input_frame_ms;const r=s.raw_rotation;
  this.inputs.push({t:s.input_frame_ms,v:s.raw_target,rotation:r?[r[2],r[5],r[8],r[1],r[4],r[7]]:null,gripper:[s.grip_filtered??(s.grip_closed?0:1)]});
 }
 /** Record the state rendered at frame time `t` (ms) and return the latest estimates. */
 rendered(t,s){
  if(!s?.control_active){this.inputs=[];this.outputs=[];this.result={position:{status:'paused'},orientation:{status:'paused'},gripper:{status:'paused'}};return this.result;}
  // Gripper output: summed jaw joint positions over 0.05 m total travel, i.e.
  // normalized opening in [0, 1] comparable to the binary command.
  const r=s.tcp_rotation;this.outputs.push({t,v:s.tcp,rotation:r?[r[2],r[5],r[8],r[1],r[4],r[7]]:null,gripper:[((s.qpos?.[7]??0)+(s.qpos?.[8]??0))/.05]});
  this.inputs=this.inputs.filter(p=>p.t>t-5000);this.outputs=this.outputs.filter(p=>p.t>t-5000);
  if(t-this.updated<500)return this.result;
  this.updated=t;
  // Orientation (unit axis components) and gripper (fraction) use larger motion/offset thresholds than position (m).
  this.result={position:estimateLag(this.inputs,this.outputs),orientation:estimateLag(this.inputs.filter(p=>p.rotation).map(p=>({t:p.t,v:p.rotation})),this.outputs.filter(p=>p.rotation).map(p=>({t:p.t,v:p.rotation})),{minMotion:.02,maxOffset:.2}),gripper:estimateLag(this.inputs.map(p=>({t:p.t,v:p.gripper})),this.outputs.map(p=>({t:p.t,v:p.gripper})),{minMotion:.03,maxOffset:.08})};
  return this.result;
 }
}
