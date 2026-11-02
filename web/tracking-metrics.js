/** Delay estimated from raw hand targets at frame time versus actual rendered FK.
 * Reject still/noisy/limit-bound windows instead of displaying misleading latency.
 * Browser-clock frame timestamps exclude prior sensor exposure/camera buffering.
 */
export function estimateLag(inputs,outputs,{windowMs=2500,minMotion=.004,maxOffset=.03}={}){
 if(inputs.length<15||outputs.length<20)return {status:'collecting'};
 const end=outputs.at(-1).t,start=end-windowMs;
 const reference=inputs.filter(p=>p.t>=start-350&&p.t<=end);
 const observed=outputs.filter(p=>p.t>=start&&p.t<=end-100);
 if(observed.length<20||reference.length<15||observed.at(-1).t-observed[0].t<1500)return {status:'collecting'};
 const n=reference[0].v.length;
 const mean=rows=>Array.from({length:n},(_,j)=>rows.reduce((a,p)=>a+p.v[j],0)/rows.length);
 const a=mean(reference),b=mean(observed);
 const rms=Math.sqrt(reference.reduce((s,p)=>s+p.v.reduce((q,x,j)=>q+(x-a[j])**2,0),0)/reference.length);
 const jitter=Math.sqrt(observed.reduce((s,p)=>s+p.v.reduce((q,x,j)=>q+(x-b[j])**2,0),0)/observed.length);
 const offset=Math.hypot(...a.map((x,j)=>x-b[j]));
 if(rms<minMotion)return {status:offset<maxOffset?'hold':'limited',jitter};
 let best={mse:Infinity,lagMs:null};
 for(let lag=-80;lag<=300;lag+=5){
  let index=0,sum=0,count=0;
  for(const p of observed){
   const t=p.t-lag;
   while(index+1<reference.length&&reference[index+1].t<t)index++;
   const x=reference[index],y=reference[index+1];
   if(!x||!y||t<x.t||t>y.t)continue;
   const f=(t-x.t)/(y.t-x.t);
   for(let j=0;j<n;j++)sum+=(p.v[j]-(x.v[j]+f*(y.v[j]-x.v[j])))**2;
   count++;
  }
  if(count>=observed.length*.8&&sum/count<best.mse)best={mse:sum/count,lagMs:lag};
 }
 if(!Number.isFinite(best.mse)||Math.sqrt(best.mse)>rms*.4)return {status:'limited / noisy'};
 return {status:'tracking',lagMs:best.lagMs,residual:Math.sqrt(best.mse),motion:rms};
}
export class TrackingMetrics{
 constructor(){this.inputs=[];this.outputs=[];this.lastInput=0;this.updated=0;this.result=null;}
 input(s){
  if(!s.input_frame_ms||s.input_frame_ms===this.lastInput||!s.raw_target)return;
  this.lastInput=s.input_frame_ms;const r=s.raw_rotation;
  this.inputs.push({t:s.input_frame_ms,v:s.raw_target,rotation:r?[r[2],r[5],r[8],r[1],r[4],r[7]]:null,gripper:[s.grip_raw??0]});
 }
 rendered(t,s){
  if(!s?.control_active){this.inputs=[];this.outputs=[];this.result={position:{status:'paused'},orientation:{status:'paused'},gripper:{status:'paused'}};return this.result;}
  const r=s.tcp_rotation;this.outputs.push({t,v:s.tcp,rotation:r?[r[2],r[5],r[8],r[1],r[4],r[7]]:null,gripper:[((s.qpos?.[7]??0)+(s.qpos?.[8]??0))/.05]});
  this.inputs=this.inputs.filter(p=>p.t>t-5000);this.outputs=this.outputs.filter(p=>p.t>t-5000);
  if(t-this.updated<500)return this.result;
  this.updated=t;
  this.result={position:estimateLag(this.inputs,this.outputs),orientation:estimateLag(this.inputs.filter(p=>p.rotation).map(p=>({t:p.t,v:p.rotation})),this.outputs.filter(p=>p.rotation).map(p=>({t:p.t,v:p.rotation})),{minMotion:.02,maxOffset:.2}),gripper:estimateLag(this.inputs.map(p=>({t:p.t,v:p.gripper})),this.outputs.map(p=>({t:p.t,v:p.gripper})),{minMotion:.03,maxOffset:.08})};
  return this.result;
 }
}
