/** Video + replayable tracking/control telemetry, saved only to the local server. */
export class DebugRecording{
 constructor(status,onFailure){this.status=status;this.onFailure=onFailure;this.session=null;this.events=[];this.pending=Promise.resolve();this.failed=false;this.stopping=false;this.lastState=0;this.lastRender=0;}
 async post(path,body,raw=false){
  let error;
  for(let attempt=0;attempt<3;attempt++){
   try{const r=await fetch(path,{method:'POST',headers:raw?{'Content-Type':'application/octet-stream'}:{'Content-Type':'application/json'},body:raw?body:JSON.stringify(body),signal:AbortSignal.timeout(10000)});if(!r.ok)throw Error(`${r.status} ${await r.text()}`);return await r.json();}
   catch(e){error=e;if(attempt<2)await new Promise(resolve=>setTimeout(resolve,250*(attempt+1)));}
  }
  throw error;
 }
 enqueue(work){
  this.pending=this.pending.then(work).catch(e=>{if(!this.failed){this.failed=true;this.status(`REC SAVE FAILED: ${e.message}`);this.onFailure(e);}});
 }
 log(event){if(this.session&&!this.failed&&!this.stopping)this.events.push({browser_ms:performance.now(),...event});}
 robot(state){
  const now=performance.now();if(now-this.lastState<20)return;this.lastState=now;
  const {geoms,...compact}=state;this.log({type:'robot',state:compact});
 }
 rendered(now,state,metrics){
  if(now-this.lastRender<33)return;this.lastRender=now;
  this.log({type:'render',render_ms:now,tcp:state.tcp,tcp_rotation:state.tcp_rotation,input_frame_ms:state.input_frame_ms,metrics});
 }
 flush(){
  if(!this.events.length)return;
  const events=this.events.splice(0),session=this.session;
  this.enqueue(()=>this.post(`/api/recordings/${session}/events`,{events}));
 }
 async start(stream,view='robot'){
  if(!globalThis.MediaRecorder)throw Error('MediaRecorder unavailable; camera recording is required');
  const mime=['video/webm;codecs=vp8','video/webm','video/mp4'].find(m=>MediaRecorder.isTypeSupported(m));
  if(!mime)throw Error('No supported video recording format');
  const tracks=stream.getVideoTracks();
  const meta=await this.post('/api/recordings',{idempotency_key:crypto.randomUUID(),mime,browser_start_ms:performance.now(),wall_start_iso:new Date().toISOString(),camera:tracks[0].getSettings(),audio:false,view});
  this.session=meta.session;this.recorder=new MediaRecorder(stream,{mimeType:mime,videoBitsPerSecond:2000000});
  this.seq=0;this.savedBytes=0;this.started=performance.now();
  this.recorder.ondataavailable=({data})=>{
   if(!data.size)return;
   const seq=this.seq++,session=this.session;
   this.log({type:'video_chunk',seq,bytes:data.size,video_elapsed_ms:performance.now()-this.started});
   this.enqueue(async()=>{const result=await this.post(`/api/recordings/${session}/video?seq=${seq}`,data,true);this.savedBytes=result.bytes;if(!this.failed)this.status(`REC ${session.slice(0,8)} / ${(result.bytes/1048576).toFixed(1)} MiB saved`);});
  };
  this.recorder.onerror=e=>{this.failed=true;this.status(`REC FAILED: ${e.error?.message??'encoder error'}`);this.onFailure(e);};
  this.finished=new Promise(resolve=>{this.recorder.onstop=async()=>{clearInterval(this.timer);this.flush();await this.pending;try{await this.post(`/api/recordings/${this.session}/stop`,{});}catch(e){this.failed=true;this.status(`REC CLOSE FAILED: ${e.message}`);}if(!this.failed)this.status(`REC saved: recordings/${this.session}/${meta.video}`);resolve();};});
  this.recorder.start(1000);this.recordingStarted=true;this.log({type:'camera_start',mime});this.timer=setInterval(()=>this.flush(),1000);this.status(`REC ${this.session.slice(0,8)} / saving locally`);
 }
 async stop(){
  if(!this.recorder)return;
  if(!this.recordingStarted){if(this.session)await this.post(`/api/recordings/${this.session}/stop`,{});return;}
  this.log({type:'camera_stop'});this.stopping=true;
  if(this.recorder.state!=='inactive')this.recorder.stop();
  await this.finished;
 }
}
