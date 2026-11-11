/**
 * Browser side of the teleoperation loop.
 *
 *   webcam frame ──► tracker.js worker (MediaPipe HandLandmarker)
 *                ──► handPose(): palm position, palm orientation, finger extension
 *                ──► websocket 'pose' message ──► server (calibration, filters, IK, physics)
 *   server state (every 5 ms) ──► Three.js scene, PID overlay, HUD, latency metrics
 *
 * No video leaves the machine: inference runs here, and only poses and
 * telemetry go to the loopback server (plus local recordings).
 */
import * as T from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {palmOrientation} from './hand-orientation.js';
import {handPosition} from './hand-position.js';
import {DebugRecording} from './recording.js';
import {TrackingMetrics} from './tracking-metrics.js';

const trackingMetrics=new TrackingMetrics();
const $=id=>document.getElementById(id);
const message=t=>$('message').textContent=t;

// ───────────────────────── HUD visibility ─────────────────────────
// H (or the buttons) hides the HUD and the pane help/legend overlays. The
// choice is remembered per browser; storage may be unavailable (private
// windows), so every access is guarded and the default is "shown".
const HUD_KEY='motiontrack.hudHidden';
function setHudHidden(hidden){
 document.body.classList.toggle('hud-hidden',hidden);
 try{localStorage.setItem(HUD_KEY,hidden?'1':'0');}catch{}
}
try{setHudHidden(localStorage.getItem(HUD_KEY)==='1');}catch{setHudHidden(false);}
$('hudHide').onclick=()=>setHudHidden(true);
$('hudShow').onclick=()=>setHudHidden(false);

// ───────────────────────── Three.js scene ─────────────────────────
const renderer=new T.WebGLRenderer({antialias:true});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));
$('simulation').append(renderer.domElement);
const scene=new T.Scene();scene.background=new T.Color('#080a0c');scene.up.set(0,0,1);
// Operator-eye view: robot +X is away from you, +Y is your left, +Z is up.
// A robot ahead and to your right places your eye behind (-X) and left (+Y) of its base.
const camera=new T.PerspectiveCamera(42,1,.01,20);camera.up.set(0,0,1);camera.position.set(-1.5,0.25,1.25);
const orbit=new OrbitControls(camera,renderer.domElement);orbit.target.set(.2,0,.45);orbit.update();
scene.add(new T.HemisphereLight(0xe6f2ff,0x536271,3));
const light=new T.DirectionalLight(0xffffff,3);light.position.set(2,-2,4);scene.add(light);
// GridHelper lies in XZ by default; rotate it into the robot's XY ground plane.
const grid=new T.GridHelper(3,30,0x3b4c5d,0x253441);grid.rotation.x=Math.PI/2;grid.position.z=.001;scene.add(grid);
// Filtered target pose (green dot + RGB axes) and actual TCP (orange dot).
const target=new T.Group();
const dot=new T.Mesh(new T.SphereGeometry(.012),new T.MeshBasicMaterial({color:0xb8f2ca}));
target.add(dot,new T.AxesHelper(.12));scene.add(target);
const tcp=new T.Mesh(new T.SphereGeometry(.009),new T.MeshBasicMaterial({color:0xf7a35c}));scene.add(tcp);

// ───────────────────────── PID vector overlay ─────────────────────────
// The component chain shows P + I + D + F head to tail; the yellow arrow is the
// actual clipped command. Arrows draw on top of geometry (no depth test).
const pidArrows=Object.fromEntries(Object.entries({error:0xd0d5d9,p:0xff6464,i:0x73df85,d:0x6cabff,f:0x5ce5e5,command:0xffd45c}).map(([name,color])=>{
 const arrow=new T.ArrowHelper(new T.Vector3(1,0,0),new T.Vector3(),0,color);
 arrow.visible=false;
 for(const part of [arrow.line,arrow.cone]){part.material.depthTest=false;part.material.depthWrite=false;part.renderOrder=10;}
 scene.add(arrow);return [name,arrow];
}));
/** Point `arrow` from `origin` along `vector` (hidden when ~zero). */
function vectorArrow(arrow,origin,vector){
 const length=vector.length();arrow.visible=length>1e-6;
 if(!arrow.visible)return;
 arrow.position.copy(origin);arrow.setDirection(vector.clone().divideScalar(length));
 arrow.setLength(length,Math.min(.025,length*.3),Math.min(.012,length*.15));
}
/** Redraw error + PID arrows from one server state. Velocities: 1 m/s = 0.25 m on screen. */
function updatePID(s){
 const origin=new T.Vector3().fromArray(s.tcp),error=new T.Vector3().fromArray(s.target).sub(origin);
 vectorArrow(pidArrows.error,origin,error);$('positionError').textContent=error.length().toFixed(4);
 const terms=s.pid??{p:[0,0,0],i:[0,0,0],d:[0,0,0],f:[0,0,0],command:[0,0,0]};
 const tip=origin.clone();
 for(const name of ['p','i','d','f']){
  const vector=new T.Vector3().fromArray(terms[name]??[0,0,0]).multiplyScalar(.25);
  vectorArrow(pidArrows[name],tip,vector);tip.add(vector);
 }
 vectorArrow(pidArrows.command,origin,new T.Vector3().fromArray(terms.command).multiplyScalar(.25));
 $('pidValues').textContent=['p','i','d','f'].map(n=>`${n.toUpperCase()} ${Math.hypot(...terms[n]).toFixed(3)}`).join(' / ')+' m/s';
}

// ───────────────────────── App state ─────────────────────────
const objects=new Map(); // MuJoCo geom id -> Three.js mesh
let latest=null;          // most recent server state
let enabled=false,clutch=false;
let busy=false,workerReady=false; // one frame in flight to the tracker at a time
let stream=null,frameCount=0,fpsTime=performance.now();
let lastAck=0,lastPose=null,recording=null,cameraBusy=false,videoCallback=null;

// ───────────────────────── Scene geometry from the server ─────────────────────────
const model=await fetch('/api/model').then(r=>r.json());
if(model.workspace){
 // Faint wireframe of the 95% reach envelope (where the calibrated edge maps).
 const {center,directions,radii}=model.workspace;
 const vertices=directions.map((d,i)=>d.map((v,j)=>center[j]+v*radii[i]*.95));
 // The same geodesic faces used by the backend, supplied in model metadata.
 const geometry=new T.BufferGeometry();geometry.setAttribute('position',new T.Float32BufferAttribute(vertices.flat(),3));
 if(model.workspace.faces){geometry.setIndex(model.workspace.faces.flat());scene.add(new T.LineSegments(new T.WireframeGeometry(geometry),new T.LineBasicMaterial({color:0x53616c,transparent:true,opacity:.18})));}
}
// MuJoCo's compiled mesh vertices are reused directly, so what you see is exactly what is simulated.
const meshes=model.meshes.map(m=>{
 const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(m.vertices,3));
 g.setIndex(m.faces);g.computeVertexNormals();return g;
});
// MuJoCo geom types: 0 plane (skipped; the grid stands in), 6 box (size = half extents), 7 mesh, else sphere.
for(const g of model.geoms){
 let geometry;
 if(g.type===7)geometry=meshes[g.mesh];
 else if(g.type===6)geometry=new T.BoxGeometry(...g.size.map(v=>v*2));
 else if(g.type===0)continue;
 else geometry=new T.SphereGeometry(g.size[0],16,12);
 const obj=new T.Mesh(geometry,new T.MeshStandardMaterial({color:new T.Color(...g.rgba.slice(0,3)),roughness:.55,metalness:.25}));
 objects.set(g.id,obj);scene.add(obj);
}
/** Apply a MuJoCo world position + row-major 3x3 rotation to a Three.js object. */
function transform(o,p,r){
 o.position.fromArray(p);
 const m=new T.Matrix4().set(r[0],r[1],r[2],0,r[3],r[4],r[5],0,r[6],r[7],r[8],0,0,0,0,1);
 o.quaternion.setFromRotationMatrix(m);
}

// ───────────────────────── Render loop ─────────────────────────
function render(){
 const box=$('simulation');const w=box.clientWidth,h=box.clientHeight;
 if(renderer.domElement.width!==w*renderer.getPixelRatio()||renderer.domElement.height!==h*renderer.getPixelRatio()){
  renderer.setSize(w,h);camera.aspect=w/h;camera.updateProjectionMatrix();
 }
 renderer.render(scene,camera);
 // Timestamp the frame actually drawn, so lag metrics end at the render, not at receipt.
 const renderedAt=performance.now();
 if(latest){
  const metrics=trackingMetrics.rendered(renderedAt,latest);
  const describe=m=>!m?'collecting':m.status==='tracking'?`${m.lagMs} ms`:m.status;
  $('actualLag').textContent=`P ${describe(metrics?.position)} / R ${describe(metrics?.orientation)} / G ${describe(metrics?.gripper)}`;
  $('holdJitter').textContent=metrics?.position?.status==='hold'?`${(metrics.position.jitter*1000).toFixed(2)} mm`:'hold still to measure';
  recording?.rendered(renderedAt,latest,metrics);
 }
 requestAnimationFrame(render);
}
render();

// ───────────────────────── Websocket to the local engine ─────────────────────────
const ws=new WebSocket(`${location.protocol==='https:'?'wss':'ws'}://${location.host}/ws`);
/** Send a command (and log it to the recording, if any). */
function send(o){recording?.log({type:'input',command:o});if(ws.readyState===1)ws.send(JSON.stringify(o));}
ws.onopen=()=>{$('connection').textContent='LOCAL ENGINE ONLINE';};
ws.onclose=()=>{enabled=false;$('enable').disabled=true;$('connection').textContent='DISCONNECTED';message('Engine disconnected. Reload after restarting the local server.');};
ws.onmessage=({data})=>{
 const s=JSON.parse(data);latest=s;
 trackingMetrics.input(s);recording?.robot(s);
 // Scene: every geom pose, plus target and TCP markers.
 for(const g of s.geoms){const o=objects.get(g.id);if(o)transform(o,g.p,g.r);}
 transform(target,s.target,s.rotation);tcp.position.fromArray(s.tcp);
 updatePID(s);
 // Timing / solver stats.
 $('control').textContent=s.ms.toFixed(2);
 $('servoHz').textContent=(s.physics_hz??0).toFixed(0);
 $('solver').textContent=`${s.solver_status??'QP'} / ${s.solver_recoveries??0} retries`;
 $('reach').textContent=`${(s.input_fraction*100).toFixed(0)}% / ${(s.reach_limit*100).toFixed(0)} cm`;
 // Gripper: the binary command, plus the raw hand openness it was decided from.
 const grip=$('gripState');
 grip.textContent=`${s.grip_closed?'CLOSED':'OPEN'} · hand ${(s.grip_raw??0).toFixed(2)}`;
 grip.className=s.grip_closed?'closed':'open';
 // Control state.
 $('enable').disabled=!s.calibrated||s.calibrating;enabled=s.enabled;
 $('enable').textContent=enabled?'Pause control':'Enable control';
 $('motionStatus').textContent=s.motion_status??(s.control_active?'RUNNING':'HOLD');
 // Calibration panel.
 $('calTitle').textContent=s.calibrating?'Mapping your reach…':s.calibrated?'Workspace calibrated':'Hold Space to set your reach';
 $('calText').textContent=s.calibrating?`Sweep in all directions. Radius: ${(s.radius*100).toFixed(1)} cm. Release Space when finished.`
  :s.calibrated?`Input ${(s.radius*100).toFixed(1)} cm → ${(s.output_radius*100).toFixed(1)} cm reach along this ray.`
  :s.radius>0?`Calibration too small (${(s.radius*100).toFixed(1)} cm). Hold Space and sweep at least 4 cm.`
  :'Hold Space, sweep at least 4 cm, then release and Enable control.';
 $('calBar').style.width=`${Math.min(100,s.radius/.25*100)}%`;
 if(s.error)message(s.error);
 // Round trip: browser frame timestamp -> first state that acknowledges that pose.
 if(s.sent&&s.sent!==lastAck){lastAck=s.sent;$('roundtrip').textContent=(performance.now()-s.sent).toFixed(1);}
};

// ───────────────────────── Controls ─────────────────────────
/** Pause motion and drop the clutch. Every "something went wrong" path ends here. */
function stop(){enabled=false;clutch=false;send({type:'enable',value:false});send({type:'release'});message('Control paused. Enable control to resume.');}
$('reset').onclick=()=>{stop();send({type:'reset'});message('Calibration cleared. Hold Space with your hand visible.');};
$('resetBlock').onclick=()=>{send({type:'reset_block'});message('Block returned to the table.');};
$('stop').onclick=stop;
$('enable').onclick=()=>{send({type:'enable',value:!enabled});message(!enabled?'Control enabled. Keep your hand visible.':'Control paused.');};
window.addEventListener('keydown',e=>{
 if(e.code==='Escape')stop();
 if(e.code==='KeyH'&&!e.repeat)setHudHidden(!document.body.classList.contains('hud-hidden'));
 if(e.code==='Space'){
  // preventDefault: Space must never "click" a focused button.
  e.preventDefault();
  if(!e.repeat){
   clutch=true;
   // Start calibration immediately from the latest pose instead of waiting a frame.
   if(lastPose&&performance.now()-lastPose.time<200)send({type:'pose',...lastPose.pose,clutch:true,sent:performance.now()});
  }
 }
});
function release(){clutch=false;send({type:'release'});}
window.addEventListener('keyup',e=>{if(e.code==='Space'){e.preventDefault();release();}});
// Losing focus or hiding the tab pauses: the operator can no longer see the robot.
window.addEventListener('blur',()=>{release();stop();});
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});

// ───────────────────────── Hand tracking ─────────────────────────
const worker=new Worker('/tracker.js');worker.postMessage({type:'init'});
worker.onerror=e=>{busy=false;stop();message(`Tracker worker failed: ${e.message}`);};
const V=p=>new T.Vector3(p.x,p.y,p.z);
/**
 * MediaPipe landmarks -> {p, r, grip} for the server.
 * l: normalized image landmarks, w: metric hand-relative world landmarks.
 * grip = finger extension in [0,1]: for each of the four fingers, the bend
 * at the PIP joint (angle between PIP->MCP and PIP->TIP). Straight finger
 * (~180°) -> 1, curled into a fist (≲110°) -> 0. The server turns this into
 * a binary open/closed jaw command with hysteresis.
 */
function handPose(l,w,handedness){
 const q=palmOrientation(w,handedness);if(!q)return null;
 const p=handPosition(l,w,$('video').videoWidth/$('video').videoHeight);if(!p)return null;
 let openness=0;
 for(const [m,pip,dip,tip] of [[5,6,7,8],[9,10,11,12],[13,14,15,16],[17,18,19,20]]){
  const a=V(w[m]).sub(V(w[pip])).normalize(),b=V(w[tip]).sub(V(w[pip])).normalize();
  // -cos(angle): 1 straight, ~0 at 90°. Map 0.1..0.9 to 0..1 and average the fingers.
  openness+=Math.min(1,Math.max(0,(-a.dot(b)-.1)/.8))/4;
 }
 return {p,r:q.toArray(),grip:openness};
}
// Skeleton connections between the 21 MediaPipe hand landmarks.
const edges=[[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[0,17],[17,18],[18,19],[19,20]];
worker.onmessage=({data})=>{
 if(data.type==='ready'){workerReady=true;message(`Tracker ready (${data.delegate}). Start camera to begin.`);return;}
 busy=false;
 if(data.type==='error'){stop();message(`Tracker error: ${data.error}`);return;}
 if(!stream)return;
 recording?.log({type:'tracking',frame_ms:data.sent,inference_ms:data.ms,landmarks:data.landmarks,world:data.world,handedness:data.handedness});
 // Overlay canvas matches the video's pixel size; CSS mirrors both together.
 const c=$('overlay'),v=$('video');c.width=v.videoWidth;c.height=v.videoHeight;
 const ctx=c.getContext('2d');ctx.clearRect(0,0,c.width,c.height);
 $('inference').textContent=data.ms.toFixed(1);
 const l=data.landmarks?.[0],w=data.world?.[0];
 $('handStatus').textContent=l?'HAND TRACKED':'SEARCHING';
 if(!l||!w){lastPose=null;return;}
 // Skeleton, joints, and a padded bounding box.
 ctx.strokeStyle='#b8f2ca';ctx.lineWidth=2;
 for(const [a,b] of edges){ctx.beginPath();ctx.moveTo(l[a].x*c.width,l[a].y*c.height);ctx.lineTo(l[b].x*c.width,l[b].y*c.height);ctx.stroke();}
 for(const p of l){ctx.beginPath();ctx.arc(p.x*c.width,p.y*c.height,3,0,Math.PI*2);ctx.fillStyle='#f7a35c';ctx.fill();}
 const xs=l.map(p=>p.x*c.width),ys=l.map(p=>p.y*c.height);
 ctx.strokeStyle='#769eac';ctx.strokeRect(Math.min(...xs)-15,Math.min(...ys)-15,Math.max(...xs)-Math.min(...xs)+30,Math.max(...ys)-Math.min(...ys)+30);
 const handedness=data.handedness?.[0]?.[0]?.categoryName;
 const pose=handPose(l,w,handedness);
 if(!pose){lastPose=null;$('handStatus').textContent='HAND POSE UNRELIABLE';return;}
 lastPose={pose,time:performance.now()};
 // `sent` is the video frame's timestamp, so server-side lag metrics start at the camera frame.
 send({type:'pose',...pose,clutch,sent:data.sent});
};
/** Per-video-frame callback: count fps and hand the newest frame to the worker if it is idle. */
async function frame(now,metadata){
 if(!stream)return;
 frameCount++;
 if(now-fpsTime>1000){$('fps').textContent=(frameCount*1000/(now-fpsTime)).toFixed(0);frameCount=0;fpsTime=now;}
 // Drop frames while inference is busy rather than queueing them: stale frames only add latency.
 if(workerReady&&!busy){
  busy=true;
  try{const bitmap=await createImageBitmap($('video'));worker.postMessage({type:'frame',frame:bitmap,timestamp:now,sent:now},[bitmap]);}
  catch(e){busy=false;message(String(e));}
 }
 videoCallback=$('video').requestVideoFrameCallback(frame);
}

// ───────────────────────── Camera + recording lifecycle ─────────────────────────
async function stopCamera(){
 const active=stream;stream=null;lastPose=null;
 if(videoCallback!==null)$('video').cancelVideoFrameCallback(videoCallback);
 videoCallback=null;stop();
 // Stop MediaRecorder before ending its source tracks to flush its final chunk.
 const saved=recording?.stop();active?.getTracks().forEach(t=>t.stop());
 $('video').srcObject=null;const canvas=$('overlay');canvas.getContext('2d').clearRect(0,0,canvas.width,canvas.height);
 $('handStatus').textContent='CAMERA OFF';$('camera').textContent='Start camera';$('empty').style.display='flex';
 await saved;recording=null;
}
$('camera').onclick=async()=>{
 if(cameraBusy)return;cameraBusy=true;$('camera').disabled=true;
 try{
  if(stream){await stopCamera();return;}
  // Ask for a high frame rate; most laptop cameras cap at 30 or 60 fps regardless.
  stream=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:640},height:{ideal:480},frameRate:{ideal:120}},audio:false});
  // Recording is mandatory: if it fails, the camera stops too (no unrecorded sessions).
  recording=new DebugRecording(text=>$('recordingStatus').textContent=text,()=>{stopCamera().catch(e=>message(String(e)));});
  await recording.start(stream);
  for(const track of stream.getVideoTracks())track.addEventListener('ended',()=>{if(stream)stopCamera().catch(e=>message(String(e)));},{once:true});
  $('video').srcObject=stream;await $('video').play();$('empty').style.display='none';$('camera').textContent='Stop camera';
  fpsTime=performance.now();frameCount=0;videoCallback=$('video').requestVideoFrameCallback(frame);
  message('Camera + local recording active. Hold Space, sweep reach, release, Enable control.');
 }catch(e){await stopCamera();message(`Camera/recording unavailable: ${e.message}`);}
 finally{cameraBusy=false;$('camera').disabled=false;}
};
window.addEventListener('pagehide',()=>{recording?.stop();});
