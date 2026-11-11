import * as T from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {HandPoseTracker} from './hand-pose.js?v=servo-review';
import {DebugRecording} from './recording.js';
import {TrackingMetrics} from './tracking-metrics.js';
const trackingMetrics=new TrackingMetrics();
const elements = new Map();
function $(id) {
 if (!elements.has(id)) elements.set(id, document.getElementById(id));
 return elements.get(id);
}
function setText(id, text) {
 const element = $(id);
 if (element.textContent !== text) element.textContent = text;
}
const message = text => setText('message', text);
const renderer=new T.WebGLRenderer({antialias:true}); renderer.setPixelRatio(Math.min(devicePixelRatio,2));$('simulation').append(renderer.domElement);
const scene=new T.Scene();scene.background=new T.Color('#080a0c');scene.up.set(0,0,1);
// Operator-eye view: robot +X is away from you, +Y is your left, +Z is up.
// A robot ahead and to your right places your eye behind (-X) and left (+Y) of its base.
const camera=new T.PerspectiveCamera(42,1,.01,20);camera.up.set(0,0,1);camera.position.set(-1.5,0.25,1.25);
const orbit=new OrbitControls(camera,renderer.domElement);orbit.target.set(.2,0,.45);orbit.update();
scene.add(new T.HemisphereLight(0xe6f2ff,0x536271,3));const light=new T.DirectionalLight(0xffffff,3);light.position.set(2,-2,4);scene.add(light);
const grid=new T.GridHelper(3,30,0x3b4c5d,0x253441);grid.rotation.x=Math.PI/2;grid.position.z=.001;scene.add(grid);
const target=new T.Group();const dot=new T.Mesh(new T.SphereGeometry(.012),new T.MeshBasicMaterial({color:0xb8f2ca}));target.add(dot,new T.AxesHelper(.12));scene.add(target);
const tcp=new T.Mesh(new T.SphereGeometry(.009),new T.MeshBasicMaterial({color:0xf7a35c}));scene.add(tcp);
// The component chain shows P + I + D; the yellow arrow is the actual clipped command.
const pidArrows=Object.fromEntries(Object.entries({error:0xd0d5d9,p:0xff6464,i:0x73df85,d:0x6cabff,f:0x5ce5e5,command:0xffd45c}).map(([name,color])=>{
 const arrow=new T.ArrowHelper(new T.Vector3(1,0,0),new T.Vector3(),0,color);
 arrow.visible=false;
 for(const part of [arrow.line,arrow.cone]){part.material.depthTest=false;part.material.depthWrite=false;part.renderOrder=10;}
 scene.add(arrow);return [name,arrow];
}));
function vectorArrow(arrow,origin,vector){
 const length=vector.length();arrow.visible=length>1e-6;
 if(!arrow.visible)return;
 arrow.position.copy(origin);arrow.setDirection(vector.clone().divideScalar(length));
 arrow.setLength(length,Math.min(.025,length*.3),Math.min(.012,length*.15));
}
function updatePID(s){
 const origin=new T.Vector3().fromArray(s.tcp),error=new T.Vector3().fromArray(s.target).sub(origin);
 vectorArrow(pidArrows.error,origin,error);
 const terms=s.pid;
 const tip=origin.clone();
 for(const name of ['p','i','d','f']){
  const vector=new T.Vector3().fromArray(terms[name]??[0,0,0]).multiplyScalar(.25);
  vectorArrow(pidArrows[name],tip,vector);tip.add(vector);
 }
 vectorArrow(pidArrows.command,origin,new T.Vector3().fromArray(terms.command).multiplyScalar(.25));
}
const objects = new Map();
const poseTracker = new HandPoseTracker();
let latest = null, displayed = null, clutch = false, enabledIntent = null;
let currentIntent = null;
let busy = false, workerReady = false, stream = null, cameraGeneration = 0;
let frameCount = 0, fpsTime = performance.now(), lastAck = 0, recording = null;
let cameraBusy = false, videoCallback = null, missingSince = null, reportedLoss = false;
let lastHud = 0, roundtrip = '—', saving = null;
$('camera').disabled = true;
const model=await fetch('/api/model').then(r=>r.json());
if(model.workspace){
 const {center,directions,radii}=model.workspace;
 const vertices=directions.map((d,i)=>d.map((v,j)=>center[j]+v*radii[i]*.95));
 // The same geodesic faces used by the backend, supplied in model metadata.
 const geometry=new T.BufferGeometry();geometry.setAttribute('position',new T.Float32BufferAttribute(vertices.flat(),3));
 if(model.workspace.faces){geometry.setIndex(model.workspace.faces.flat());scene.add(new T.LineSegments(new T.WireframeGeometry(geometry),new T.LineBasicMaterial({color:0x53616c,transparent:true,opacity:.18})));}
}
const meshes=model.meshes.map(m=>{const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(m.vertices,3));g.setIndex(m.faces);g.computeVertexNormals();return g;});
for(const g of model.geoms){let geometry;
 if(g.type===7)geometry=meshes[g.mesh];else if(g.type===6)geometry=new T.BoxGeometry(...g.size.map(v=>v*2));else if(g.type===0)continue;else geometry=new T.SphereGeometry(g.size[0],16,12);
 const obj=new T.Mesh(geometry,new T.MeshStandardMaterial({color:new T.Color(...g.rgba.slice(0,3)),roughness:.55,metalness:.25}));objects.set(g.id,obj);scene.add(obj);
}
const rotationMatrix = new T.Matrix4();
function transform(o,p,r){o.position.fromArray(p);rotationMatrix.set(r[0],r[1],r[2],0,r[3],r[4],r[5],0,r[6],r[7],r[8],0,0,0,0,1);o.quaternion.setFromRotationMatrix(rotationMatrix);}
function drawState(s) {
 for (const g of s.geoms) {
  const object = objects.get(g.id);
  if (object) transform(object, g.p, g.r);
 }
 transform(target, s.target, s.rotation);
 tcp.position.fromArray(s.tcp);
 updatePID(s);
}

function showMode(s) {
 const online = ws.readyState === WebSocket.OPEN;
 const freshHand = Boolean(stream && s?.tracking && !reportedLoss);
 $('enable').disabled = !online || !s || clutch || enabledIntent !== null
  || (!s.enabled && (!s.calibrated || s.calibrating || !freshHand));
 setText('enable', (enabledIntent ?? s?.enabled) ? 'Pause control' : 'Enable control');
 if (!online) return;
 const needsHand = s?.calibrated && !s.enabled && !s.calibrating && !s.error && !freshHand;
 const awaitingClutch = clutch && !s?.calibrating;
 setText('motionStatus', awaitingClutch ? 'HOLD: show hand while holding Space'
  : needsHand ? (stream ? 'HOLD: show your hand to enable' : 'HOLD: start camera to enable')
   : s?.motion_status ?? 'HOLD: waiting for engine');
 if (s?.error) message(s.error);
}

function showStats(s, metrics) {
 setText('control', s.ms.toFixed(2));
 setText('servoHz', (s.physics_hz ?? 0).toFixed(0));
 const sigma = s.control_active && Number.isFinite(s.jacobian_sigma_min)
  ? ` / σmin ${s.jacobian_sigma_min.toFixed(3)}` : '';
 setText('solver', `${s.solver_status ?? 'QP'} / ${s.solver_recoveries ?? 0} retries${sigma}`);
 const tilt = s.control_active && s.wrist_correction_rad > .05
  ? ` / wrist Δ${Math.round(s.wrist_correction_rad * 180 / Math.PI)}°` : '';
 setText('reach', `${(s.input_fraction * 100).toFixed(0)}% / ${(s.reach_limit * 100).toFixed(0)} cm${tilt}`);
 setText('calTitle', s.calibrating ? 'Mapping your reach…' : s.calibrated ? 'Workspace calibrated' : 'Hold Space to set your reach');
 setText('calText', s.calibrating
  ? `Sweep in all directions. Radius: ${(s.radius * 100).toFixed(1)} cm. Release Space when finished.`
  : s.calibrated ? `Input ${(s.radius * 100).toFixed(1)} cm → ${(s.output_radius * 100).toFixed(1)} cm reach along this ray.`
   : 'Hold Space, sweep at least 4 cm, then release and Enable control.');
 $('calBar').style.width = `${Math.min(100, s.radius / .25 * 100)}%`;
 const requested = s.raw_target ?? s.target;
 setText('positionError', Math.hypot(...requested.map((v, i) => v - s.tcp[i])).toFixed(3));
 setText('pidValues', ['p','i','d','f'].map(n=>`${n.toUpperCase()} ${Math.hypot(...s.pid[n]).toFixed(3)}`).join(' / ')+' m/s');
 setText('roundtrip', roundtrip);
 const describe = m => !m ? 'collecting' : m.status === 'tracking' ? `${m.lagMs} ms` : m.status;
 setText('actualLag', `P ${describe(metrics?.position)} / R ${describe(metrics?.orientation)} / G ${describe(metrics?.gripper)}`);
 setText('holdJitter', metrics?.position?.status === 'hold'
  ? `${(metrics.position.jitter * 1000).toFixed(2)} mm` : 'hold still to measure');
}

let resize = null;
new ResizeObserver(([entry]) => { resize = entry.contentRect; }).observe($('simulation'));
function render() {
 if (resize) {
  const {width, height} = resize;
  resize = null;
  if (width && height) {
   renderer.setSize(width, height, false);
   camera.aspect = width / height;
   camera.updateProjectionMatrix();
  }
 }
 if (latest && latest !== displayed) {
  displayed = latest;
  drawState(displayed);
  showMode(displayed);
 }
 renderer.render(scene, camera);
 if (displayed) {
  const renderedAt = performance.now();
  const metrics = trackingMetrics.rendered(renderedAt, displayed);
  recording?.rendered(renderedAt, displayed, metrics);
  if (renderedAt - lastHud >= 100) {
   lastHud = renderedAt;
   showStats(displayed, metrics);
  }
 }
 requestAnimationFrame(render);
}

const ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws`);
function send(command) {
 if (ws.readyState !== WebSocket.OPEN) return false;
 ws.send(JSON.stringify(command));
 recording?.log({type:'input', command});
 return true;
}
ws.onopen = () => { setText('connection', 'LOCAL ENGINE ONLINE'); showCameraButton(); };
ws.onclose = () => {
 enabledIntent = null;
 latest = displayed = null;
 release();
 showCameraButton();
 $('enable').disabled = true;
 setText('connection', 'DISCONNECTED');
 setText('motionStatus', 'HOLD: engine disconnected');
 setText('actualLag', 'offline');
 setText('roundtrip', '—');
 setText('holdJitter', '—');
 message('Engine disconnected. Reload after restarting the local server.');
};
ws.onmessage = ({data}) => {
 const state = JSON.parse(data);
 latest = state;
 if (enabledIntent === state.enabled) {
  if (enabledIntent) message('Move your hand to steer. Esc pauses control.');
  enabledIntent = null;
 }
 trackingMetrics.input(state);
 recording?.robot(state);
 if (state.sent && state.sent !== lastAck) {
  lastAck = state.sent;
  roundtrip = (performance.now() - state.sent).toFixed(1);
 }
};
requestAnimationFrame(render);

function release() {
 if (!clutch) return;
 clutch = false;
 poseTracker.finishCalibration();
 send({type:'release'});
}
function requestEnable(value) {
 if (!send({type:'enable', value})) return;
 const intent = {value};
 enabledIntent = value;
 currentIntent = intent;
 showMode(latest);
 setTimeout(() => {
  if (currentIntent !== intent || enabledIntent !== value) return;
  enabledIntent = null;
  showMode(latest);
  if (value) message('Control is still paused. Check tracking and calibration, then enable again.');
 }, 400);
}
function stop() {
 const moving = enabledIntent ?? latest?.enabled;
 if (moving) requestEnable(false);
 release();
 if (moving && ws.readyState === WebSocket.OPEN) message('Control paused. Enable control to resume.');
}
$('reset').onclick = () => {
 stop();
 poseTracker.reset();
 send({type:'reset'});
 message('Calibration cleared. Hold Space with your hand visible.');
};
$('stop').onclick = stop;
$('enable').onclick = () => {
 if ($('enable').disabled) return;
 if (latest?.enabled) stop();
 else requestEnable(true);
};
window.addEventListener('keydown', e => {
 if (e.code === 'Escape') stop();
 if (e.code !== 'Space') return;
 e.preventDefault();
 if (e.repeat || !stream || ws.readyState !== WebSocket.OPEN) return;
 clutch = true;
 if (enabledIntent ?? latest?.enabled) requestEnable(false);
 const sample = poseTracker.beginCalibration(performance.now());
 if (sample) send({type:'pose', ...sample.pose, clutch:true, sent:sample.frame});
});
window.addEventListener('keyup', e => { if (e.code === 'Space') { e.preventDefault(); release(); } });
window.addEventListener('blur', stop);
document.addEventListener('visibilitychange', () => { if (document.hidden) stop(); });

const worker = new Worker('/tracker.js?v=servo-review');
worker.postMessage({type:'init'});
function trackerFailed(error) {
 workerReady = false;
 busy = false;
 stopCamera().catch(error => message(error.message));
 showCameraButton();
 message(`Tracker unavailable: ${error}. Reload to retry.`);
}
worker.onerror = e => trackerFailed(e.message);

const edges=[[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[0,17],[17,18],[18,19],[19,20]];
function drawHand(landmarks) {
 const canvas = $('overlay'), video = $('video');
 const w = video.videoWidth, h = video.videoHeight;
 if (canvas.width !== w || canvas.height !== h) {
  canvas.width = w;
  canvas.height = h;
 }
 const ctx = canvas.getContext('2d');
 ctx.clearRect(0, 0, w, h);
 if (!landmarks) return;
 ctx.strokeStyle = '#b8f2ca';
 ctx.lineWidth = 2;
 ctx.beginPath();
 for (const [a, b] of edges) {
  ctx.moveTo(landmarks[a].x * w, landmarks[a].y * h);
  ctx.lineTo(landmarks[b].x * w, landmarks[b].y * h);
 }
 ctx.stroke();
 ctx.fillStyle = '#f7a35c';
 for (const point of landmarks) {
  ctx.beginPath();
  ctx.arc(point.x * w, point.y * h, 3, 0, 2 * Math.PI);
  ctx.fill();
 }
 const xs = landmarks.map(p => p.x * w), ys = landmarks.map(p => p.y * h);
 ctx.strokeStyle = '#769eac';
 ctx.strokeRect(Math.min(...xs)-15, Math.min(...ys)-15, Math.max(...xs)-Math.min(...xs)+30, Math.max(...ys)-Math.min(...ys)+30);
}

worker.onmessage = ({data}) => {
 if (data.type === 'ready') {
  workerReady = true;
  showCameraButton();
  if (ws.readyState === WebSocket.OPEN) message(`Tracker ready (${data.delegate}). Start camera to begin.`);
  return;
 }
 busy = false;
 if (data.type === 'error' && data.generation === undefined) {
  trackerFailed(data.error);
  return;
 }
 if (!stream || data.generation !== cameraGeneration) return;

 const video = $('video');
 const result = data.type === 'error'
  ? {status:'INFERENCE FRAME LOST', pose:null}
  : performance.now() - data.sent > 90
  ? {status:'STALE FRAME / HOLD', pose:null}
  : poseTracker.update(data, video.videoWidth / video.videoHeight);
 if (result.pose) {
  missingSince = null;
  reportedLoss = false;
  send({type:'pose', ...result.pose, clutch, sent:data.sent});
 } else {
  missingSince ??= data.sent;
  if (!reportedLoss && data.sent - missingSince >= 50) {
   send({type:'tracking_lost'});
   reportedLoss = true;
  }
 }
 recording?.log({type:'tracking', frame_ms:data.sent, video_time:data.videoTime, inference_ms:data.ms,
  status:result.status, landmarks:data.landmarks, world:data.world, handedness:data.handedness, error:data.error});
 setText('inference', data.ms?.toFixed(1) ?? '—');
 setHandStatus(result.status, Boolean(result.pose));
 drawHand(data.landmarks?.[0]);
};

function setHandStatus(status, tracked = false) {
 setText('handStatus', status);
 $('handStatus').classList.toggle('tracked', tracked);
}

async function frame(now, metadata) {
 if (!stream) return;
 const video = $('video');
 videoCallback = video.requestVideoFrameCallback(frame);
 frameCount++;
 if (now - fpsTime > 1000) {
  setText('fps', (frameCount * 1000 / (now - fpsTime)).toFixed(0));
  frameCount = 0;
  fpsTime = now;
 }
 if (!workerReady || busy) return;
 busy = true;
 const generation = cameraGeneration;
 try {
  const bitmap = await createImageBitmap(video);
  if (generation !== cameraGeneration || !stream || performance.now() - now > 90) {
   bitmap.close();
   busy = false;
   return;
  }
  worker.postMessage({type:'frame', frame:bitmap, timestamp:now, sent:now, generation, videoTime:metadata.mediaTime}, [bitmap]);
 } catch (e) {
  busy = false;
  message(String(e));
 }
}

function showCameraButton() {
 const button = $('camera');
 button.disabled = Boolean(cameraBusy || saving || (!stream && (!workerReady || ws.readyState !== WebSocket.OPEN)));
 setText('camera', stream ? 'Stop camera' : saving ? 'Saving…' : 'Start camera');
}

async function stopCamera() {
 if (!stream) return saving;
 const active = stream;
 const session = recording;
 stream = null;
 cameraGeneration++;
 poseTracker.last = null;
 poseTracker.pending = null;
 missingSince = null;
 reportedLoss = false;
 if (videoCallback !== null) $('video').cancelVideoFrameCallback(videoCallback);
 videoCallback = null;
 // Log pause and clutch release before finalizing the session.
 stop();
 recording = null;
 // Stop MediaRecorder before ending its source tracks to flush its final chunk.
 saving = session.stop().finally(() => {
  saving = null;
  showCameraButton();
 });
 active.getTracks().forEach(t => t.stop());
 $('video').srcObject = null;
 const canvas = $('overlay');
 canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
 setHandStatus('CAMERA OFF');
 setText('fps', '—');
 setText('inference', '—');
 setText('roundtrip', '—');
 roundtrip = '—';
 $('empty').style.display = 'flex';
 showCameraButton();
 showMode(latest);
 return saving;
}
async function startCamera() {
 const active = await navigator.mediaDevices.getUserMedia({
  video:{width:{ideal:640}, height:{ideal:480}, frameRate:{ideal:120}}, audio:false
 });
 const session = new DebugRecording(text => setText('recordingStatus', text), () => {
  if (stream === active) stopCamera().catch(e => message(e.message));
 });
 try {
  if (!workerReady || ws.readyState !== WebSocket.OPEN) throw Error('The local engine is unavailable');
  await session.start(active);
  stream = active;
  recording = session;
  const track = active.getVideoTracks()[0];
  if (track.readyState !== 'live' || ws.readyState !== WebSocket.OPEN) throw Error('The camera or local engine disconnected');
  track.addEventListener('ended', () => {
   if (stream === active) stopCamera().catch(e => message(e.message));
  }, {once:true});
  $('video').srcObject = active;
  await $('video').play();
  if (stream !== active) return;
  $('empty').style.display = 'none';
  setHandStatus('SEARCHING');
  fpsTime = performance.now();
  frameCount = 0;
  videoCallback = $('video').requestVideoFrameCallback(frame);
  message(latest?.calibrated
   ? 'Recording locally. Show your hand, then enable control.'
   : 'Recording locally. Hold Space, sweep your reach, then release to calibrate.');
 } catch (error) {
  if (stream === active) await stopCamera();
  else active.getTracks().forEach(t => t.stop());
  throw error;
 }
}

$('camera').onclick = async () => {
 if ($('camera').disabled) return;
 cameraBusy = true;
 showCameraButton();
 try {
  if (stream) await stopCamera();
  else await startCamera();
 } catch (error) {
  message(`Camera/recording unavailable: ${error.message}`);
 } finally {
  cameraBusy = false;
  showCameraButton();
 }
};
window.addEventListener('pagehide', () => { stopCamera().catch(() => {}); });
