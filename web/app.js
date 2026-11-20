import * as T from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {HandPoseTracker} from './hand-pose.js?v=servo-review';
import {DebugRecording} from './recording.js?v=mesh-hand';
import {TrackingMetrics} from './tracking-metrics.js';
import {CalibrationCapture} from './calibration-capture.js?v=oblique-calibration';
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
const handView = location.pathname === '/hand' || location.pathname === '/hand/';
const stereoMode = new URLSearchParams(location.search).has('stereo');
if (stereoMode) document.querySelector('.camera .help').innerHTML = 'Esc stops<br>open hand / fist = open / close';
let stereoFrameAt = 0;

const hand = handView ? (await import('./mesh-hand.js')).createMeshHand() : null;
if (handView) {
 document.title = 'Motiontrack · Mesh hand';
 setText('simLabel', 'SIM / MESH HAND');
 $('viewLink').href = '/';
 setText('viewLink', 'Robot view');
 if (stereoMode) $('viewLink').href = '/?stereo=1';
}
if (stereoMode && !handView) $('viewLink').href = '/hand?stereo=1';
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
if (hand) {
 tcp.visible = false;
 scene.add(hand.object);
}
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
const calibrationCapture = new CalibrationCapture();
const calibrationSteps = [
 ['center', 'Center and wrist reference', 'Hold an open hand at center. Raise your fingertips about 45° and turn your palm toward the laptop so it can see your palm. This pose sets the robot’s palm-down reference.'],
 ['left', 'Left edge', 'Move to your comfortable left limit. Keep the same height and distance from the laptop.'],
 ['right', 'Right edge', 'Move to your comfortable right limit. Keep the same height and distance from the laptop.'],
 ['up', 'Upper edge', 'Lift your hand to your comfortable upper limit. Stay centered at the same depth.'],
 ['down', 'Lower edge', 'Lower your hand to your comfortable lower limit. Stay centered at the same depth.'],
 ['near', 'Depth near your body', 'Draw your hand toward your chest as far as you want to control. Stay centered at the same height.'],
 ['far', 'Depth toward the laptop', 'Reach toward the laptop as far as you want to control. Stay centered at the same height.'],
];
let latest = null, displayed = null, wizard = null, enabledIntent = null;
let currentIntent = null;
let busy = false, workerReady = false, stream = null, cameraGeneration = 0;
let frameCount = 0, fpsTime = performance.now(), lastAck = 0, recording = null;
let cameraBusy = false, videoCallback = null, missingSince = null, reportedLoss = false;
let lastHud = 0, roundtrip = '—', saving = null;
$('camera').disabled = true;
const model=await fetch(handView ? '/api/model?view=hand' : '/api/model').then(r=>r.json());
if (model.control_workspace) {
 const {center, lower, upper, vertices, faces} = model.control_workspace;
 const bounds = new T.Box3(new T.Vector3().fromArray(lower), new T.Vector3().fromArray(upper));
 scene.add(new T.Box3Helper(bounds, 0x7daab6));
 if (vertices && faces) {
  const surface = new T.BufferGeometry();
  surface.setAttribute('position', new T.Float32BufferAttribute(vertices.flat(), 3));
  surface.setIndex(faces.flat());
  scene.add(new T.LineSegments(new T.WireframeGeometry(surface),
   new T.LineBasicMaterial({color:0x6d9aa5, transparent:true, opacity:.26})));
  orbit.target.fromArray(center);
  camera.position.copy(orbit.target).add(new T.Vector3(-2.4, .40, 1.35));
  orbit.update();
 }
 if (hand) hand.object.position.fromArray(center);
} else if(model.workspace){
 const {center,directions,radii}=model.workspace;
 const vertices=directions.map((d,i)=>d.map((v,j)=>center[j]+v*radii[i]*.95));
 // The same geodesic faces used by the backend, supplied in model metadata.
 const geometry=new T.BufferGeometry();geometry.setAttribute('position',new T.Float32BufferAttribute(vertices.flat(),3));
 if(model.workspace.faces){geometry.setIndex(model.workspace.faces.flat());scene.add(new T.LineSegments(new T.WireframeGeometry(geometry),new T.LineBasicMaterial({color:0x53616c,transparent:true,opacity:.18})));}
}
const meshes=(model.meshes ?? []).map(m=>{const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(m.vertices,3));g.setIndex(m.faces);g.computeVertexNormals();return g;});
for(const g of model.geoms ?? []){let geometry;
 if(g.type===7)geometry=meshes[g.mesh];else if(g.type===6)geometry=new T.BoxGeometry(...g.size.map(v=>v*2));else if(g.type===0)continue;else geometry=new T.SphereGeometry(g.size[0],16,12);
 const obj=new T.Mesh(geometry,new T.MeshStandardMaterial({color:new T.Color(...g.rgba.slice(0,3)),roughness:.55,metalness:.25}));objects.set(g.id,obj);scene.add(obj);
}
const rotationMatrix = new T.Matrix4();
function transform(o,p,r){o.position.fromArray(p);rotationMatrix.set(r[0],r[1],r[2],0,r[3],r[4],r[5],0,r[6],r[7],r[8],0,0,0,0,1);o.quaternion.setFromRotationMatrix(rotationMatrix);}
function drawState(s) {
 if (hand) {
  transform(hand.object, s.tcp, s.tcp_rotation);
  hand.setHandedness(s.calibration?.hand);
  hand.setOpenness((s.qpos[7] + s.qpos[8]) / .05);
 } else {
  for (const g of s.geoms) {
   const object = objects.get(g.id);
   if (object) transform(object, g.p, g.r);
  }
  tcp.position.fromArray(s.tcp);
 }
 transform(target, s.target, s.rotation);
 target.visible = !hand || Math.hypot(...s.target.map((v, i) => v - s.tcp[i])) > .012;
 updatePID(s);
}

function showMode(s) {
 const online = ws.readyState === WebSocket.OPEN;
 const freshHand = Boolean(stream && s?.tracking && !reportedLoss);
 const fitted = stereoMode ? true : s?.calibrated && s.calibration?.mode === 'box';
 $('enable').disabled = !online || !s || Boolean(wizard) || enabledIntent !== null
  || (!s.enabled && (!fitted || s.calibrating || !freshHand));
 setText('enable', (enabledIntent ?? s?.enabled) ? 'Pause control' : 'Enable control');
 showCalibration(s, online, fitted);
 if (!online) return;
 const needsHand = fitted && !s.enabled && !s.calibrating && !s.error && !freshHand;
 setText('motionStatus', wizard ? 'HOLD: calibrating'
  : needsHand ? (stream ? 'HOLD: show your hand to enable' : 'HOLD: start camera to enable')
   : !fitted && !s?.enabled && !s?.calibrating && !s?.error ? 'HOLD: calibrate your reach'
    : s?.motion_status ?? 'HOLD: waiting for engine');
 if (s?.error) message(s.error);
}

function showCalibration(s, online, fitted) {
 $('calibrate').hidden = stereoMode;
 $('gainControl').hidden = !stereoMode;
 $('calibrate').disabled = !online || !stream || !s || Boolean(wizard) || s.calibrating;
 setText('calibrate', fitted ? 'Recalibrate' : 'Calibrate [Space]');
 $('calGuide').hidden = !wizard;
 if (!wizard) return;
 const [step, title, prompt] = calibrationSteps[wizard.index];
 const waiting = !wizard.started || wizard.attempt !== null;
 const fresh = calibrationCapture.isFresh(performance.now());
 const capture = wizard.capture;
 $('calCapture').disabled = waiting || !fresh || !capture?.anchor;
 $('calCancel').disabled = wizard.attempt !== null;
 $('calProgress').value = Object.keys(wizard.anchors).length;
 setText('calTitle', `${wizard.index + 1} / ${calibrationSteps.length} · ${title}`);
 setText('calText', prompt);
 setText('calPoseHint', step === 'center' ? '' : 'Keep the same wrist tilt as at center so the laptop can see your palm.');
 setText('calError', wizard.error ?? '');
 setText('calHint', wizard.attempt !== null ? 'Checking your reach…'
  : !wizard.started ? 'Starting calibration…'
   : fresh ? capture?.hint ?? 'Hold this pose briefly.' : calibrationCapture.read(performance.now()).hint);
}

function showStats(s, metrics) {
 setText('control', s.ms.toFixed(2));
 setText('servoHz', (s.physics_hz ?? 0).toFixed(0));
 const sigma = s.control_active && Number.isFinite(s.jacobian_sigma_min)
  ? ` / σmin ${s.jacobian_sigma_min.toFixed(3)}` : '';
 setText('solver', `${s.solver_status ?? 'QP'} / ${s.solver_recoveries ?? 0} retries${sigma}`);
 const tilt = s.control_active && s.wrist_correction_rad > .05
  ? ` / wrist Δ${Math.round(s.wrist_correction_rad * 180 / Math.PI)}°` : '';
 setText('reach', stereoMode ? `Spatial gain ${Number($('gain').value).toFixed(1)}×` : s.calibration?.mode === 'box'
  ? `${(s.input_fraction * 100).toFixed(0)}% of calibrated reach${tilt}`
  : 'Awaiting calibration');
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
   if (model.control_workspace?.vertices) {
    // Leave room for the full left-to-right stroke in a narrow split pane.
    camera.fov = T.MathUtils.radToDeg(2 * Math.atan(Math.tan(T.MathUtils.degToRad(21)) / Math.min(1, camera.aspect)));
   }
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

const ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws${handView ? '?view=hand' : ''}`);
function send(command) {
 if (ws.readyState !== WebSocket.OPEN) return false;
 ws.send(JSON.stringify(command));
 recording?.log({type:'input', command});
 return true;
}
ws.onopen = () => { setText('connection', 'LOCAL ENGINE ONLINE'); showCameraButton(); };
ws.onclose = () => {
 enabledIntent = null;
 cancelCalibration(false);
 latest = displayed = null;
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
 syncCalibration(state);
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

function startCalibration() {
 if ($('calibrate').disabled || !send({type:'calibration_start'})) return;
 currentIntent = null;
 enabledIntent = null;
 wizard = {index:0, anchors:{}, started:false, attempt:null, error:null, capture:null,
  previousHand:latest?.calibration?.hand ?? poseTracker.side};
 const session = wizard;
 poseTracker.reset();
 poseTracker.beginCalibration(performance.now());
 calibrationCapture.clear();
 showMode(latest);
 setTimeout(() => {
  if (wizard !== session || wizard.started) return;
  cancelCalibration();
  message('The engine could not start calibration. Check whether another tab is controlling the robot.');
 }, 1500);
}

function cancelCalibration(tellServer = true) {
 if (!wizard) return;
 if (tellServer) send({type:'calibration_cancel'});
 poseTracker.reset();
 poseTracker.side = wizard.previousHand;
 wizard = null;
 calibrationCapture.clear();
}

function syncCalibration(state) {
 if (!wizard) {
  if (state.calibration?.mode === 'box') poseTracker.side = state.calibration.hand ?? null;
  return;
 }
 if (!wizard.started && (state.calibration_owner ?? state.calibrating)) wizard.started = true;
 if (wizard.attempt === null || state.calibration_attempt <= wizard.attempt) return;
 wizard.attempt = null;
 if (state.calibration_error) {
  const {step, message:detail} = state.calibration_error;
  const index = calibrationSteps.findIndex(([key]) => key === step);
  wizard.index = index < 0 ? 0 : index;
  delete wizard.anchors[calibrationSteps[wizard.index][0]];
  wizard.error = detail;
  wizard.capture = null;
  calibrationCapture.clear();
 } else if (state.calibrated && state.calibration?.mode === 'box') {
  poseTracker.finishCalibration();
  wizard = null;
  calibrationCapture.clear();
  message('Calibration ready. Return your hand to center, then enable control.');
 }
}

function captureCalibration() {
 if (!wizard?.started || wizard.attempt !== null) return;
 const [step] = calibrationSteps[wizard.index];
 const capture = calibrationCapture.read(performance.now(), step, step === 'center' ? null : wizard.anchors.center);
 wizard.capture = capture;
 if (!capture.anchor) return;
 wizard.anchors[step] = capture.anchor;
 wizard.error = null;
 wizard.capture = null;
 calibrationCapture.clear();
 const next = calibrationSteps.findIndex(([key]) => !wizard.anchors[key]);
 if (next >= 0) wizard.index = next;
 else {
  wizard.attempt = latest?.calibration_attempt ?? 0;
  send({type:'calibration_fit', anchors:wizard.anchors, hand:capture.hand});
 }
 showMode(latest);
}
function requestEnable(value) {
 if (!send({type:'enable', value, stereo: stereoMode, gain: Number($('gain').value)})) return;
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
 if (moving && ws.readyState === WebSocket.OPEN) message('Control paused. Enable control to resume.');
}
$('gain').addEventListener('input', () => { const gain = Number($('gain').value); setText('gainValue', `${gain.toFixed(1)}×`); send({type:'spatial_gain', gain}); });
$('calibrate').onclick = startCalibration;
$('calCapture').onclick = captureCalibration;
$('calCancel').onclick = () => {
 cancelCalibration();
 showMode(latest);
 message('Calibration canceled. Control is paused.');
};
$('stop').onclick = () => {
 cancelCalibration();
 stop();
 showMode(latest);
};
$('enable').onclick = () => {
 if ($('enable').disabled) return;
 if (latest?.enabled) stop();
 else requestEnable(true);
};
window.addEventListener('keydown', e => {
 if (e.code === 'Escape') { $('stop').click(); return; }
 if (e.code !== 'Space' || e.ctrlKey || e.altKey || e.metaKey) return;
 const focused = e.target instanceof Element && e.target.closest('button, a, input, select, textarea');
 if (focused && !['calibrate', 'calCapture'].includes(focused.id)) return;
 e.preventDefault();
 if (e.repeat) return;
 if (stereoMode) return;
 if (wizard) captureCalibration();
 else startCalibration();
});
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
 handleTracking(data);
};

function handleTracking(data) {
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
  : data.stereo && !data.position ? {status:'STEREO DEPTH UNAVAILABLE', pose:null}
  : poseTracker.update(data, data.stereo ? data.width / data.height : video.videoWidth / video.videoHeight, data.stereo ? data.position : null);
 if (result.pose) {
  missingSince = null;
  reportedLoss = false;
  send({type:'pose', ...result.pose, hand:poseTracker.last.side, clutch:false, sent:data.sent});
 } else {
  missingSince ??= data.sent;
  if (!reportedLoss && data.sent - missingSince >= 50) {
   send({type:'tracking_lost'});
   reportedLoss = true;
  }
 }
 if (wizard?.started && wizard.attempt === null) {
  calibrationCapture.update(result.pose, data.sent, poseTracker.last?.side, result.status);
  const [step] = calibrationSteps[wizard.index];
  wizard.capture = calibrationCapture.read(performance.now(), step, step === 'center' ? null : wizard.anchors.center);
 }
 recording?.log({type:'tracking', frame_ms:data.sent, video_time:data.videoTime, inference_ms:data.ms,
  status:result.status, landmarks:data.landmarks, world:data.world, handedness:data.handedness, error:data.error});
 setText('inference', data.ms?.toFixed(1) ?? '—');
 setHandStatus(result.status, Boolean(result.pose));
 if (!data.stereo) drawHand(data.landmarks?.[0]);
}

window.addEventListener('message', event => {
 if (!stereoMode || !stream || event.origin !== 'http://127.0.0.1:8765' || event.source !== $('stereoFrame').contentWindow || event.data?.type !== 'stereo-pose') return;
 const d = event.data;
 const age = Date.now() - d.receivedAt;
 if (!Number.isFinite(age) || age < 0 || age > 90) return;
 stereoFrameAt = performance.now();
 const sent = performance.now() - age;
 handleTracking({...d.trackingResult, type: 'result', stereo:true, position:d.position, width:d.width, height:d.height, sent, generation:cameraGeneration});
});
setInterval(() => {
 if (stereoMode && stream && performance.now() - stereoFrameAt > 120 && !reportedLoss) {
  reportedLoss = true; send({type:'tracking_lost'}); setHandStatus('STEREO FRAME LOST');
 }
}, 50);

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
 setText('camera', stream ? 'Stop camera' : saving ? 'Saving…' : stereoMode ? 'Start iPhone stereo' : 'Start camera');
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
 // Log pause and calibration cancellation before finalizing the session.
 cancelCalibration();
 stop();
 recording = null;
 // Stop MediaRecorder before ending its source tracks to flush its final chunk.
 saving = session ? session.stop().finally(() => { saving = null; showCameraButton(); }) : null;
 if (stereoMode) { $('stereoFrame').src = 'about:blank'; $('stereoFrame').hidden = true; }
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
 message('Camera off. Start it when you are ready to calibrate or steer.');
 showCameraButton();
 showMode(latest);
 return saving;
}
async function startCamera() {
 if (stereoMode) {
  if (!workerReady || ws.readyState !== WebSocket.OPEN) throw Error('The local engine is unavailable');
  send({type:'stereo_setup'});
  poseTracker.reset();
  stream = {getTracks: () => []}; cameraGeneration++; stereoFrameAt = 0; reportedLoss = true;
  $('stereoFrame').hidden = false; $('stereoFrame').src = 'http://127.0.0.1:8765/stereo?embed=1';
  $('empty').style.display = 'none'; setHandStatus('WAITING FOR IPHONE');
  message('iPhone stereo: show your hand, then enable control. Your current hand pose becomes the reference.');
  showMode(latest); return;
 }
 const active = await navigator.mediaDevices.getUserMedia({
  video:{width:{ideal:640}, height:{ideal:480}, frameRate:{ideal:120}}, audio:false
 });
 const session = new DebugRecording(text => setText('recordingStatus', text), () => {
  if (stream === active) stopCamera().catch(e => message(e.message));
 });
 try {
  if (!workerReady || ws.readyState !== WebSocket.OPEN) throw Error('The local engine is unavailable');
  await session.start(active, handView ? 'hand' : 'robot');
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
  message(latest?.calibrated && latest.calibration?.mode === 'box'
   ? 'Recording locally. Show your hand, then enable control.'
   : 'Recording locally. Press Space or select Calibrate to set your reach.');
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
$('viewLink').addEventListener('click', async event => {
 if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
 if (!stream && !saving && !cameraBusy) return;
 event.preventDefault();
 if (cameraBusy && !stream && !saving) return;
 const destination = event.currentTarget.href;
 await stopCamera();
 location.assign(destination);
});
window.addEventListener('pagehide', () => { stopCamera().catch(() => {}); });
