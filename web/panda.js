// The block task's hand pipeline (StereoHandControl, or the mouse) driving a
// simulated Panda. Instead of drawing a hand at the filtered pose, the pose is
// sent to panda_server.py as the gripper target, and the streamed scene is drawn.
import {
 AgXToneMapping, BoxGeometry, BufferAttribute, BufferGeometry, Color, CylinderGeometry, DirectionalLight,
 HemisphereLight, MathUtils, Matrix4, Mesh, MeshBasicMaterial, MeshStandardMaterial, PCFShadowMap, PerspectiveCamera,
 Plane, PlaneGeometry, Quaternion, Raycaster, RingGeometry, Scene, SphereGeometry, SRGBColorSpace, Vector2,
 Vector3, WebGLRenderer,
} from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {FRAME_MAX_AGE_MS, palmDownRotation} from './stereo-hand-control.js';
import {CamTeleopControl, poseFromPacket} from './camteleop-control.js';
import {CamTeleopTeleop, DEFAULTS as CAMTELEOP_DEFAULTS, FRAME_LABELS} from './camteleop-teleop.js';
import {CALIBRATION_STEPS, MotionCalibration, truePitch} from './motion-calibration.js';

const element = id => document.getElementById(id);
const text = (id, value) => {
 const node = element(id);
 if (node.textContent !== value) node.textContent = value;
};
const receiver = 'http://127.0.0.1:8765';
// One sim process per port; `?port=8002` lets several tasks stay open in separate tabs.
const port = Number(new URLSearchParams(location.search).get('port')) || 8001;
const HAND_PAGE = '__hand';
// The cam-teleop tracker (github.com/matteopaz/cam-teleop) as a second source of hand poses: its own preview page,
// and camteleop_relay.py, which passes its poses on to this page.
// The tracker's own page and the relay; `?tracker=` and `?relay=` give other ports (for a second set of servers).
const portParameter = (name, usual) => Number(new URLSearchParams(location.search).get(name)) || usual;
const CAMTELEOP_PAGE = `http://127.0.0.1:${portParameter('tracker', 8767)}/`;
const CAMTELEOP_RELAY = `ws://127.0.0.1:${portParameter('relay', 8768)}/ws`;
const CAMTELEOP_MAX_AGE_MS = 400;  // a pose older than this (a tab that was asleep, a stalled tracker) is dropped
const INPUT_KEY = 'panda-input';
const HAND_INPUTS = ['phone', 'camteleop'];
// With the CamTeleop source, which pipeline runs after the tracker: 'full' is cam-teleop's own hand-to-gripper
// mapping (camteleop-teleop.js) and arm controller (camteleop_control.py in the sim); 'ours' is this page's
// Calibrate, range matching and fingers mapping into our controller.
const PIPELINE_KEY = 'panda-camteleop-pipeline';
let pipeline = localStorage.getItem(PIPELINE_KEY) === 'ours' ? 'ours' : 'full';
const camFull = () => input === 'camteleop' && pipeline === 'full';
const teleop = new CamTeleopTeleop();
// Full pipeline: whether control is on, when a tracked hand was last seen, the newest target, and Recenter's
// progress ('asked' until the sim reports it under way, then 'moving' until it reports it done).
let fullEnabled = false, fullSeen = -Infinity, fullGoal = null, recentering = null, recenterAt = 0;
// The tracker's own workspace calibration, run from here through the relay: its stage ('center': hold the hand flat
// at the middle, 'forward': after moving it forward; null when not calibrating) and what it last said.
let trackerStage = null, trackerNote = '', trackerFrame = null;
function trackerCalibration(action) {
 if (relay?.readyState !== WebSocket.OPEN) { trackerNote = 'The relay is not connected (npm run camteleop).'; return; }
 relay.send(JSON.stringify({action, stage: trackerStage}));
}
const toolPose = () => ({position: eef.clone(), orientation: wxyz(state.eef.q)});
const zeroPose = () => ({position: home.clone(), orientation: wxyz(state.home.q)});
const wxyz = ([w, x, y, z]) => new Quaternion(x, y, z, w);
// The sim runs cam-teleop's controller for the full pipeline and its default one otherwise. Asked for when this
// page's choice changes, not continuously, so two open pages do not fight over it.
function syncController() {
 if (!state) return;
 const full = camFull();
 if (full ? state.controller !== 'camteleop' : state.controller === 'camteleop') send({type: 'controller', name: full ? 'camteleop' : null});
}
function recenterArm() {
 if (!camFull() || !state || state.controller !== 'camteleop') return;
 teleop.recenter();
 fullGoal = null;
 recentering = 'asked';
 recenterAt = performance.now();
 send({type: 'recenter'});
}
let wantedTask = new URLSearchParams(location.search).get('task');
const simulator = `ws://127.0.0.1:${port}/ws`;
const preview = element('stereoFrame');
// The cam-teleop preview: one picture after another, the next one asked for PREVIEW_MS after the last arrived,
// and only while the panel is open and the tab is showing.
const camPreview = element('camPreview');
const PREVIEW_MS = 200;
let previewTimer = null;
function nextPreview() {
 clearTimeout(previewTimer);
 previewTimer = null;
 if (input !== 'camteleop' || document.hidden || element('previewBody').hidden) return;
 camPreview.src = CAMTELEOP_PAGE + 'camera.jpg?' + Date.now();
}
camPreview.onload = () => { previewTimer = setTimeout(nextPreview, PREVIEW_MS); };
camPreview.onerror = () => { previewTimer = setTimeout(nextPreview, 1500); };
const viewport = element('simulation');

const scene = new Scene();
scene.up.set(0, 0, 1);
scene.background = new Color(0x18232b);
const renderer = new WebGLRenderer({antialias: true});
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.outputColorSpace = SRGBColorSpace;
renderer.toneMapping = AgXToneMapping;
renderer.toneMappingExposure = 1.1;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = PCFShadowMap;
viewport.prepend(renderer.domElement);
const camera = new PerspectiveCamera(46, 1, .05, 30);
camera.up.set(0, 0, 1);
const orbit = new OrbitControls(camera, renderer.domElement);
orbit.enablePan = false;
orbit.minDistance = .6;
orbit.maxDistance = 3.2;
orbit.maxPolarAngle = Math.PI / 2 - .05;

const ambient = new HemisphereLight(0xe3edfd, 0x716454, 1.5);
ambient.position.set(0, 0, 1);
const key = new DirectionalLight(0xffe1c1, 2.4);
key.castShadow = true;
key.shadow.mapSize.set(2048, 2048);
Object.assign(key.shadow.camera, {left: -1.1, right: 1.1, top: 1.1, bottom: -1.1, near: .3, far: 5});
key.shadow.bias = -.0002;
key.shadow.normalBias = .003;
const fill = new DirectionalLight(0xb9d9ff, .7);
scene.add(ambient, key, key.target, fill);

new ResizeObserver(([entry]) => {
 const {width, height} = entry.contentRect;
 if (!width || !height) return;
 renderer.setSize(width, height, false);
 camera.aspect = width / height;
 camera.updateProjectionMatrix();
}).observe(viewport);

// Target marker: where the gripper is being asked to go.
const targetDot = new Mesh(new SphereGeometry(.009, 20, 14), new MeshBasicMaterial({
 color: 0xff2a1f, transparent: true, opacity: .9, depthTest: false,
}));
const targetRing = new Mesh(new RingGeometry(.021, .024, 40), new MeshBasicMaterial({
 color: 0xf3fff0, transparent: true, opacity: .7, depthWrite: false,
}));
targetDot.renderOrder = 2;
targetDot.visible = targetRing.visible = false;
scene.add(targetDot, targetRing);

let model = null;
let state = null;
let stateAt = -Infinity;
let socket = null;
let motion = null;
let geoms = [];
const ARM_OPACITY = .18;
const home = new Vector3();
const eef = new Vector3();

let input = null;
let lastFrame = -Infinity;
let frameTimes = [];
let feedStatus = null;
let darkCamera = null;
// cam-teleop: the relay's socket, the frame its poses are in (it changes when the tracker's workspace is
// calibrated again), and how old the newest pose was when it arrived.
let relay = null, camFrame = null, camAge = null;
let mouseOpen = true;
const mouseGrip = new Vector3();
const ray = new Raycaster();
const pointer = new Vector2();
const plane = new Plane(new Vector3(0, 0, 1), 0);
const intersection = new Vector3();
let pointerKnown = false;
let mouseYaw = 0;
const vertical = new Vector3(0, 0, 1);

function geometryFor(geom, buffer) {
 const [a, b, c] = geom.size;
 if (geom.type === 7) {
  const mesh = model.meshes[geom.mesh];
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(new Float32Array(buffer, 12 * mesh.vertex, 3 * mesh.vertices), 3));
  geometry.setIndex(new BufferAttribute(new Uint32Array(buffer, 12 * mesh.face, 3 * mesh.faces), 1));
  geometry.computeVertexNormals();
  return geometry;
 }
 if (geom.type === 6) return new BoxGeometry(2 * a, 2 * b, 2 * c);
 if (geom.type === 5) return new CylinderGeometry(a, a, 2 * b, 28).rotateX(Math.PI / 2);
 if (geom.type === 2) return new SphereGeometry(a, 24, 16);
 if (geom.type === 0) return new PlaneGeometry(2 * (a || 10), 2 * (b || 10));
 // Capsules and ellipsoids are approximated; robosuite's visual geoms rarely use them.
 if (geom.type === 3) return new CylinderGeometry(a, a, 2 * b, 20).rotateX(Math.PI / 2);
 return new SphereGeometry(a, 16, 12);
}

function build(buffer) {
 for (const {mesh} of geoms) { scene.remove(mesh); mesh.geometry.dispose(); mesh.material.dispose(); }
 geoms = model.geoms.map(geom => {
  const robot = geom.body.startsWith('robot') || geom.body.startsWith('gripper');
  // Everything of the robot except the two fingers: arm links, stand and the gripper's body.
  const ghost = (robot || geom.body.startsWith('fixed_mount')) && !geom.body.endsWith('finger');
  const material = new MeshStandardMaterial({
   color: new Color().setRGB(...geom.rgba.slice(0, 3), SRGBColorSpace),
   roughness: robot ? .42 : .7, metalness: robot ? .25 : 0,
   // The robot is drawn as a faint ghost apart from its fingers, so it does not hide them or the objects.
   transparent: ghost || geom.rgba[3] < 1, opacity: ghost ? ARM_OPACITY * geom.rgba[3] : geom.rgba[3],
   depthWrite: !ghost,
  });
  const mesh = new Mesh(geometryFor(geom, buffer), material);
  mesh.castShadow = geom.type !== 0 && geom.body !== 'world' && !ghost;
  if (ghost) mesh.renderOrder = 1;  // after the opaque scene, so what is behind the arm shows through
  mesh.receiveShadow = true;
  scene.add(mesh);
  return {mesh, name: model.blocks[geom.body]};
 });
 home.set(...model.home.p);
 key.position.set(home.x - .5, .7, model.table_z + 1.6);
 key.target.position.set(home.x + .1, 0, model.table_z);
 fill.position.set(home.x + .8, -.9, model.table_z + .9);
 // Operator's view: behind the arm's shoulder, looking away along +X like the block task.
 camera.position.set(home.x - .95, -.8, model.table_z + 1.2);
 orbit.target.set(home.x + .16, .02, model.table_z + .04);
 orbit.update();
 orbit.saveState();
 // The control for both hand sources: cam-teleop's poses enter it through ingestPose, the phone's through ingest.
 motion = new CamTeleopControl(home, element('gain').valueAsNumber);
 // The gripper is toggled with the space bar for now (user, 2026-12-01): the pinch opened and closed on its own
 // while the hand moved. 'pinch' brings the hand gesture back.
 motion.gripGesture = 'key';
 // As at 20:33 on 2026-11-30 ("the red dot tracking is perfect"): when stereo depth drops, hold the last depth 2 s.
 motion.depthHoldMs = 2000;
 // Hand filtering is the control's stock one (user, 2026-12-01 00:10: "go back to old perception"). The
 // heavier smoothing, speed caps, line-of-sight correction and 2 s depth hold are options on the control, off.
 loadCalibration();
 const select = element('task');
 // The last entry is not a robot task: it opens the Hand workspace page (floating hand and blocks).
 select.replaceChildren(...model.tasks.map(({name, label}) => new Option(label, name)),
  new Option('Hand (no robot)', HAND_PAGE));
 // Arriving from the Hand page with ?task=Name: switch to that task once.
 if (wantedTask && wantedTask !== model.task && model.tasks.some(({name}) => name === wantedTask)) {
  send({type: 'task', name: wantedTask});
 }
 wantedTask = null;
 select.value = model.task;
 select.disabled = false;
 if (!input) {
  const wanted = new URLSearchParams(location.search).get('source') ?? localStorage.getItem(INPUT_KEY);
  setInput(HAND_INPUTS.includes(wanted) ? wanted : 'phone');
 }
}

// A new episode starts with the gripper back at its reset pose, so the hand
// mapping starts over too; otherwise the arm would race back to the old target.
function restart() {
 if (!motion) return;
 // The start pose is randomized per episode on the benchmark tasks.
 home.set(...state.home.p);
 // With a calibration, the hand's rest point is this pose.
 motion.center.copy(home);
 applyRanges();  // the arm's range depends on where this episode starts
 plane.constant = -(state.table_z + .02);
 mouseYaw = 0;
 motion.enabled = motion.started = false;
 motion.renderPosition.copy(home);
 motion.renderVelocity.set(0, 0, 0);
 motion.renderRotation.copy(palmDownRotation).multiply(gripToFingers);  // fingers down = gripper down
 gripSpin = 0;
 pitchForward = false; pitchSince = null; pitchSmooth = 0;
 steadyStarted = false;
 motion.gripOpen = mouseOpen = true;
 mouseGrip.copy(home);
 pointerKnown = false;
 fullEnabled = false;
 fullGoal = recentering = null;
 teleop.reset();
}

function apply(next) {
 const fresh = !state || next.epoch !== state.epoch;
 state = next;
 stateAt = performance.now();
 if (fresh) restart();
 if (recentering === 'asked' && state.recentering) recentering = 'moving';
 else if (recentering && !state.recentering && (recentering === 'moving' || stateAt - recenterAt > 1000)) recentering = null;
 const poses = state.poses;
 for (let i = 0; i < geoms.length; i++) {
  const mesh = geoms[i].mesh, o = 7 * i;
  mesh.position.set(poses[o], poses[o + 1], poses[o + 2]);
  mesh.quaternion.set(poses[o + 4], poses[o + 5], poses[o + 6], poses[o + 3]);
 }
 eef.set(...state.eef.p);
}

function connect() {
 const ws = new WebSocket(simulator);
 ws.binaryType = 'arraybuffer';
 let pending = null;
 ws.onmessage = event => {
  if (typeof event.data !== 'string') {
   model = pending;
   state = null;
   build(event.data);
   apply(model);
   socket = ws;
   syncController();
   return;
  }
  const message = JSON.parse(event.data);
  if (message.type === 'model') pending = message;
  else if (message.type === 'state' && socket === ws) apply(message);
 };
 ws.onclose = () => {
  if (socket === ws) socket = null;
  if (motion) motion.enabled = false;
  setTimeout(connect, 1000);
 };
}

const send = message => { if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(message)); };

// What changes on the page with the pipeline: the controls shown, the gain's starting value, the sim's controller.
let gainBeforeFull = null;
function showPipeline() {
 const full = camFull(), gain = element('gain');
 element('pipelineControl').hidden = input !== 'camteleop';
 element('wristControl').hidden = !full;
 element('camPipeline').value = pipeline;
 if (full && gainBeforeFull === null) {
  gainBeforeFull = gain.value;
  gain.value = localStorage.getItem('panda-camteleop-gain') ?? CAMTELEOP_DEFAULTS.workspaceGain;
 } else if (!full && gainBeforeFull !== null) {
  gain.value = gainBeforeFull;
  gainBeforeFull = null;
 }
 gain.dispatchEvent(new Event('input'));
 fullEnabled = false;
 fullGoal = recentering = null;
 teleop.reset();
 syncController();
}

function setInput(next) {
 if (input === next) return;
 send({type: 'hold'});
 motion?.resetTracking();
 input = next;
 lastFrame = -Infinity;
 frameTimes = [];
 feedStatus = darkCamera = null;
 pointerKnown = false;
 if (state) { mouseGrip.copy(eef); mouseOpen = !state.closed; }
 viewport.dataset.mouse = String(next === 'mouse');
 orbit.enabled = next !== 'mouse';
 for (const mode of [...HAND_INPUTS, 'mouse'])
  element(mode + 'Mode').setAttribute('aria-pressed', String(next === mode));
 for (const id of ['previewPanel', 'gainControl', 'phoneActions']) element(id).hidden = next === 'mouse';
 element('refocus').hidden = next !== 'phone';
 text('previewTitle', next === 'camteleop' ? 'CamTeleop preview' : 'iPhone preview');
 // cam-teleop's own page runs a second arm simulation and renderer; embedding it slowed this page and the
 // tracker. Its preview here is the tracker's annotated camera picture, fetched a few times a second.
 preview.src = next === 'phone' ? receiver + '/stereo?embed=1' : 'about:blank';
 // The cam-teleop tracker's hand model runs on this computer's GPU: measured, this page's full-resolution 60 fps
 // picture doubled the tracker's time per frame (about 170 ms against 87). With that source the picture is drawn
 // at one pixel per CSS pixel and every other frame.
 renderer.setPixelRatio(next === 'camteleop' ? 1 : Math.min(devicePixelRatio, 2));
 preview.hidden = next === 'camteleop';
 camPreview.hidden = next !== 'camteleop';
 if (next === 'camteleop') nextPreview();
 if (next !== 'mouse') {
  // Each hand source has its own calibration: their poses are in different frames.
  localStorage.setItem(INPUT_KEY, next);
  calibrating = null;
  calibrationNote = '';
  loadCalibration();
 }
 if (next === 'camteleop') connectRelay();
 else if (relay) { const old = relay; relay = null; old.close(); }
 showPipeline();
 text('controlsHint', camFull() ? 'Space or G closes and opens the gripper. R sends the arm back to its start. Esc pauses.'
  : next !== 'mouse'
  ? 'Press the space bar to close the gripper, and again to open it. Esc pauses.'
  : 'Move to aim. Click to close or open the gripper. Scroll up to lift. Q and E turn the gripper.');
 if (next === 'mouse') orbit.reset();
}

function aimMouse() {
 if (!pointerKnown || !state) return;
 ray.setFromCamera(pointer, camera);
 if (!ray.ray.intersectPlane(plane, intersection)) return;
 mouseGrip.x = MathUtils.clamp(intersection.x, ...state.limits.x);
 mouseGrip.y = MathUtils.clamp(intersection.y, ...state.limits.y);
}

function updatePointer(event) {
 const bounds = renderer.domElement.getBoundingClientRect();
 pointer.set(2 * (event.clientX - bounds.left) / bounds.width - 1,
  1 - 2 * (event.clientY - bounds.top) / bounds.height);
 pointerKnown = true;
 aimMouse();
}
renderer.domElement.addEventListener('pointermove', event => {
 if (input === 'mouse') updatePointer(event);
});
renderer.domElement.addEventListener('pointerdown', event => {
 if (input !== 'mouse' || event.button !== 0) return;
 updatePointer(event);
 mouseOpen = !mouseOpen;
});
renderer.domElement.addEventListener('wheel', event => {
 if (input !== 'mouse' || !state) return;
 event.preventDefault();
 const pixels = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? 100 : 1);
 mouseGrip.z = MathUtils.clamp(mouseGrip.z - pixels * .00045, ...state.limits.z);
 updatePointer(event);
}, {passive: false});

// While calibrating, each new measured hand position goes to the calibration.
function sampleCalibration(now) {
 if (!calibrating || !motion.positionAt(now)) return;
 const sample = motion.position.latest;
 // Only measured depth counts here: an estimated or held depth would bend the axes.
 const fingers = motion.rotation.recent(now) ? fingersNow.set(0, 1, 0).applyQuaternion(motion.rotation.latest.value) : null;
 if (sample.source === 'stereo' && sample.time !== calibrating.lastTime &&
     calibrating.push(sample.value, calibrating.lastTime = sample.time, fingers) &&
     calibrating.done) finishCalibration();
}

// cam-teleop's poses, from the relay. They arrive already filtered and measured in metres, so each one goes
// straight into the control; from there on the page treats it as it treats the phone's.
function connectRelay() {
 if (relay || input !== 'camteleop') return;
 const ws = relay = new WebSocket(CAMTELEOP_RELAY);
 ws.onmessage = event => {
  if (relay !== ws || input !== 'camteleop' || !motion) return;
  const packet = JSON.parse(event.data);
  const now = performance.now();
  if (packet.calibration) {
   const {stage, message, error} = packet.calibration;
   if (error) { trackerNote = error; return; }
   trackerStage = stage === 'center' || stage === 'forward' ? stage : null;
   trackerNote = stage === 'ready' ? (message || 'Workspace calibrated.') + ' Enable control: your hand there is the gripper at its start.'
    : message || (stage === 'center' ? 'Center your hand flat, palm down, then press Space.' : stage === 'forward' ? 'Move forward, then press Space.' : '');
   return;
  }
  feedStatus = packet.status;
  if (packet.status !== 'no_tracker') lastFrame = now;
  if (camFull()) {
   // cam-teleop's own mapping takes the packet as it is.
   if (packet.status === 'tracking') {
    fullSeen = now;
    trackerFrame = packet.frame;
    camAge = Number.isFinite(packet.age_ms) ? packet.age_ms : null;
    frameTimes.push(now);
   }
   if (fullEnabled && !recentering && state && state.controller === 'camteleop') {
    teleop.observe(packet, now, packet.published_age_ms ?? packet.age_ms, toolPose(), zeroPose());
   }
   return;
  }
  const pose = poseFromPacket(packet);
  if (!pose) return;
  camAge = Number.isFinite(packet.age_ms) ? packet.age_ms : null;
  if (camAge > CAMTELEOP_MAX_AGE_MS) return;
  if (pose.frame !== camFrame) {
   // The tracker's frame changed (its workspace was calibrated, or cleared): poses from before no longer
   // compare with these, and neither does a calibration made in the old frame.
   camFrame = pose.frame;
   pause();
   motion.resetTracking();
   calibrating = null;
   loadCalibration();
   calibrationNote = calibration ? calibrationNote : '';
  }
  motion.ingestPose(pose, now);
  frameTimes.push(now);
  sampleCalibration(now);
 };
 ws.onclose = () => {
  if (relay === ws) relay = null;
  if (input === 'camteleop') setTimeout(connectRelay, 1000);
 };
}

window.addEventListener('message', event => {
 if (input !== 'phone' || !motion || event.origin !== receiver || event.source !== preview.contentWindow ||
     event.data?.type !== 'stereo-pose') return;
 const now = performance.now();
 const frame = event.data;
 const age = Date.now() - frame.receivedAt;
 if (!Number.isFinite(age) || age < 0 || age > 1000) return;
 lastFrame = now;
 feedStatus = frame.trackingStatus;
 darkCamera = frame.darkCamera;
 if (age > FRAME_MAX_AGE_MS) return;
 motion.ingest(frame, now - age);
 frameTimes.push(now);
 sampleCalibration(now);
});

// Pausing stops the arm where it is and leaves the gripper as it was, so a
// held block is not dropped.
function pause() {
 if (motion) motion.enabled = false;
 pointerKnown = false;
 fullEnabled = false;
 fullGoal = null;
 teleop.hold();
 send({type: 'hold'});
}
element('phoneMode').onclick = () => setInput('phone');
element('camteleopMode').onclick = () => setInput('camteleop');
element('mouseMode').onclick = () => setInput('mouse');
element('togglePreview').onclick = () => {
 const body = element('previewBody');
 body.hidden = !body.hidden;
 element('togglePreview').setAttribute('aria-expanded', String(!body.hidden));
 text('togglePreview', body.hidden ? 'Show' : 'Hide');
 nextPreview();
};
element('enable').onclick = () => {
 if (!motion || !state) return;
 if (camFull()) {
  if (fullEnabled) return pause();
  syncController();
  teleop.hold();  // take the hand up from where the gripper is now
  motion.gripOpen = !state.closed;
  fullEnabled = true;
  return;
 }
 if (motion.enabled) return pause();
 // Resume from where the gripper actually is, and keep its current grip.
 motion.renderPosition.copy(eef);
 if (motion.enable(performance.now())) {
  motion.gripOpen = !state.closed;
  // Start from the hand's orientation right now, not from the one left over from before the pause or from
  // Recenter (which would swing the arm toward that old pose first).
  motion.renderRotation.copy(motion.rotation.latest.value).premultiply(motion.cameraToWorkspace);
 }
};
// Calibration by moving the hand: rest, then reach forward, up, down, left and right. It replaces Recenter.
let calibrating = null, calibrationNote = '';
const fingersNow = new Vector3(), pitchAxis = new Vector3(), pitchFix = new Quaternion();
const straightDown = new Vector3(0, 0, -1);
// Turns a hand rotation (workspace frame) so its fingers sit at their true angle from straight down, using the
// tracker's readings at the three calibration poses; the fingers stay in the same vertical plane, and the
// hand's roll and heading are untouched.
// Pitch is two-state (user, 2026-12-01 late): the gripper points straight down or level, forward, and moves
// smoothly between the two. Measured live with continuous pitch: the command jumped up to 50 degrees in a tick
// and the arm could not follow. A flat hand pointing at the phone is the pose the tracker reads worst, so the
// state does not rest on single readings there: it changes only on a steady reading (longer to go back down
// than to go forward), there is a wide band in between where nothing changes, and it is held while the hand
// is not tracked.
// Off (user, 2026-12-02: "take away binary pitch the roll is weird now"): pitch follows the fingers continuously.
const PITCH_BINARY = false;
const PITCH = {forwardAbove: 60, downBelow: 32, forwardMs: 150, downMs: 300, seconds: .22};
let pitchForward = false, pitchSince = null, pitchSmooth = 0;
// Roll (the hand's turn about its own fingers) is smoothed more than the rest (user, 2026-12-02: "filter roll a
// bit, it is quite noisy"). The fingers' direction passes through untouched; only the turn about it is eased,
// with this time constant, so pitch, heading and position respond as before.
const ROLL_SECONDS = .25;
const steadyRotation = new Quaternion(), rollSwing = new Quaternion(), rollTwist = new Quaternion();
const steadyFingers = new Vector3(), rollError = new Quaternion();
let steadyStarted = false;
function steadyRoll(rotation, dt) {
 if (!steadyStarted) { steadyRotation.copy(rotation); steadyStarted = true; return rotation; }
 // Carry the smoothed hand over to the new fingers direction by the shortest turn (which adds no roll) ...
 fingersNow.set(0, 1, 0).applyQuaternion(rotation);
 steadyFingers.set(0, 1, 0).applyQuaternion(steadyRotation);
 steadyRotation.premultiply(rollSwing.setFromUnitVectors(steadyFingers, fingersNow));
 // ... then what is left between it and the new reading is a turn about the fingers: take part of it.
 rollError.copy(rotation).multiply(steadyRotation.clone().invert());
 let angle = 2 * Math.atan2(rollError.x * fingersNow.x + rollError.y * fingersNow.y + rollError.z * fingersNow.z, rollError.w);
 if (angle > Math.PI) angle -= 2 * Math.PI;
 if (angle < -Math.PI) angle += 2 * Math.PI;
 steadyRotation.premultiply(rollTwist.setFromAxisAngle(fingersNow, angle * (1 - Math.exp(-dt / ROLL_SECONDS)))).normalize();
 return rotation.copy(steadyRotation);
}
function updatePitch(now, dt, rotation, tracked) {
 if (calibration?.pitch && tracked) {
  fingersNow.set(0, 1, 0).applyQuaternion(rotation);
  const reading = truePitch(Math.acos(MathUtils.clamp(-fingersNow.z, -1, 1)) * 180 / Math.PI, calibration.pitch);
  const wantsChange = pitchForward ? reading < PITCH.downBelow : reading > PITCH.forwardAbove;
  if (!wantsChange) pitchSince = null;
  else {
   pitchSince ??= now;
   if (now - pitchSince >= (pitchForward ? PITCH.downMs : PITCH.forwardMs)) {
    pitchForward = !pitchForward;
    pitchSince = null;
   }
  }
 } else pitchSince = null;
 pitchSmooth += ((pitchForward ? 90 : 0) - pitchSmooth) * (1 - Math.exp(-dt / PITCH.seconds));
}
// Off (user, 2026-12-02: "go back to the iteration before"): the hand's rotation is used as the tracker reads it.
const PITCH_CORRECTION = false;
function correctPitch(rotation) {
 if (!PITCH_CORRECTION || !calibration?.pitch) return rotation;
 fingersNow.set(0, 1, 0).applyQuaternion(rotation);
 const measured = Math.acos(MathUtils.clamp(-fingersNow.z, -1, 1)) * 180 / Math.PI;
 pitchAxis.crossVectors(straightDown, fingersNow);
 if (pitchAxis.lengthSq() < 1e-6) pitchAxis.set(1, 0, 0).applyQuaternion(rotation);  // fingers vertical: tip about the knuckle line
 pitchFix.setFromAxisAngle(pitchAxis.normalize(), ((PITCH_BINARY ? pitchSmooth : truePitch(measured, calibration.pitch)) - measured) * Math.PI / 180);
 return rotation.premultiply(pitchFix);
}
// Bumped when the calibration's meaning changes, so an older saved one is not reused.
const CALIBRATION_VERSION = 5;
const CALIBRATION_KEY = 'panda-motion-calibration';
// What a calibration measures: the camera-to-workspace rotation, the hand's rest point, and how far the hand
// reached from rest in each direction (metres). The gains are NOT stored: they are worked out from these and
// the arm's range from wherever the current episode starts, so the hand's full reach is always the arm's full
// reach, also from a paired start that differs from the start the calibration was made at.
let calibration = null, pitchNote = '';
const calibrationKey = () => input === 'camteleop' ? CALIBRATION_KEY + '-camteleop' : CALIBRATION_KEY;
// Take up the saved calibration of the current hand source, or none. A cam-teleop calibration only holds in the
// tracker frame it was made in.
function loadCalibration() {
 calibration = null;
 try {
  const saved = JSON.parse(localStorage.getItem(calibrationKey()));
  if (saved?.version === CALIBRATION_VERSION && (input !== 'camteleop' || saved.frame === camFrame)) {
   calibration = {rotation: new Quaternion().fromArray(saved.q), rest: new Vector3().fromArray(saved.rest), hand: saved.hand,
    pitch: saved.pitch ?? null};
  }
 } catch { /* no usable saved calibration */ }
 if (calibration) applyRanges(); else motion?.clearCalibration();
}
const WORK_SIDE = Infinity, WORK_UP = Infinity;  // no extra limit: the arm's whole box (limits of .30 were tried and withdrawn)
function armReach() {
 // How far the arm can go from its start pose: forward as far as a straight-down gripper reaches at this height,
 // back to the near edge, and up, down and sideways to the edges of its box.
 const {x, y, z} = state.limits;
 return {
  // Sideways and upward the arm's box is far bigger than any task needs (50 cm each side, 50 cm up): matching
  // the hand's reach to all of it sent the arm into its corners, where it folds against its joint stops.
  // WORK_SIDE and WORK_UP keep the mapped range to the working area over the table.
  forward: state.reach.forward_x - home.x, back: home.x - x[0],
  up: Math.min(z[1] - home.z, WORK_UP), down: home.z - z[0],
  left: Math.min(y[1] - home.y, WORK_SIDE), right: Math.min(home.y - y[0], WORK_SIDE),
 };
}
// Match the hand's reach to the arm's from the current start: each direction gets its own gain, so the hand's
// extreme that way is the arm's extreme that way (the price is a change of gain at the rest point).
function applyRanges() {
 if (!calibration || !state || !motion) return;
 const arm = armReach(), hand = calibration.hand;
 const gain = (armRange, handRange) => MathUtils.clamp(Math.max(armRange, .02) / Math.max(handRange, .02), .3, 8);
 // The calibration has no backward reach: behind the rest point the forward gain is used.
 const forward = gain(arm.forward, hand.forward);
 motion.calibrate(calibration.rotation, new Vector3(forward, gain(arm.left, hand.left), gain(arm.up, hand.up)),
  new Vector3(forward, gain(arm.right, hand.right), gain(arm.down, hand.down)), calibration.rest, null);
 const cm = value => Math.round(100 * value);
 calibrationNote = `Your reach → the arm's: forward ${cm(hand.forward)} → ${cm(arm.forward)} cm, ` +
  `left ${cm(hand.left)} → ${cm(arm.left)}, right ${cm(hand.right)} → ${cm(arm.right)}, ` +
  `up ${cm(hand.up)} → ${cm(arm.up)}, down ${cm(hand.down)} → ${cm(arm.down)}.` + pitchNote;
}
function finishCalibration() {
 const result = calibrating.result(armReach());
 calibrating = null;
 if (result.error) {
  calibrationNote = result.error + ' Press Calibrate to try again.';
  return;
 }
 calibration = {rotation: result.rotation, rest: result.rest, hand: result.hand, pitch: result.pitch};
 const shown = value => value === null ? '—' : Math.round(value) + '°';
 pitchNote = ` Pitch readings: down ${shown(result.pitchRead.down)}, flat ${shown(result.pitchRead.flat)}, up ${shown(result.pitchRead.up)}` +
  (result.pitch ? ' (mapped to 0°, 90°, 180°).' : ' — too close together to use; pitch is not corrected. Recalibrate.');
 if (result.pitchRead.down === null) pitchNote = '';
 element('gain').value = 1;
 element('gain').dispatchEvent(new Event('input'));
 localStorage.setItem(calibrationKey(), JSON.stringify({q: result.rotation.toArray(), rest: result.rest.toArray(),
  hand: result.hand, pitch: result.pitch, version: CALIBRATION_VERSION,
  ...(input === 'camteleop' ? {frame: camFrame} : {})}));
 applyRanges();
}
element('calibrate').onclick = () => {
 // cam-teleop's mapping uses the tracker's own workspace calibration, which is done on the tracker's page.
 if (camFull()) {
  pause();
  trackerNote = '';
  trackerCalibration(trackerStage ? 'cancel' : 'start');
  document.activeElement?.blur?.();
  return;
 }
 if (!motion || !state) return;
 if (calibrating) { calibrating = null; calibrationNote = 'Calibration cancelled.'; return; }
 pause();
 calibrationNote = '';
 calibrating = new MotionCalibration();
};
element('resetView').onclick = () => { orbit.reset(); aimMouse(); };
element('resetScene').onclick = () => send({type: 'reset'});
element('task').onchange = event => {
 if (event.target.value === HAND_PAGE) { location.href = '/hand?stereo=1'; return; }
 event.target.disabled = true;
 send({type: 'task', name: event.target.value});
 event.target.blur();
};
// Paired start: every reset restores the first state of the chosen robomimic demo.
const pairWith = (dataset, index) => send(dataset ? {type: 'demo', dataset, index} : {type: 'demo'});
element('dataset').onchange = event => { pairWith(event.target.value, 0); event.target.blur(); };
element('demoIndex').onchange = event => {
 const count = state?.demos[element('dataset').value] ?? 1;
 pairWith(element('dataset').value, MathUtils.clamp(Math.round(event.target.valueAsNumber) || 0, 0, count - 1));
 event.target.blur();
};
element('nextDemo').onclick = () => {
 if (state?.demo) pairWith(state.demo.dataset, (state.demo.index + 1) % state.demos[state.demo.dataset]);
};
element('saveRun').onclick = () => send({type: 'save', source: input});
element('camPipeline').onchange = event => {
 pause();
 pipeline = event.target.value === 'ours' ? 'ours' : 'full';
 localStorage.setItem(PIPELINE_KEY, pipeline);
 showPipeline();
 text('controlsHint', camFull() ? 'Space or G closes and opens the gripper. R sends the arm back to its start. Esc pauses.'
  : 'Press the space bar to close the gripper, and again to open it. Esc pauses.');
 event.target.blur();
};
element('wristGain').addEventListener('input', event => {
 teleop.settings.wristGain = event.target.valueAsNumber;
 text('wristGainValue', teleop.settings.wristGain.toFixed(2) + '×');
});
element('gain').addEventListener('input', event => {
 const gain = Number(event.target.value);
 if (camFull()) {
  teleop.settings.workspaceGain = gain;
  if (gainBeforeFull !== null) localStorage.setItem('panda-camteleop-gain', String(gain));
 }
 motion?.setGain(gain, performance.now());
 text('gainValue', gain.toFixed(1) + '×');
});
window.addEventListener('keydown', event => {
 if (event.code === 'Escape' && camFull() && trackerStage) trackerCalibration('cancel');
 if (event.code === 'Space' && camFull() && trackerStage) {
  // While the tracker's workspace is being calibrated the space bar takes its two captures.
  event.preventDefault();
  document.activeElement?.blur?.();
  if (!event.repeat) trackerCalibration('capture');
  return;
 }
 if (event.code === 'Escape') pause();
 const typing = event.target.closest?.('input,select,textarea') || event.metaKey || event.ctrlKey || event.altKey;
 if (camFull() && !event.repeat && !typing && event.code === 'KeyR') recenterArm();
 if ((event.code === 'Space' || (camFull() && event.code === 'KeyG' && !typing)) && !event.repeat &&
     HAND_INPUTS.includes(input) && motion?.gripGesture === 'key') {
  // Space would also press whichever button has focus: take the focus away and swallow the key.
  event.preventDefault();
  document.activeElement?.blur?.();
  motion.gripOpen = !motion.gripOpen;
 }
 // The mouse has no wrist, so two keys turn the gripper about vertical.
 const turn = input === 'mouse' && !event.metaKey && !event.ctrlKey && {KeyQ: 1, KeyE: -1}[event.code];
 if (turn) mouseYaw = MathUtils.clamp(mouseYaw + turn * Math.PI / 24, -Math.PI, Math.PI);
});
document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); else nextPreview(); });

// true: gripper locked pointing down, spin only (the default in NVIDIA Isaac Lab's hand teleop, and what most
// working bare-hand projects do). false: the gripper takes the hand's full orientation.
const GRIPPER_DOWN = false;
// The gripper points where the hand's fingers point (user, 2026-12-01 evening): the hand's +y (along the fingers)
// becomes the gripper's pointing axis; the knuckle line stays the gripper's x. Fingers down = gripper down.
const fingersToGrip = new Quaternion().setFromAxisAngle(new Vector3(1, 0, 0), -Math.PI / 2);
const gripToFingers = fingersToGrip.clone().invert();
const knuckleLine = new Vector3();
let gripSpin = 0;
const hudRotation = new Quaternion(), hudHome = new Quaternion(), hudAxis = new Vector3();
const palmUndo = palmDownRotation.clone().invert();
// Turn about the vertical (degrees, counter-clockwise positive seen from above) and lean from it, of a rotation.
function turnAndLean(q) {
 const forward = hudAxis.set(1, 0, 0).applyQuaternion(q);
 const turn = Math.round(MathUtils.radToDeg(Math.atan2(forward.y, forward.x)));
 const lean = Math.round(MathUtils.radToDeg(Math.acos(MathUtils.clamp(hudAxis.set(0, 0, 1).applyQuaternion(q).z, -1, 1))));
 return {turn, lean};
}
function updateHud(now, active) {
 const live = Boolean(socket && state && now - stateAt < 500);
 if (live) {
  const seconds = state.elapsed.toFixed(1) + ' s';
  element('taskStatus').dataset.success = String(state.success);
  text('taskStatus', state.success ? 'Success in ' + seconds
   : !state.scored ? state.goal : state.elapsed ? state.goal + ' ' + seconds : state.goal);
  updateBenchmark();
 }
 const lag = live && state.following ? Math.hypot(...state.target.p.map((v, i) => v - state.eef.p[i])) : null;
 text('lag', lag === null ? 'Lag —' : 'Lag ' + (100 * lag).toFixed(1) + ' cm');
 // What the page reads from the hand, and what the gripper actually did, so a turn that does not come through
 // can be traced to tracking (hand number does not change) or to the arm (hand changes, gripper does not).
 const handPose = HAND_INPUTS.includes(input) && motion && motion.rotation.recent(now) ? turnAndLean(
  correctPitch(hudRotation.copy(motion.rotation.latest.value).premultiply(motion.cameraToWorkspace)).multiply(fingersToGrip).multiply(palmUndo)) : null;
 const [gw, gx, gy, gz] = state?.eef.q ?? [];
 const [hw, hx, hy, hz] = state?.home.q ?? [];
 const gripPose = live ? turnAndLean(hudRotation.set(gx, gy, gz, gw).multiply(hudHome.set(hx, hy, hz, hw).invert())) : null;
 text('handTurn', (handPose ? `Hand turn ${handPose.turn}° · lean ${handPose.lean}°` : 'Hand turn — · lean —') +
  (gripPose ? ` → gripper ${gripPose.turn}°` : ''));
 if (live) text('objectStatus', (state.closed ? 'Gripper closed' : 'Gripper open') +
  ' · ' + Math.round(1000 * state.opening) + ' mm');
 element('objectStatus').dataset.selected = String(live && state.closed && state.opening > .012);
 if (!live) {
  element('motionStatus').dataset.active = 'false';
  element('enable').disabled = element('calibrate').disabled = true;
  text('motionStatus', model ? 'Panda sim disconnected' : 'Connecting to the Panda sim');
  text('handHint', 'Start it with “npm run panda”.');
  return;
 }
 if (state.error || !state.owner) {
  element('motionStatus').dataset.active = 'false';
  text('motionStatus', state.error ? 'Simulation error' : 'Another page is in control');
  text('handHint', state.error ? state.error + ' Select Reset scene.' : 'Close the other Panda page to control the arm here.');
  return;
 }
 if (input === 'mouse') {
  element('motionStatus').dataset.active = String(active);
  text('motionStatus', active ? 'Mouse control' : 'Mouse control paused');
  text('handHint', active ? 'The dot is the target; the gripper follows it.' : 'Move over the table to start.');
  return;
 }
 if (camFull()) {
  const receiving = now - lastFrame < 4000, seen = now - fullSeen < 600;
  const ready = state.controller === 'camteleop';
  element('enable').disabled = !ready || Boolean(trackerStage) || (!fullEnabled && !receiving);
  text('enable', fullEnabled ? 'Pause control' : 'Enable control');
  element('calibrate').disabled = !receiving;
  text('calibrate', trackerStage ? 'Cancel' : trackerFrame === 'workspace' ? 'Recalibrate workspace' : 'Calibrate workspace');
  element('motionStatus').dataset.active = String(active);
  const frame = FRAME_LABELS[teleop.frame] ?? 'tracker';
  text('motionStatus', !ready ? 'Switching the arm to cam-teleop’s controller'
   : !receiving ? 'Waiting for the CamTeleop tracker'
   : trackerStage ? `Calibrating the workspace · step ${trackerStage === 'center' ? 1 : 2} of 2`
   : recentering || state.recentering ? 'Returning to the start joints'
   : active ? `Following hand · ${frame}`
   : fullEnabled ? (feedStatus === 'no_pitch' ? 'Holding · no motion data from the phone' : 'Holding · waiting for a fresh hand pose')
   : seen ? 'Hand ready' : 'Hand out of view');
  text('handHint', !ready ? 'Another page may have switched it back; press Enable control to switch again.'
   : !receiving ? (!relay || relay.readyState !== WebSocket.OPEN ? 'Start the relay with “npm run camteleop”.'
    : 'Start the tracker in cam-teleop (track.py --live --preview-port 8767) and open CamTeleop on the iPhone.')
   : trackerStage ? trackerNote
   : active ? (teleop.frame === 'workspace' && !teleop.centeredFrame
     ? 'Your hand at the tracker’s workspace origin is the gripper at its start; a flat palm pointing forward is the start orientation.'
     : teleop.centeredFrame ? 'After Recenter the gripper follows your hand’s movement from where both were.'
     : 'The gripper follows your hand’s movement from where both were. Calibrate the workspace on the tracker’s page for an absolute mapping.')
   : fullEnabled ? 'Show your right hand to both rear cameras.'
   : (trackerNote ? trackerNote + ' ' : '') + 'Enable control. cam-teleop’s mapping and controller drive the arm; the gains below are its hand gains.');
  text('depth', FRAME_LABELS[teleop.frame] ?? 'Depth —');
  frameTimes = frameTimes.filter(time => now - time < 1000);
  text('fps', receiving ? frameTimes.length + ' fps' + (camAge !== null ? ` · ${Math.round(camAge)} ms old` : '') : '— fps');
  return;
 }
 const orientation = motion.rotation.recent(now);
 const position = motion.positionAt(now);
 const ready = Boolean(orientation && position);
 const cam = input === 'camteleop';
 // With no camera frames the tracker still says so every 3 s; the phone's page posts every frame.
 const receiving = now - lastFrame < (cam ? 4000 : 600);
 element('enable').disabled = Boolean(calibrating) || !motion.calibration || (!motion.enabled && !ready);
 element('calibrate').disabled = !ready && !calibrating;
 text('calibrate', calibrating ? 'Cancel' : motion.calibration ? 'Recalibrate' : 'Calibrate');
 element('motionStatus').dataset.active = String(active);
 text('enable', motion.enabled ? 'Pause control' : 'Enable control');
 text('motionStatus', !receiving ? (cam ? 'Waiting for the CamTeleop tracker' : 'Waiting for iPhone')
  : darkCamera && !position ? darkCamera[0].toUpperCase() + darkCamera.slice(1) + ' camera is too dark'
  : feedStatus === 'tracker-starting' ? 'Loading hand tracker'
  : !orientation ? (cam && feedStatus === 'weak' ? 'Hand seen · stereo fit too weak'
   : cam && feedStatus === 'no_pitch' ? 'No motion data from the phone' : 'Hand out of view')
  : !position ? 'Depth unavailable'
  : calibrating ? `Calibrating · step ${calibrating.index + 1} of ${CALIBRATION_STEPS.length}`
  : active ? (position.source === 'bridge' ? 'Following hand · depth held'
   : position.source === 'mono' ? 'Following hand · estimated depth' : 'Following hand')
  : 'Hand ready');
 text('handHint', !receiving ? (!cam ? 'Open Stereo Bridge on the iPhone.'
   : !relay || relay.readyState !== WebSocket.OPEN ? 'Start the relay with “npm run camteleop”.'
   : 'Start the tracker in cam-teleop (track.py --live --preview-port 8767) and open CamTeleop on the iPhone.')
  : darkCamera && !position ? 'Check that both rear lenses are uncovered and well lit.'
  : !orientation ? (cam ? 'Show your right hand to both rear cameras.' : 'Show one hand to both rear cameras.')
  : !position ? 'Translation holds until stereo depth returns.'
  : calibrating ? calibrating.step.prompt
  : active ? 'The gripper points where your fingers point: fingers down is gripper down. Space bar closes and opens it.'
  : !motion.calibration ? (calibrationNote || 'Press Calibrate, then follow the six prompts here.')
  : (calibrationNote ? calibrationNote + ' ' : '') + 'Enable control. The arm goes to where your hand is in its range.');
 // cam-teleop's calibrated workspace has no camera axis to read a depth along.
 text('depth', cam && !camFrame?.startsWith('camera/') ? 'Tracker workspace'
  : position ? Math.round(-100 * position.value.x) + ' cm' +
  (position.source === 'bridge' ? ' held' : position.source === 'mono' ? ' estimated' : '') : 'Depth —');
 frameTimes = frameTimes.filter(time => now - time < 1000);
 text('fps', receiving ? frameTimes.length + ' fps' + (cam && camAge !== null ? ` · ${Math.round(camAge)} ms old` : '') : '— fps');
}

const setNames = {ph: 'Expert demo', mh: 'Mixed demo'};
let datasetKey = null;
function updateBenchmark() {
 const sets = Object.keys(state.demos);
 element('benchmark').hidden = !state.scored;
 element('taskStatus').classList.toggle('paired', state.scored);
 if (!state.scored) return;
 const select = element('dataset'), index = element('demoIndex');
 const key = state.task + sets.join();
 if (key !== datasetKey) {
  datasetKey = key;
  select.replaceChildren(new Option('Random start', ''), ...sets.map(name => new Option(setNames[name], name)));
 }
 const demo = state.demo;
 if (document.activeElement !== select) select.value = demo ? demo.dataset : '';
 if (document.activeElement !== index) index.value = demo ? demo.index : 0;
 if (demo) index.max = state.demos[demo.dataset] - 1;
 index.disabled = element('nextDemo').disabled = !demo;
 const run = state.run;
 element('saveRun').disabled = !run.steps || run.saved;
 text('saveRun', run.saved ? 'Saved' : 'Save run');
 text('runStatus', (demo ? 'Human: ' + demo.seconds.toFixed(1) + ' s · ' : '') + run.count + ' saved');
}

const target = new Vector3();
const reachOffset = new Vector3();
const handTarget = new Vector3(), reachClamped = new Vector3();
// Keep a point inside the box over the table and within the arm's reach from its shoulder
// (pulled in sideways at the same height), as the sim does.
function clampReach(point) {
 const {x, y, z} = state.limits;
 point.set(MathUtils.clamp(point.x, ...x), MathUtils.clamp(point.y, ...y), MathUtils.clamp(point.z, ...z));
 // Furthest the fingertips can get from the shoulder; the sim works out the exact limit and gripper tilt.
 const [cx, cy, cz] = state.reach.center;
 const dx = point.x - cx, dy = point.y - cy, dz = point.z - cz;
 const allowed = Math.sqrt(Math.max(state.reach.radius ** 2 - dz ** 2, 0));
 const horizontal = Math.hypot(dx, dy);
 if (horizontal > allowed) {
  point.x = cx + dx * allowed / horizontal;
  point.y = cy + dy * allowed / horizontal;
 }
 return point;
}
const rotation = new Quaternion();
let previous = performance.now();
let lastHud = -Infinity;
let drawn = 0;
function draw(now) {
 const dt = Math.min(.05, Math.max(0, (now - previous) / 1000));
 previous = now;
 const mouse = input === 'mouse';
 const usable = Boolean(socket && state && motion && !state.error && state.owner);
 const full = camFull();
 if (full) fullGoal = usable && fullEnabled && !recentering && state.controller === 'camteleop' ? teleop.target(now) : null;
 const active = usable && (mouse ? pointerKnown : full ? Boolean(fullGoal) : motion.enabled && motion.ready(now));
 // Full pipeline with nothing to follow (hand lost for the tracking timeout): the arm brakes and holds.
 if (full && usable && fullEnabled && !active && state.following) send({type: 'hold'});
 if (usable && !mouse && motion.enabled && motion.anchor && !motion.restPoint && motion.positionAt(now)) {
  // Pushing the hand past the edge of the arm's reach slides the mapping along with it, so the arm moves
  // again as soon as the hand comes back, instead of only after the whole overshoot is undone.
  motion.target(handTarget);
  motion.origin.add(reachOffset.copy(clampReach(reachClamped.copy(handTarget))).sub(handTarget));
 }
 if (usable && !mouse) {
  motion.render(now, dt);
  updatePitch(now, dt, motion.renderRotation, Boolean(motion.rotation.recent(now)));
 }
 if (active && full) {
  // cam-teleop's mapping gives the gripper pose itself, with the hand's velocity while it is fresh.
  target.copy(fullGoal.position);
  send({type: 'pose', epoch: state.epoch, p: target.toArray(), q: fullGoal.orientation.toArray(), open: motion.gripOpen,
   v: fullGoal.velocity});
 } else if (active) {
  target.copy(mouse ? mouseGrip : motion.renderPosition);
  if (mouse) rotation.setFromAxisAngle(vertical, mouseYaw).multiply(palmDownRotation);
  // GRIPPER_DOWN: the gripper always points straight down and only spins. Its spin is the direction of the
  // hand's knuckle line (thumb side to little-finger side) seen from above, so turning the hand about the
  // vertical spins the gripper, and no tilt of the hand can lean it. Otherwise the gripper is the hand, rigidly:
  // palm down with fingers forward is straight down, and it turns and tilts with the hand.
  else if (GRIPPER_DOWN) {
   knuckleLine.set(1, 0, 0).applyQuaternion(motion.renderRotation);
   // With the knuckle line near vertical there is no heading to read: keep the last spin.
   if (Math.hypot(knuckleLine.x, knuckleLine.y) > .35) gripSpin = Math.atan2(-knuckleLine.x, knuckleLine.y);
   rotation.setFromAxisAngle(vertical, gripSpin).multiply(palmDownRotation);
  } else correctPitch(steadyRoll(rotation.copy(motion.renderRotation), dt)).multiply(fingersToGrip);
  if (!mouse) {
   target.copy(clampReach(motion.renderPosition));
  }
  send({type: 'pose', epoch: state.epoch, p: target.toArray(), q: rotation.toArray(),
   open: mouse ? mouseOpen : motion.gripOpen});
 }
 targetDot.visible = targetRing.visible = active;
 if (active) {
  targetDot.position.copy(target);
  targetRing.position.set(target.x, target.y, state.table_z + .001);
 }
 if (input !== 'camteleop' || (drawn++ & 1) === 0) renderer.render(scene, camera);
 if (now - lastHud > 65) {
  updateHud(now, active);
  lastHud = now;
 }
 requestAnimationFrame(draw);
}

connect();
requestAnimationFrame(draw);

element('refocus').addEventListener('click', () => fetch(`${receiver}/api/stereo/refocus`, {method: 'POST', mode: 'no-cors'}));
