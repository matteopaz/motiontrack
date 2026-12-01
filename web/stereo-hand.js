import {MathUtils, Mesh, Quaternion, MeshBasicMaterial, MeshStandardMaterial, PerspectiveCamera,
 Plane, Raycaster, RingGeometry, Scene, Vector2, Vector3, WebGLRenderer} from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {RoundedBoxGeometry} from 'three/addons/geometries/RoundedBoxGeometry.js';
import {createMeshHand} from './mesh-hand.js';
import {FRAME_MAX_AGE_MS, palmDownRotation, StereoHandControl} from './stereo-hand-control.js';
import {HAND_HOME, TABLE_BOUNDS, resizeHandTableCamera, setupHandTable} from './hand-table-scene.js';
import {HandBlocks} from './hand-blocks.js';
import {CALIBRATION_STEPS, MotionCalibration} from './motion-calibration.js';

const element = id => document.getElementById(id);
const text = (id, value) => {
 const node = element(id);
 if (node.textContent !== value) node.textContent = value;
};
const receiver = 'http://127.0.0.1:8765';
const preview = element('stereoFrame');
const viewport = element('simulation');
const center = new Vector3(...HAND_HOME);
const motion = new StereoHandControl(center, element('gain').valueAsNumber);
// Same hand control as the Panda page: thumb-to-index pinch to grab, depth held for 2 s when stereo drops out,
// and a calibration by moving the hand (below) in place of Recenter.
motion.gripGesture = 'pinch';
motion.depthHoldMs = 2000;
// Filtering, set from a 10 s recording of live use (2026-11-30): the camera gives 28 poses a second, the stock
// filter's time constant is under one camera frame, and single display frames jumped by up to 17 cm and 26 deg.
Object.assign(motion, {smoothing: 2.2, maxSpeed: 1.5, easeSpeed: .4, rayCompensation: true,
 rotationSmoothing: 1.2, maxTurn: 12, easeTurn: 4});
const CALIBRATION_KEY = 'hand-motion-calibration';
let calibrating = null, calibrationNote = '';
try {
 const saved = JSON.parse(localStorage.getItem(CALIBRATION_KEY));
 if (saved?.offset) motion.calibrate(new Quaternion().fromArray(saved.q), new Vector3().fromArray(saved.gain),
  new Vector3().fromArray(saved.back), new Vector3().fromArray(saved.rest), new Vector3().fromArray(saved.offset));
} catch { /* no usable saved calibration */ }
const scene = new Scene();
scene.up.set(0, 0, 1);
const renderer = new WebGLRenderer({antialias: true});
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
viewport.prepend(renderer.domElement);
const camera = new PerspectiveCamera(49, 1, .02, 15);
camera.up.set(0, 0, 1);
const orbit = new OrbitControls(camera, renderer.domElement);
setupHandTable(scene, renderer, camera, orbit);

const hand = createMeshHand();
hand.object.traverse(mesh => { if (mesh.isMesh) mesh.castShadow = true; });
scene.add(hand.object);
const restingRotation = palmDownRotation;
motion.renderRotation.copy(restingRotation);
// The carried block sits against the fingers, beyond the center of the palm.
const gripOffset = new Vector3(0, .035, .055);
const gripPoint = new Vector3();
const rotatedOffset = new Vector3();

const deck = TABLE_BOUNDS.z;
const blockLayout = [
 {name:'teal block', color:0x399c91, size:[.078, .078, .078], x:.10, y:.21},
 {name:'coral block', color:0xd97964, size:[.072, .072, .072], x:.08, y:-.17},
 {name:'gold block', color:0xe3b34e, size:[.072, .106, .052], x:.21, y:.02},
 {name:'blue block', color:0x507ec2, size:[.078, .078, .078], x:.34, y:-.23},
 {name:'green block', color:0x83a762, size:[.070, .070, .070], x:.35, y:.25},
];
const blocks = new HandBlocks({
 tableZ: deck,
 bounds: TABLE_BOUNDS,
 blocks: blockLayout.map(({x, y, size}) => ({position: [x, y, deck + size[2] / 2], size})),
});
const blockMeshes = new Map(blocks.blocks.map((block, index) => {
 const {color, name, size} = blockLayout[index];
 const geometry = new RoundedBoxGeometry(...size, 3, .005);
 const material = new MeshStandardMaterial({color, roughness: .48});
 const mesh = new Mesh(geometry, material);
 mesh.castShadow = mesh.receiveShadow = true;
 scene.add(mesh);
 return [block, {mesh, name}];
}));
const marker = new Mesh(new RingGeometry(.021, .024, 40), new MeshBasicMaterial({
 color:0xf3fff0, transparent:true, opacity:.70, depthWrite:false,
}));
marker.visible = false;
scene.add(marker);

new ResizeObserver(([entry]) => {
 const {width, height} = entry.contentRect;
 if (!width || !height) return;
 renderer.setSize(width, height, false);
 resizeHandTableCamera(camera, width, height);
}).observe(viewport);

let input = null;
let lastFrame = -Infinity;
let frameTimes = [];
let drawTimes = [];
let drawnPoseTime = -Infinity;
let gripAcceptedAt;
let feedStatus = null;
let darkCamera = null;
let mouseOpen = true;
const mouseGrip = new Vector3(.003, 0, deck + .055);
const ray = new Raycaster();
const pointer = new Vector2();
const plane = new Plane(new Vector3(0, 0, 1), -(deck + .055));
const intersection = new Vector3();
let pointerKnown = false;

function setInput(next) {
 if (input === next) return;
 blocks.release();
 motion.resetTracking();
 input = next;
 lastFrame = -Infinity;
 frameTimes = [];
 drawTimes = [];
 drawnPoseTime = -Infinity;
 gripAcceptedAt = undefined;
 feedStatus = darkCamera = null;
 mouseOpen = true;
 pointerKnown = false;
 mouseGrip.set(.003, 0, deck + .055);
 viewport.dataset.mouse = String(next === 'mouse');
 orbit.enabled = next !== 'mouse';
 for (const mode of ['phone', 'mouse'])
  element(mode + 'Mode').setAttribute('aria-pressed', String(next === mode));
 for (const id of ['previewPanel', 'gainControl', 'phoneActions']) element(id).hidden = next === 'mouse';
 preview.src = next === 'phone' ? receiver + '/stereo?embed=1' : 'about:blank';
 text('controlsHint', next === 'phone'
  ? 'Move to a block, pinch thumb and index finger together to grab, and spread them to release. Esc pauses.'
  : 'Move to aim. Click to grab or release. Scroll up to lift.');
 if (next === 'mouse') orbit.reset();
}

function aimMouse() {
 if (!pointerKnown) return;
 ray.setFromCamera(pointer, camera);
 if (!ray.ray.intersectPlane(plane, intersection)) return;
 mouseGrip.x = MathUtils.clamp(intersection.x, TABLE_BOUNDS.minX, TABLE_BOUNDS.maxX);
 mouseGrip.y = MathUtils.clamp(intersection.y, TABLE_BOUNDS.minY, TABLE_BOUNDS.maxY);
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
 gripAcceptedAt = performance.now();
});
renderer.domElement.addEventListener('wheel', event => {
 if (input !== 'mouse') return;
 event.preventDefault();
 const pixels = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? 100 : 1);
 mouseGrip.z = MathUtils.clamp(mouseGrip.z - pixels * .00045, deck + .026, deck + .26);
 updatePointer(event);
}, {passive:false});

window.addEventListener('message', event => {
 if (input !== 'phone' || event.origin !== receiver || event.source !== preview.contentWindow ||
     event.data?.type !== 'stereo-pose') return;
 const now = performance.now();
 const frame = event.data;
 const age = Date.now() - frame.receivedAt;
 if (!Number.isFinite(age) || age < 0 || age > 1000) return;
 lastFrame = now;
 feedStatus = frame.trackingStatus;
 darkCamera = frame.darkCamera;
 if (age > FRAME_MAX_AGE_MS) return;
 const wasOpen = motion.gripOpen;
 motion.ingest(frame, now - age);
 if (motion.gripOpen !== wasOpen) gripAcceptedAt = now;
 frameTimes.push(now);
 if (calibrating && motion.positionAt(now)) {
  const sample = motion.position.latest;
  // Only measured depth counts here: an estimated or held depth would bend the axes.
  if (sample.source === 'stereo' && sample.time !== calibrating.lastTime && calibrating.push(
      sample.value, calibrating.lastTime = sample.time) && calibrating.done) finishCalibration();
 }
});

function pause() {
 motion.enabled = false;
 mouseOpen = true;
 gripAcceptedAt = performance.now();
 blocks.release();
}
// The task picker lists the robot tasks too: choosing one opens the Panda page on that task.
element('task').onchange = event => {
 if (event.target.value) location.href = '/panda.html?task=' + encodeURIComponent(event.target.value);
};
element('phoneMode').onclick = () => setInput('phone');
element('mouseMode').onclick = () => setInput('mouse');
element('togglePreview').onclick = () => {
 const body = element('previewBody');
 body.hidden = !body.hidden;
 element('togglePreview').setAttribute('aria-expanded', String(!body.hidden));
 text('togglePreview', body.hidden ? 'Show' : 'Hide');
};
element('enable').onclick = () => {
 if (motion.enabled) pause();
 else motion.enable(performance.now());
};
// Calibration by moving the hand: rest, then reach forward, up, down, left and right. The hand at rest is the
// model hand's home, and each of the operator's extremes is the edge of the table that way.
function finishCalibration() {
 const result = calibrating.result({
  forward: TABLE_BOUNDS.maxX - center.x, left: TABLE_BOUNDS.maxY - center.y, right: center.y - TABLE_BOUNDS.minY,
  up: .30, down: center.z - deck - .03,
 });
 calibrating = null;
 if (result.error) {
  calibrationNote = result.error + ' Press Calibrate to try again.';
  return;
 }
 motion.calibrate(result.rotation, result.axisGain, result.axisGainBack, result.rest, result.originOffset);
 element('gain').value = 1;
 element('gain').dispatchEvent(new Event('input'));
 localStorage.setItem(CALIBRATION_KEY, JSON.stringify({q: result.rotation.toArray(), gain: result.axisGain.toArray(),
  back: result.axisGainBack.toArray(), rest: result.rest.toArray(), offset: result.originOffset.toArray()}));
 const cm = value => Math.round(100 * value);
 calibrationNote = `Calibrated: your reach ${cm(result.hand.forward)} cm forward, ` +
  `${cm(result.hand.left + result.hand.right)} cm across, ${cm(result.hand.up + result.hand.down)} cm up and down.`;
}
element('calibrate').onclick = () => {
 if (calibrating) { calibrating = null; calibrationNote = 'Calibration cancelled.'; return; }
 pause();
 calibrationNote = '';
 calibrating = new MotionCalibration();
};
element('resetView').onclick = () => { orbit.reset(); aimMouse(); };
element('resetBlocks').onclick = () => {
 blocks.reset();
 mouseOpen = true;
 mouseGrip.z = deck + .055;
};
element('gain').addEventListener('input', event => {
 const gain = Number(event.target.value);
 motion.setGain(gain, performance.now());
 text('gainValue', gain.toFixed(1) + '×');
});
window.addEventListener('keydown', event => {
 if (event.code === 'Escape') pause();
});
document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });

function updateHud(now, active, open) {
 const selected = blocks.held ?? blocks.candidate;
 const label = selected && blockMeshes.get(selected)?.name;
 element('objectStatus').dataset.selected = String(Boolean(label));
 text('objectStatus', blocks.held ? (active ? 'Holding ' : 'Holding still · ') + label
  : label ? label[0].toUpperCase() + label.slice(1) + ' in reach'
  : open ? 'Grip open' : 'Grip closed');
 if (input === 'mouse') {
  element('motionStatus').dataset.active = 'true';
  text('motionStatus', 'Mouse control');
  text('handHint', blocks.held ? 'Aim at a landing spot and click to release.'
   : 'Move over a block until it highlights.');
  return;
 }
 const orientation = motion.rotation.recent(now);
 const position = motion.positionAt(now);
 const ready = Boolean(orientation && position);
 const receiving = now - lastFrame < 600;
 element('enable').disabled = Boolean(calibrating) || !motion.calibration || (!motion.enabled && !ready);
 element('calibrate').disabled = !ready && !calibrating;
 text('calibrate', calibrating ? 'Cancel' : motion.calibration ? 'Recalibrate' : 'Calibrate');
 element('motionStatus').dataset.active = String(active);
 text('enable', motion.enabled ? 'Pause control' : 'Enable control');
 text('motionStatus', !receiving ? 'Waiting for iPhone'
  : darkCamera && !position ? darkCamera[0].toUpperCase() + darkCamera.slice(1) + ' camera is too dark'
  : feedStatus === 'tracker-starting' ? 'Loading hand tracker'
  : !orientation ? 'Hand out of view'
  : !position ? 'Depth unavailable'
  : calibrating ? `Calibrating · step ${calibrating.index + 1} of ${CALIBRATION_STEPS.length}`
  : active ? (position.source === 'bridge' ? 'Following hand · depth held'
   : position.source === 'mono' ? 'Following hand · estimated depth' : 'Following hand')
  : 'Hand ready');
 text('handHint', !receiving ? 'Open Stereo Bridge on the iPhone.'
  : darkCamera && !position ? 'Check that both rear lenses are uncovered and well lit.'
  : !orientation ? 'Show one hand to both rear cameras.'
  : !position ? 'Depth lost for too long. Show your palm to the phone.'
  : calibrating ? calibrating.step.prompt
  : active && position.source === 'bridge' ? 'Movement across the picture still works; depth is held.'
  : active && position.source === 'mono' ? 'Using hand scale until stereo depth returns.'
  : active ? 'Pinch thumb and index finger together to grab; spread them to release.'
  : !motion.calibration ? (calibrationNote || 'Press Calibrate, then follow the six prompts here.')
  : (calibrationNote ? calibrationNote + ' ' : '') + 'Enable control. The hand goes to where yours is in its range.');
 text('depth', position ? Math.round(-100 * position.value.x) + ' cm' +
  (position.source === 'bridge' ? ' held' : position.source === 'mono' ? ' estimated' : '') : 'Depth —');
 frameTimes = frameTimes.filter(time => now - time < 1000);
 text('fps', receiving ? frameTimes.length + ' fps' : '— fps');
 const recent = drawTimes.filter(sample => now - sample.at < 2000).map(sample => sample.ms).sort((a, b) => a - b);
 text('renderDelay', recent.length && active ? Math.round(recent[Math.floor(recent.length / 2)]) + ' ms to draw' : 'Draw —');
}

let previous = performance.now();
let lastHud = -Infinity;
function draw(now) {
 const dt = Math.min(.05, Math.max(0, (now - previous) / 1000));
 previous = now;
 const mouse = input === 'mouse';
 const active = mouse || (motion.enabled && motion.ready(now));
 const open = mouse ? mouseOpen : !motion.enabled || motion.gripOpen;
 if (mouse) {
  hand.setHandedness('Right');
  hand.object.quaternion.copy(restingRotation);
  hand.object.position.copy(mouseGrip).sub(rotatedOffset.copy(gripOffset).applyQuaternion(restingRotation));
 } else {
  motion.render(now, dt);
  hand.setHandedness(motion.side);
  hand.object.position.copy(motion.renderPosition);
  hand.object.quaternion.copy(motion.renderRotation);
 }
 rotatedOffset.copy(gripOffset).applyQuaternion(hand.object.quaternion);
 gripPoint.copy(hand.object.position).add(rotatedOffset);
 const minimumGripHeight = deck + .026;
 if (gripPoint.z < minimumGripHeight) {
  hand.object.position.z += minimumGripHeight - gripPoint.z;
  gripPoint.z = minimumGripHeight;
 }
 hand.setGripOpen(open, now, gripAcceptedAt);
 blocks.update(dt, {position:gripPoint, rotation:hand.object.quaternion, open, active});
 for (const [block, {mesh}] of blockMeshes) {
  mesh.position.copy(block.position);
  mesh.quaternion.copy(block.rotation);
  mesh.material.emissive.copy(mesh.material.color);
  mesh.material.emissiveIntensity = block === blocks.candidate ? .40 : block === blocks.held ? .12 : 0;
 }
 marker.visible = active;
 marker.position.set(gripPoint.x, gripPoint.y, deck + .001);
 marker.material.color.set(blocks.candidate || blocks.held ? 0xbfe9aa : 0xf3fff0);
 renderer.render(scene, camera);
 if (active && !mouse) {
  const poseTime = motion.position.latest.time;
  if (poseTime > drawnPoseTime) {
   drawnPoseTime = poseTime;
   drawTimes.push({at: now, ms: performance.now() - poseTime});
   if (drawTimes.length > 90) drawTimes.shift();
  }
 }
 if (now - lastHud > 65) {
  updateHud(now, active, open);
  lastHud = now;
 }
 requestAnimationFrame(draw);
}

setInput('phone');
requestAnimationFrame(draw);

element('refocus').addEventListener('click', () => fetch(`${receiver}/api/stereo/refocus`, {method: 'POST', mode: 'no-cors'}));
