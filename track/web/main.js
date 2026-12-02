// Tracking test page: the phone's picture with the fitted hand drawn over it, a model hand that copies the
// operator's hand, its roll, pitch and yaw, and a pose test the operator steps through with the space bar.
import {PerspectiveCamera, Scene, WebGLRenderer} from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {createMeshHand} from '/shared/mesh-hand.js';
import {HAND_HOME, TABLE_BOUNDS, resizeHandTableCamera, setupHandTable} from '/shared/hand-table-scene.js';
import {add, quaternionFromMatrix, sub} from './geometry.js';
import {HandInput} from './hand-input.js';
import {handFromAngles} from './pose.js';
import {POSES, scorePose, summarize} from './pose-test.js';

const element = id => document.getElementById(id);
const text = (id, value) => { const node = element(id); if (node.textContent !== value) node.textContent = value; };
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

// ---- tracking ----
const RECENTER_AFTER_MS = 1500;  // a hand that comes back after this long starts from the middle of the table again
// What the page shows of the hand: refreshed by every camera frame, read by every drawn frame.
const view = {pose: null, closed: false, gap: null, origin: null, seenAt: -Infinity};
const frameLog = [];
let test = null, capture = null;
const input = new HandInput({
 preview: element('preview'),
 onSide: side => { view.pose = null; element('side').value = side ?? ''; },
 onFrame: ({out, log, now}) => {
  if (out?.status === 'tracked') {
   if (now - view.seenAt > RECENTER_AFTER_MS) view.origin = null;
   view.origin ??= out.pose.position;
   view.seenAt = now;
  }
  if (out) Object.assign(view, {pose: out.pose, closed: out.closed, gap: out.gap ?? view.gap});
  if (test) {
   Object.assign(log, {step: test.step, phase: test.phase});
   frameLog.push(log);
  }
  return Boolean(test || capture);
 },
});
const preview = element('preview');

// ---- model hand in the tabletop scene ----
const viewport = element('scene');
const scene = new Scene();
const renderer = new WebGLRenderer({antialias: true});
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
viewport.prepend(renderer.domElement);
const camera = new PerspectiveCamera(49, 1, .02, 15);
camera.up.set(0, 0, 1);  // before the orbit control is made: it reads which way is up only once
const orbit = new OrbitControls(camera, renderer.domElement);
setupHandTable(scene, renderer, camera, orbit);
const hand = createMeshHand();
hand.object.traverse(mesh => { if (mesh.isMesh) mesh.castShadow = true; });
hand.object.position.set(...HAND_HOME);
hand.object.quaternion.set(Math.SQRT1_2, Math.SQRT1_2, 0, 0);  // palm down, fingers forward
scene.add(hand.object);
// A see-through second hand that shows the pose being asked for during the pose test.
const guide = createMeshHand();
guide.object.traverse(mesh => {
 if (!mesh.isMesh) return;
 mesh.material = mesh.material.clone();
 Object.assign(mesh.material, {transparent: true, opacity: .5, depthWrite: false});
 mesh.material.color.set(0x8cc4ff);
});
guide.object.position.set(HAND_HOME[0], HAND_HOME[1] + .24, HAND_HOME[2]);
guide.object.visible = false;
scene.add(guide.object);
new ResizeObserver(([entry]) => {
 const {width, height} = entry.contentRect;
 if (!width || !height) return;
 renderer.setSize(width, height, false);
 resizeHandTableCamera(camera, width, height);
}).observe(viewport);

const FINGER_POSES = {
 open: [[[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], 0],
 fist: [[[0, 1.4, 1.6, 1], [0, 1.4, 1.6, 1], [0, 1.4, 1.6, 1], [0, 1.4, 1.6, 1]], 1],
 pinch: [[[0, .9, .9, .5], [0, .3, .3, .2], [0, .3, .3, .2], [0, .3, .3, .2]], .55],
};
function showGuide(show, side) {
 guide.object.visible = Boolean(show);
 if (!show) return;
 guide.object.quaternion.set(...quaternionFromMatrix(handFromAngles(show)));
 guide.setHandedness(side);
 guide.setFingers(...FINGER_POSES[show.fingers]);
}

const signed = value => (value > 0 ? '+' : value < 0 ? '−' : '') + Math.abs(Math.round(value)) + '°';
const NAMES = [['forward', 'back'], ['left', 'right'], ['up', 'down']];
// The world direction a hand axis mostly points along, e.g. "down" or "forward and left".
function direction(vector) {
 const order = [0, 1, 2].sort((a, b) => Math.abs(vector[b]) - Math.abs(vector[a]));
 const name = axis => NAMES[axis][vector[axis] > 0 ? 0 : 1];
 return Math.abs(vector[order[1]]) > .5 ? `${name(order[0])} and ${name(order[1])}` : name(order[0]);
}

let snapshotRequest = null;
function draw(now) {
 requestAnimationFrame(draw);  // first, so that nothing below can stop the drawing for good
 const pose = view.pose;
 if (pose) {
  const place = add(HAND_HOME, sub(pose.position, view.origin ?? pose.position));
  place[2] = Math.max(place[2], TABLE_BOUNDS.z + .03);
  hand.object.position.set(...place);
  hand.object.quaternion.set(...pose.q);
  hand.setHandedness(input.side);
  const mirror = input.side === 'Left' ? -1 : 1;
  hand.setFingers([0, 1, 2, 3].map(f => [mirror * pose.fingers[4 * f], ...pose.fingers.slice(4 * f + 1, 4 * f + 4)]), input.thumbCurl);
  const {roll, pitch, yaw} = pose.angles;
  text('roll', signed(roll)); text('pitch', signed(pitch)); text('yaw', signed(yaw));
  const column = i => pose.rotation.map(row => row[i]);
  text('words', `Palm faces ${direction(column(2))}. Fingers point ${direction(column(1))}.` + (input.ok ? '' : ' (held)'));
  text('grip', view.gap === null ? 'Pinch: —' : `Pinch: ${view.closed ? 'closed' : 'open'} · thumb to index ${(100 * view.gap).toFixed(1)} cm`);
 }
 renderer.render(scene, camera);
 if (snapshotRequest) { const request = snapshotRequest; snapshotRequest = null; request(); }
 element('status').dataset.ok = String(input.ok);
 text('status', capture ? `Recording ${Math.ceil((capture.until - now) / 1000)} s · ${input.status}` : input.status);
 text('hint', input.hint);
 text('numbers', input.numbers);
}
requestAnimationFrame(draw);

// ---- controls ----
element('side').onchange = event => input.useSide(event.target.value || null);
element('relearn').onclick = () => input.relearn();
const setForward = () => { if (input.setForward()) view.origin = null; };
// The model hand goes back to the middle of the table, there and then.
const recenter = () => { view.origin = view.pose ? [...view.pose.position] : null; orbit.reset(); };
element('forward').onclick = setForward;
element('recenter').onclick = recenter;

// ---- pose test: one pose at a time, measured when the operator presses space ----
const MEASURE_MS = 1500, RESULT_MS = 1600;
let waitingForKey = null;
const pressed = () => new Promise(resolve => { waitingForKey = resolve; });
window.addEventListener('keydown', event => {
 if (event.target.tagName === 'SELECT') return;
 if (test) {
  if (['Space', 'KeyS', 'Escape'].includes(event.code)) {
   event.preventDefault();
   const resolve = waitingForKey;
   waitingForKey = null;
   resolve?.(event.code);
  }
  return;
 }
 if (event.code === 'KeyF') setForward();
 if (event.code === 'KeyR') recenter();
 if (event.code === 'KeyC') record();
});

// One picture for the record: what the phone saw, the model hand, and the readout, side by side.
async function snapshot(name, caption) {
 const sheet = document.createElement('canvas');
 sheet.width = 1000; sheet.height = 520;
 // The model hand's canvas can only be copied in the same frame it was drawn in.
 await new Promise(resolve => {
  snapshotRequest = () => {
   const pen = sheet.getContext('2d');
   pen.fillStyle = '#121613'; pen.fillRect(0, 0, sheet.width, sheet.height);
   const shown = renderer.domElement, side = Math.min(420, 440 * preview.width / preview.height);
   pen.drawImage(preview, 10, 40, side, side * preview.height / preview.width);
   const wide = sheet.width - side - 30;
   pen.drawImage(shown, side + 20, 40, wide, Math.min(440, wide * shown.height / shown.width));
   pen.fillStyle = '#f1f2ee'; pen.font = '17px system-ui';
   pen.fillText(caption, 10, 26);
   pen.fillText(`${element('roll').textContent} roll  ${element('pitch').textContent} pitch  ${element('yaw').textContent} yaw   ${element('words').textContent}   ${element('status').textContent}`, 10, 508);
   resolve();
  };
 });
 const blob = await new Promise(resolve => sheet.toBlob(resolve, 'image/jpeg', .85));
 await fetch(`/api/record/${test.name}/${name}`, {method: 'PUT', body: blob});
}

async function runTest() {
 const tracker = input.tracker;
 if (test || !tracker?.shape) return;
 const {name} = await (await fetch('/api/record/start', {method: 'POST'})).json();
 const poses = POSES(tracker.side), results = [];
 test = {name, step: -1, phase: 'ready'};
 frameLog.length = 0;
 element('report').hidden = true;
 element('prompt').hidden = false;
 element('test').disabled = true;
 document.activeElement?.blur();  // so the space bar measures a pose instead of pressing a button
 recenter();
 for (const [index, pose] of poses.entries()) {
  Object.assign(test, {step: index, phase: 'ready'});
  showGuide(pose.show, tracker.side);
  text('promptStep', `Pose ${index + 1} of ${poses.length} · the blue hand shows it`);
  text('promptText', pose.say);
  text('promptClock', 'Hold the pose, then press Space.   S skips this pose · Esc ends the test');
  element('promptClock').dataset.hold = 'false';
  const key = await pressed();
  if (key === 'Escape') break;
  if (key === 'KeyS') { results.push(null); continue; }
  test.phase = 'hold';
  element('promptClock').dataset.hold = 'true';
  text('promptClock', 'Measuring… keep holding');
  await sleep(MEASURE_MS / 2);
  snapshot(`pose-${String(index + 1).padStart(2, '0')}.jpg`, `Pose ${index + 1}: ${pose.say}`);
  await sleep(MEASURE_MS / 2);
  test.phase = 'shown';
  const result = scorePose(pose, frameLog.filter(frame => frame.step === index && frame.phase === 'hold'));
  results.push(result);
  const off = Object.entries(result.ok).filter(([, ok]) => !ok).map(([axis]) => axis === 'closed' ? 'pinch' : axis);
  text('promptClock', result.tracked < 80 ? `Tracked in only ${result.tracked}% of the frames`
   : `Read roll ${signed(result.roll)}, pitch ${signed(result.pitch)}, yaw ${signed(result.yaw)}` +
     (result.closed === null ? '' : `, pinch ${result.closed ? 'closed' : 'open'}`) + (off.length ? ` · off: ${off.join(', ')}` : ' · as asked'));
  element('promptClock').dataset.hold = String(result.pass);
  await sleep(RESULT_MS);
 }
 showGuide(null);
 const summary = summarize(poses, frameLog, {side: tracker.side, forward: tracker.forward, flat: tracker.flat, open: tracker.shape.open});
 summary.skipped = poses.map((_, index) => index).filter(index => !results[index]);
 await fetch(`/api/record/${name}/summary.json`, {method: 'PUT', body: JSON.stringify(summary, null, 1)});
 await fetch('/api/record/stop', {method: 'POST'});
 test = null;
 element('prompt').hidden = true;
 element('test').disabled = false;
 const cell = (value, good) => `<td class="${good ? 'good' : 'bad'}">${value}</td>`;
 const done = summary.poses.filter((_, index) => results[index]);
 element('report').innerHTML = `<p><b>Pose test ${name}</b> · ${done.filter(pose => pose.pass).length} of ${done.length} measured poses read as asked</p>
  <table><tr><th>Pose</th><th>Tracked</th><th>Roll</th><th>Pitch</th><th>Yaw</th><th>Pinch</th><th></th></tr>${done.map(pose =>
   `<tr><td>${pose.say}</td>${cell(pose.tracked + '%', pose.tracked >= 80)}${['roll', 'pitch', 'yaw'].map(axis =>
    cell(pose[axis] === null ? '—' : signed(pose[axis]), pose.ok[axis])).join('')}${
    cell(pose.closed === null ? '—' : pose.closed ? 'closed' : 'open', pose.ok.closed)}${cell(pose.pass ? 'ok' : 'off', pose.pass)}</tr>`).join('')}
  </table><p><button id="closeReport">Close</button></p>`;
 element('report').hidden = false;
 element('closeReport').onclick = () => { element('report').hidden = true; };
}
element('test').onclick = runTest;

// A plain recording with no prompts, for catching a pose that goes wrong: every frame and what was made of it,
// saved by the bridge like a pose test. Key: C (capture), 10 seconds.
async function record(seconds = 10) {
 const tracker = input.tracker;
 if (test || capture) return null;
 const {name} = await (await fetch('/api/record/start', {method: 'POST'})).json();
 capture = {name, until: performance.now() + 1000 * seconds};
 await sleep(1000 * seconds);
 capture = null;
 await fetch(`/api/record/${name}/summary.json`, {method: 'PUT', body: JSON.stringify({setup: {
  side: tracker?.side, forward: tracker?.forward, flat: tracker?.flat, open: tracker?.shape?.open}, capture: true}, null, 1)});
 await fetch('/api/record/stop', {method: 'POST'});
 return name;
}
window.trackRecord = record;

input.start();
