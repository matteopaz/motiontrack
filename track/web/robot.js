// The tracked hand driving the simulated Panda: each camera frame's hand pose becomes a gripper target (mapping.js)
// and goes to the sim (track/sim.py), whose scene is drawn here.
import {angleBetween, distance, matrixFromQuaternion} from './geometry.js';
import {HandInput} from './hand-input.js';
import {Teleop} from './mapping.js';
import {handAngles} from './pose.js';
import {createRobotScene} from './robot-scene.js';

const element = id => document.getElementById(id);
const text = (id, value) => { const node = element(id); if (node.textContent !== value) node.textContent = value; };
const signed = value => (value > 0 ? '+' : value < 0 ? '−' : '') + Math.abs(Math.round(value)) + '°';
const simulator = `ws://127.0.0.1:${Number(new URLSearchParams(location.search).get('sim')) || 8012}/ws`;
// Control starts once the hand has kept still this long (within STILL_RAD and STILL_M), so that the pose taken
// as the start is one the hand is really in, not a frame of the tracker still settling.
const STILL_MS = 200, STILL_RAD = .14, STILL_M = .015;

const scene = createRobotScene(element('scene'));
const teleop = new Teleop({gain: Number(localStorage.getItem('robot-gain')) || 2});
let socket = null, model = null, state = null, stateAt = -Infinity;
let hand = null, holding = true, target = null, starting = false;
const recent = [];  // the last tracked hand poses, newest last: {time, position, q}
// Range calibration: while `sweep` is set, the palm's positions are collected instead of driving the arm.
const SWEEP_MIN_FRAMES = 45, SWEEP_MIN_M = .08;
let sweep = null, rangeNote = '';
const savedRange = () => { try { return JSON.parse(localStorage.getItem('robot-range')); } catch { return null; } };
const extent = (values, share) => [...values].sort((a, b) => a - b)[Math.round(share * (values.length - 1))];

// ---- the sim ----
const send = message => { if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(message)); };
const usable = () => Boolean(socket && state && !state.error && state.owner && performance.now() - stateAt < 500);
// Where the gripper is now, as the mapping wants it: grip point and xyzw quaternion.
function gripper() {
 const [w, x, y, z] = state.eef.q;
 return {p: state.eef.p, q: [x, y, z, w]};
}
// Whether the hand has been tracked without a break and kept still for STILL_MS.
function still(now) {
 const latest = recent.at(-1), window = recent.filter(entry => now - entry.time <= STILL_MS + 50);
 return Boolean(latest) && now - latest.time < 100 && recent.length > window.length &&
  window.every(entry => angleBetween(entry.q, latest.q) < STILL_RAD && distance(entry.position, latest.position) < STILL_M);
}

function pause() {
 starting = false;
 teleop.release();
 if (!holding) send({type: 'hold'});
 holding = true;
 target = null;
}

function apply(next) {
 const fresh = !state || next.epoch !== state.epoch;
 state = next;
 stateAt = performance.now();
 if (fresh) pause();  // a new try starts with the arm back at its start pose: take up the hand afresh
 scene.apply(state.poses);
}

function connect() {
 const ws = new WebSocket(simulator);
 ws.binaryType = 'arraybuffer';
 let pending = null;
 ws.onmessage = event => {
  if (typeof event.data !== 'string') {  // the meshes, following the model they belong to
   model = pending;
   state = null;
   scene.build(model, event.data);
   socket = ws;
   apply(model);
   teleop.setRange(savedRange(), state.arm.box);
   const select = element('task');
   select.replaceChildren(...model.tasks.map(({name, label}) => new Option(label, name)));
   select.value = model.task;
   select.disabled = false;
   return;
  }
  const message = JSON.parse(event.data);
  if (message.type === 'model') pending = message;
  else if (message.type === 'state' && socket === ws) apply(message);
 };
 ws.onclose = () => {
  if (socket === ws) { socket = null; pause(); }
  setTimeout(connect, 1000);
 };
}

// ---- the hand ----
const input = new HandInput({
 preview: element('preview'),
 onSide: side => { element('side').value = side ?? ''; },
 onFrame: ({out, log, now}) => {
  const seen = Boolean(out?.pose) && (out.status === 'tracked' || out.status === 'held');
  hand = seen ? {position: out.pose.position, rotation: out.pose.rotation, angles: out.pose.angles,
   closed: out.closed && element('pinch').checked} : null;
  if (out?.status === 'tracked') recent.push({time: now, position: out.pose.position, q: out.pose.q}); else recent.length = 0;
  while (recent.length && now - recent[0].time > 1000) recent.shift();
  if (sweep && out?.status === 'tracked') sweep.push(out.pose.position);
  if (starting && usable() && still(now)) { starting = false; teleop.engage(hand, gripper()); }
  if (!teleop.engaged) return false;
  if (!usable()) { pause(); return false; }
  const next = teleop.update(hand, gripper(), now);
  if (next) {
   send({type: 'pose', epoch: state.epoch, p: next.p, q: next.q, open: next.opening, t: log.t});
   holding = false;
   target = next;
  } else if (!holding) {
   send({type: 'hold'});  // the hand is gone: the arm stops where it is and keeps its grip
   holding = true;
   target = null;
  }
  return false;
 },
});

// ---- controls ----
// E: control starts as soon as the hand is seen and still (straight away if it already is); E again stops it.
function toggle() {
 if (teleop.engaged || starting) return pause();
 if (!sweep && usable()) starting = true;
}
const grip = () => { teleop.latch = !teleop.latch; };
// Range calibration: the first press starts collecting where the palm goes; the second takes the box it swept
// (its 2nd to 98th percentile on each axis, so one stray reading does not set an edge) and sets the gains so that
// box is as big for the hand as the arm's whole range is for the gripper.
function range() {
 if (!state) return;
 if (!sweep) { pause(); sweep = []; rangeNote = ''; return; }
 const axes = [0, 1, 2].map(i => sweep.map(p => p[i]));
 const box = {low: axes.map(values => extent(values, .02)), high: axes.map(values => extent(values, .98))};
 const size = box.high.map((v, i) => v - box.low[i]);
 const enough = sweep.length >= SWEEP_MIN_FRAMES && size.every(v => v >= SWEEP_MIN_M);
 sweep = null;
 if (!enough) { rangeNote = 'Too little movement to set a range from. Press C and sweep further in every direction.'; return; }
 localStorage.setItem('robot-range', JSON.stringify(box));
 teleop.setRange(box, state.arm.box);
}
function clearRange() {
 pause();
 sweep = null;
 localStorage.removeItem('robot-range');
 teleop.setRange(null);
 rangeNote = '';
}
const reset = () => send({type: 'reset'});
// A new forward turns the hand's axes under the mapping, so control pauses and a calibrated range no longer holds.
const forward = () => { if (input.setForward()) clearRange(); };
element('engage').onclick = toggle;
element('grip').onclick = grip;
element('reset').onclick = reset;
element('forward').onclick = forward;
element('range').onclick = range;
element('clear-range').onclick = clearRange;
element('relearn').onclick = () => input.relearn();
element('side').onchange = event => input.useSide(event.target.value || null);
element('view').onclick = () => scene.resetView();
element('save').onclick = () => send({type: 'save', source: 'hand'});
element('task').onchange = event => {
 event.target.disabled = true;
 send({type: 'task', name: event.target.value});
};
const lean = element('lean');
teleop.lean = Number(localStorage.getItem('robot-lean') ?? 1);
lean.value = teleop.lean;
lean.oninput = () => {
 teleop.lean = lean.valueAsNumber;
 localStorage.setItem('robot-lean', String(teleop.lean));
};
const gain = element('gain');
gain.value = teleop.gain;
gain.oninput = () => {
 teleop.gain = gain.valueAsNumber;
 localStorage.setItem('robot-gain', String(teleop.gain));
 // Changing the gain mid-movement would make the gripper jump: carry on from where it is.
 if (teleop.engaged && hand && state) teleop.anchor(hand, target ?? gripper());
};
window.addEventListener('keydown', event => {
 if (event.metaKey || event.ctrlKey || event.altKey || event.repeat) return;
 const action = {KeyE: toggle, Space: grip, KeyR: reset, KeyF: forward, KeyC: range, Escape: () => { sweep = null; pause(); }}[event.code];
 if (!action) return;
 event.preventDefault();  // so Space does not also press whichever button was clicked last
 document.activeElement?.blur();
 action();
});
document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });

// ---- drawing ----
let lastHud = -Infinity;
function hud() {
 element('status').dataset.ok = String(input.ok);
 text('status', input.status);
 text('hint', input.hint);
 text('numbers', input.numbers);
 const live = usable();
 text('control', !socket ? 'Connecting to the arm (start it with: npm run track:sim)'
  : state?.error ? `The simulation stopped: ${state.error} Press R.`
  : state && !state.owner ? 'Another page is driving the arm'
  : starting ? (hand ? 'Hold your hand still for a moment…' : 'Show your hand to the phone and hold it still…')
  : !teleop.engaged ? (hand ? 'Ready. Hold your hand as is comfortable and press E: the gripper takes it from there.' : 'Show your hand to the phone.')
  : hand ? 'The arm is following your hand' : 'Hand not seen: the arm is holding still');
 element('control').dataset.ok = String(live && teleop.engaged && Boolean(hand));
 text('engage', teleop.engaged ? 'Pause' : starting ? 'Cancel' : 'Start');
 element('engage').disabled = !teleop.engaged && !starting && !live;
 text('grip', teleop.latch ? 'Open gripper' : 'Close gripper');
 text('gain-value', teleop.range ? teleop.gains.map(value => value.toFixed(1)).join(' / ') + '× from your range' : `${teleop.gain.toFixed(1)}×`);
 gain.disabled = Boolean(teleop.range);
 text('lean-value', `${teleop.lean.toFixed(1)}×`);
 element('clear-range').hidden = !teleop.range;
 text('range', sweep ? 'Done' : teleop.range ? 'Recalibrate range' : 'Calibrate range');
 element('prompt').hidden = !sweep;
 const cm = value => Math.round(100 * value);
 if (sweep) {
  const size = sweep.length ? [0, 1, 2].map(i => Math.max(...sweep.map(p => p[i])) - Math.min(...sweep.map(p => p[i]))) : [0, 0, 0];
  text('promptStep', 'Calibrating your range');
  text('promptText', 'Move your hand to every edge of the space you want to use');
  text('promptClock', `So far ${cm(size[0])} cm forward and back, ${cm(size[1])} cm across, ${cm(size[2])} cm up and down.   C when done · Esc cancels`);
 }
 const used = teleop.range?.hand;
 text('range-note', rangeNote || (used ? `Your range: ${cm(used.high[0] - used.low[0])} cm forward and back, ${cm(used.high[1] - used.low[1])} cm across, ` +
  `${cm(used.high[2] - used.low[2])} cm up and down. That much hand travel now covers the arm's whole reach, from wherever you start.` : ''));
 for (const axis of ['roll', 'pitch', 'yaw']) text(`hand-${axis}`, hand ? signed(hand.angles[axis]) : '—');
 if (!state) return;
 // The gripper's turn, read the way the hand's is: as the hand pose that would ask for the pose the gripper has.
 // While the arm keeps up, the two rows match.
 const [w, x, y, z] = state.eef.q;
 const asHand = teleop.engaged ? handAngles(teleop.handFor(matrixFromQuaternion([x, y, z, w]))) : null;
 for (const axis of ['roll', 'pitch', 'yaw']) text(`grip-${axis}`, asHand ? signed(asHand[axis]) : '—');
 element('task-status').dataset.ok = String(state.success);
 text('task-status', state.success ? `Done in ${state.elapsed.toFixed(1)} s` : state.goal + (state.elapsed ? ` ${state.elapsed.toFixed(1)} s` : ''));
 text('gripper', `Gripper ${state.closed ? 'closed' : 'open'} · ${Math.round(1000 * state.opening)} mm` +
  (teleop.latch ? ' · held closed by Space' : hand?.closed ? ' · pinch' : ''));
 const arm = state.arm;
 const stops = arm.stops.map(joint => joint + 1);
 text('arm', !state.following ? 'Arm holding still'
  : `Gripper ${(100 * arm.position).toFixed(1)} cm and ${Math.round(arm.turn * 180 / Math.PI)}° from where your hand asks` +
    (stops.length ? ` · joint ${stops.join(', ')} at the end of its travel` : ''));
 element('save').disabled = !state.scored || !state.run.steps || state.run.saved;
 text('save', state.run.saved ? 'Saved' : `Save run (${state.run.count} kept)`);
}
function draw(now) {
 requestAnimationFrame(draw);  // first, so that nothing below can stop the drawing for good
 scene.target(teleop.engaged && target ? target.p : null, state?.table_z ?? 0);
 scene.render();
 if (now - lastHud > 65) { lastHud = now; hud(); }
}

connect();
input.start();
requestAnimationFrame(draw);
