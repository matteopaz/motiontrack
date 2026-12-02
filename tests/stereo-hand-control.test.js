import test from 'node:test';
import assert from 'node:assert/strict';
import {Quaternion, Vector3} from 'three';
import {palmDownRotation, palmToCameraRotation, StereoHandControl} from '../web/stereo-hand-control.js';
import {palmOrientation} from '../web/hand-orientation.js';

const width = 480, height = 270;
const camera = {
 focalPx: 330, cx: width / 2, cy: height / 2,
 xAxis: [1, 0, 0], yAxis: [0, 1, 0], zAxis: [0, 0, 1],
};
function frame(depth = .55, {closed = false, stereo = true, x = 0, score = .99} = {}) {
 const world = Array.from({length: 21}, () => ({x:0, y:-.045, z:0}));
 for (const [i, dx] of [.039, .013, -.013, -.039].entries()) {
  const base = 5 + 4 * i;
  for (let bone = 0; bone < 4; bone++) {
   world[base + bone] = {x:dx, y:.024 + (closed ? [0, .022, .012, -.006][bone] : .018 * bone), z:0};
  }
 }
 const landmarks = world.map(p => ({
  x: (camera.cx + .5 + camera.focalPx * (p.x + x) / depth) / width,
  y: (camera.cy + .5 + camera.focalPx * (p.y - .0102) / depth) / height,
 }));
 return {camera, width, height, position: stereo ? [-depth, x, 0] : null, trackingResult: {
  world: [world], landmarks: [landmarks], handedness: [[{categoryName:'Right', score}]],
 }};
}

function projectedFrame(depth, {tilt = .3, patchNoise = [], drop = false, closed = false} = {}) {
 const input = frame(.55, {closed});
 const world = input.trackingResult.world[0];
 const origin = world[0];
 const rotation = new Quaternion().setFromAxisAngle(new Vector3(1, 0, 0), tilt);
 const palm = [0, 5, 9, 13, 17];
 const center = palm.reduce((sum, i) => sum.add(world[i]), new Vector3()).multiplyScalar(.2);
 const shape = world.map(p => new Vector3(p.x, p.y, p.z).sub(center).applyQuaternion(rotation));
 input.trackingResult.world[0] = shape.map(p => p.clone().multiplyScalar(.85));
 input.trackingResult.landmarks[0] = shape.map(({x, y, z}) => ({
  x: (camera.cx + .5 + camera.focalPx * x / (depth + z)) / width,
  y: (camera.cy + .5 + camera.focalPx * y / (depth + z)) / height,
 }));
 input.camera = {...camera, width, height, baselineMeters: .0193, revision:1};
 input.patches = drop ? null : {
  palm: palm.map((index, i) => depth + shape[index].z + (patchNoise[i] ?? 0)),
  interior: [depth, depth + .4 * shape[5].z, depth + .4 * shape[17].z],
 };
 return input;
}

test('reference preserves absolute wrist orientation and gain changes preserve the current target', () => {
 const control = new StereoHandControl(new Vector3(0, 0, .48), 2);
 const input = frame();
 control.ingest(input, 10);
 assert.equal(control.enable(500), false);
 assert.equal(control.enable(20), true);
 assert.ok(control.renderRotation.angleTo(palmOrientation(input.trackingResult.world[0], 'Right', {averageKnuckles:true})) < 1e-7);
 control.ingest(frame(.55, {x:.025}), 44);
 assert.ok(control.target().distanceTo(new Vector3(0, .050, .48)) < 1e-9);
 control.setGain(3, 45);
 assert.ok(control.target().distanceTo(new Vector3(0, .050, .48)) < 1e-9);
 control.ingest(frame(.55, {x:.045}), 78);
 assert.ok(control.target().distanceTo(new Vector3(0, .110, .48)) < 1e-9);
 control.recenter(80);
 assert.ok(control.target().distanceTo(new Vector3(0, 0, .48)) < 1e-9);
});

test('grip requires two recent observations and holds through an ambiguous or missing frame', () => {
 const control = new StereoHandControl(new Vector3());
 control.ingest(frame(), 10);
 control.ingest(frame(.55, {closed:true, score:.85}), 43);
 assert.equal(control.gripOpen, true);
 control.ingest({}, 76);
 control.ingest(frame(.55, {closed:true, score:.85}), 109);
 assert.equal(control.gripOpen, true);
 control.ingest(frame(.55, {closed:true, score:.85}), 142);
 assert.equal(control.gripOpen, false);
 control.ingest(frame(.55, {score:.85}), 175);
 assert.equal(control.gripOpen, false);
 control.ingest(frame(.55, {score:.85}), 208);
 assert.equal(control.gripOpen, true);
});

test('recenter corrects height, reach and wrist rotation for a camera pitched up 30 degrees', () => {
 const home = new Vector3(0, 0, .48);
 const control = new StereoHandControl(home, 2);
 control.reference = palmDownRotation;
 const pitch = Math.PI / 6;
 const sin = Math.sin(pitch), cos = Math.cos(pitch);
 const wristTurn = new Quaternion().setFromAxisAngle(new Vector3(0, 0, 1), .2);
 function pitchedFrame(forward = 0, up = 0, turnWrist = false) {
  const input = frame();
  input.position = [-.55 + cos * forward - sin * up, 0, sin * forward + cos * up];
  const joints = input.trackingResult.world[0];
  input.trackingResult.world[0] = joints.map(point => {
   // Convert the flat palm from simulation axes into the tilted camera's axes.
   const p = new Vector3(point.y, point.x, 0);
   if (turnWrist) p.applyQuaternion(wristTurn);
   return {x: p.y, y: -(sin * p.x + cos * p.z), z: -(cos * p.x - sin * p.z)};
  });
  return input;
 }
 control.ingest(pitchedFrame(), 10);
 assert.equal(control.recenter(10), true);
 assert.ok(control.renderRotation.angleTo(palmDownRotation) < 1e-7);
 assert.equal(control.enable(10), true);

 // Allow the existing depth filter to settle at each measured position.
 for (let time = 43; time <= 703; time += 33) {
  control.ingest(pitchedFrame(.02, 0, true), time);
  control.render(time, .033);
 }
 assert.ok(control.renderPosition.distanceTo(new Vector3(.04, 0, .48)) < .0001, control.renderPosition.toArray().join(', '));
 assert.ok(control.renderRotation.angleTo(wristTurn.clone().multiply(palmDownRotation)) < .001);

 for (let time = 736; time <= 1396; time += 33) {
  control.ingest(pitchedFrame(0, .02), time);
  control.render(time, .033);
 }
 assert.ok(control.renderPosition.distanceTo(new Vector3(0, 0, .52)) < .0001, control.renderPosition.toArray().join(', '));

 control.ingest({...pitchedFrame(), position:null}, 1429);
 assert.equal(control.recenter(1429), false);
});

test('a partially curled hand stays open, a full fist closes, and a clear release opens immediately', () => {
 const control = new StereoHandControl(new Vector3());
 control.ingest(frame(), 10);
 for (const time of [43, 76, 109]) {
  const partial = frame(.55, {closed:true});
  partial.trackingResult.world[0].splice(5, 4, ...frame().trackingResult.world[0].slice(5, 9));
  control.ingest(partial, time);
  assert.equal(control.gripOpen, true);
 }
 control.ingest(frame(.55, {closed:true}), 142);
 assert.equal(control.gripOpen, true);
 control.ingest(frame(.55, {closed:true}), 175);
 assert.equal(control.gripOpen, false);
 control.ingest(frame(), 208);
 assert.equal(control.gripOpen, true);
});

test('coherent motion starts promptly and a stopped hand settles at the measured position', () => {
 const control = new StereoHandControl(new Vector3());
 control.ingest(frame(), 10);
 assert.equal(control.enable(10), true);
 control.ingest(frame(.55, {x:.02}), 43);
 control.render(43, 1 / 60);
 control.ingest(frame(.55, {x:.04}), 76);
 control.render(90, 1 / 60);
 assert.ok(control.renderPosition.y > .02 && control.renderPosition.y < .04);
 for (let time = 109; time <= 340; time += 33) {
  control.ingest(frame(.55, {x:.04}), time);
  control.render(time, 1 / 30);
 }
 assert.ok(Math.abs(control.renderPosition.y - .04) < .0003);
});

test('damped translation rejects alternating lateral jitter at 2x gain', () => {
 const control = new StereoHandControl(new Vector3(), 2);
 control.ingest(frame(), 10);
 control.enable(10);
 let peak = 0;
 for (let i = 1; i <= 60; i++) {
  const time = 10 + i * 16;
  control.ingest(frame(.55, {x:i % 2 ? .003 : -.003}), time);
  control.render(time, .016);
  peak = Math.max(peak, Math.abs(control.renderPosition.y));
 }
 assert.ok(peak < .0015, `peak jitter ${peak} m`);
});

test('holds wrist orientation through an isolated pitch error and tracks a confirmed turn', () => {
 const control = new StereoHandControl(new Vector3());
 control.ingest(frame(), 10);
 control.enable(10);
 const neutral = control.renderRotation.clone();
 const glitched = frame(.55, {x:.02});
 glitched.trackingResult.world[0][9].z = .08;
 control.ingest(glitched, 43);
 control.render(43, .033);
 assert.ok(control.renderRotation.angleTo(neutral) < 1e-7);
 assert.ok(Math.abs(control.target().y - .02) < 1e-9);
 control.ingest(frame(.55, {x:.02}), 76);
 const pitch = new Quaternion().setFromAxisAngle(new Vector3(1, 0, 0), Math.PI / 6);
 for (let time = 109; time <= 406; time += 33) {
  const input = frame(.55, {x:.02});
  input.trackingResult.world[0] = input.trackingResult.world[0]
   .map(p => new Vector3(p.x, p.y, p.z).applyQuaternion(pitch));
  control.ingest(input, time);
  control.render(time, .033);
 }
 assert.ok(Math.abs(control.renderRotation.angleTo(neutral) - Math.PI / 6) < .002);
});

test('short depth gap holds range, follows the image laterally and expires', () => {
 const control = new StereoHandControl(new Vector3());
 control.ingest(frame(.55, {stereo:false}), 10);
 assert.equal(control.ready(20), false);
 for (let time = 43; time <= 207; time += 33) control.ingest(frame(), time);
 control.ingest(frame(.53, {stereo:false, x:.018}), 230);
 assert.equal(control.position.latest.source, 'bridge');
 assert.equal(control.position.latest.value.x, -.55);
 assert.ok(Math.abs(control.position.latest.value.y - .018 * .55 / .53) < .001);
 control.ingest(frame(.52, {stereo:false}), 460);
 assert.equal(control.ready(460), false);
 assert.equal(control.position.latest.time, 230);
});

test('depth rejects an isolated reacquisition outlier and blends back toward corroborated range', () => {
 const control = new StereoHandControl(new Vector3(), 3);
 control.ingest(frame(.55), 10);
 control.enable(10);
 control.ingest(frame(.60, {stereo:false}), 27);
 control.ingest(frame(.80), 44);
 assert.equal(control.position.latest.value.x, -.55);
 control.ingest(frame(.63), 61);
 assert.equal(control.position.latest.value.x, -.55);
 control.ingest(frame(.63), 78);
 assert.equal(control.position.latest.source, 'stereo');
 assert.ok(control.position.latest.value.x < -.55 && control.position.latest.value.x > -.57);
 for (let t = 95; t <= 650; t += 17) control.ingest(frame(.63), t);
 assert.ok(Math.abs(control.position.latest.value.x + .63) < .001);
});

test('learns hand scale, tracks forward motion during a brief stereo gap, and expires', () => {
 const control = new StereoHandControl(new Vector3(), 2);
 for (let i = 0; i < 15; i++) control.ingest(projectedFrame(.50), i * 16);
 assert.ok(control.fusion.calibrated);
 assert.ok(Math.abs(control.position.latest.value.x + .50) < .003);
 assert.equal(control.enable(224), true);
 for (let i = 1; i <= 12; i++) {
  control.ingest(projectedFrame(.50 + .004 * i, {drop:true}), 224 + i * 16);
  control.render(224 + i * 16, .016);
 }
 assert.equal(control.position.latest.source, 'mono');
 assert.ok(control.position.latest.value.x < -.527);
 assert.equal(control.canRecenter(416), false);
 control.ingest(projectedFrame(.548, {drop:true}), 650);
 assert.equal(control.ready(650), false);
});

test('uses the same palm center when stereo support switches between a tilted wrist and its knuckles', () => {
 const control = new StereoHandControl(new Vector3());
 for (let i = 0; i < 20; i++) control.ingest(projectedFrame(.49, {tilt:.55}), i * 17);
 assert.equal(control.enable(323), true);
 for (let i = 1; i < 30; i++) {
  const input = projectedFrame(.49, {tilt:.55, patchNoise:[.18, 0, 0, 0, -.15]});
  if (i % 2) input.patches.palm[2] = null;
  else input.patches.interior[1] = null;
  control.ingest(input, 323 + i * 17);
  assert.equal(control.position.latest.source, 'stereo');
  assert.ok(control.target().length() < .005);
 }
});

test('rejects a depth jump from all patches until a second frame confirms it', () => {
 const control = new StereoHandControl(new Vector3());
 for (let i = 0; i < 13; i++) control.ingest(projectedFrame(.50), i * 17);
 control.enable(204);
 const input = projectedFrame(.50);
 input.patches.palm = input.patches.palm.map(depth => depth + .16);
 input.patches.interior = input.patches.interior.map(depth => depth + .16);
 control.ingest(input, 221);
 assert.equal(control.position.latest.source, 'mono');
 assert.ok(control.target().length() < .001);
 control.ingest(projectedFrame(.50), 238);
 assert.equal(control.position.latest.source, 'stereo');
 assert.ok(control.target().length() < .001);
});

test('keeps the last depth when closing the hand would create a false monocular range jump', () => {
 const control = new StereoHandControl(new Vector3());
 for (let i = 0; i < 12; i++) control.ingest(projectedFrame(.50), i * 17);
 control.enable(187);
 control.ingest(projectedFrame(.54, {drop:true, closed:true}), 204);
 assert.equal(control.position.latest.source, 'bridge');
 assert.ok(control.target().length() < .001);
});

test('a rigid stereo palm vetoes false monocular pitch and still follows a real wrist turn', () => {
 const control = new StereoHandControl(new Vector3());
 for (let i = 0; i < 16; i++) control.ingest(projectedFrame(.46), i * 17);
 control.enable(255);
 const initial = control.renderRotation.clone();
 for (let i = 1; i <= 6; i++) {
  const input = projectedFrame(.46);
  input.trackingResult.world[0].forEach(point => point.applyAxisAngle(new Vector3(1, 0, 0), .38));
  control.ingest(input, 255 + i * 17);
  control.render(255 + i * 17, .017);
 }
 assert.ok(control.renderRotation.angleTo(initial) < .04);
 for (let i = 7; i <= 30; i++) {
  control.ingest(projectedFrame(.46, {tilt:.68}), 255 + i * 17);
  control.render(255 + i * 17, .017);
 }
 assert.ok(Math.abs(control.renderRotation.angleTo(initial) - .38) < .04);
});

test('recenter with the palm square to the camera maps an upright hand, and a flat hand points down', () => {
 const home = new Vector3(0, 0, .48);
 const control = new StereoHandControl(home, 1);
 assert.equal(control.reference, palmToCameraRotation);
 const upright = frame();
 control.ingest(upright, 10);
 const measured = control.rotation.latest.value.clone();
 assert.equal(control.recenter(10), true);
 // Fingers up, palm forward.
 assert.ok(new Vector3(0, 1, 0).applyQuaternion(control.renderRotation).distanceTo(new Vector3(0, 0, 1)) < 1e-7);
 assert.ok(new Vector3(0, 0, 1).applyQuaternion(control.renderRotation).distanceTo(new Vector3(1, 0, 0)) < 1e-7);
 assert.equal(control.enable(10), true);

 // Moving the hand along its own fingers raises the target; along its palm normal moves it forward.
 const fingers = new Vector3(0, 1, 0).applyQuaternion(measured);
 const palm = new Vector3(0, 0, 1).applyQuaternion(measured);
 let clock = 43;
 const moved = (direction, expected) => {
  const start = new Vector3().fromArray(frame().position);
  for (const end = clock + 660; clock <= end; clock += 33) {
   const time = clock;
   const input = frame();
   input.position = start.clone().addScaledVector(direction, .02).toArray();
   control.ingest(input, time);
  }
  assert.ok(control.target().distanceTo(home.clone().add(expected)) < 1e-4, control.target().toArray().join(', '));
 };
 moved(fingers, new Vector3(0, 0, .02));

 // Tipping the hand forward a quarter turn about its knuckle line lays it flat: the gripper's reset pose.
 const tip = new Quaternion().setFromAxisAngle(new Vector3(1, 0, 0).applyQuaternion(measured), Math.PI / 2);
 const flat = control.cameraToWorkspace.clone().multiply(tip).multiply(measured);
 assert.ok(flat.angleTo(palmDownRotation) < 1e-6, String(flat.angleTo(palmDownRotation)));
 moved(palm, new Vector3(.02, 0, 0));
});

test('with the pinch gesture, thumb to index finger closes the gripper and a fist does not', () => {
 const control = new StereoHandControl(new Vector3());
 control.gripGesture = 'pinch';
 // Palm width in these frames is 7.8 cm (index knuckle to little-finger knuckle). The index fingertip is
 // landmark 8; the thumb tip (landmark 4) is placed the given distance from it.
 const pinched = gap => {
  const input = frame();
  const world = input.trackingResult.world[0];
  world[4] = {x: world[8].x + gap, y: world[8].y, z: 0};
  return input;
 };
 let time = 0;
 const feed = input => control.ingest(input, time += 33);
 feed(pinched(.08));
 feed(frame(.55, {closed: true}));
 feed(frame(.55, {closed: true}));
 assert.equal(control.gripOpen, true);   // a fist with the thumb away from the index finger changes nothing
 feed(pinched(.045));
 feed(pinched(.045));
 assert.equal(control.gripOpen, true);   // 4.5 cm apart is not a pinch
 feed(pinched(.012));
 assert.equal(control.gripOpen, true);   // one frame is not enough
 feed(pinched(.012));
 assert.equal(control.gripOpen, false);
 feed(pinched(.045));
 feed(pinched(.045));
 assert.equal(control.gripOpen, false);  // stays closed until the fingers are clearly apart
 feed(pinched(.07));
 feed(pinched(.07));
 assert.equal(control.gripOpen, false);  // two open frames are not enough: a closed pinch is sticky
 feed(pinched(.012));                    // and a break starts the count again
 for (let i = 0; i < 3; i++) feed(pinched(.07));
 assert.equal(control.gripOpen, false);
 for (let i = 0; i < 3; i++) feed(pinched(.07));
 assert.equal(control.gripOpen, true);   // clearly apart for 0.13 s
});

test('the pinch state is kept while the fingertips are out of the picture or the hand is uncertain', () => {
 const control = new StereoHandControl(new Vector3());
 control.gripGesture = 'pinch';
 const pinched = (gap, {offscreen = false, score = .99} = {}) => {
  const input = frame(.55, {score});
  const world = input.trackingResult.world[0];
  world[4] = {x: world[8].x + gap, y: world[8].y, z: 0};
  if (offscreen) input.trackingResult.landmarks[0][8] = {x: .5, y: 1.01};
  return input;
 };
 let time = 0;
 const feed = input => control.ingest(input, time += 33);
 feed(pinched(.012));
 feed(pinched(.012));
 assert.equal(control.gripOpen, false);
 for (let i = 0; i < 4; i++) feed(pinched(.07, {offscreen: true}));  // "open" guessed with the fingertip cut off
 assert.equal(control.gripOpen, false);
 for (let i = 0; i < 4; i++) feed(pinched(.07, {score: .7}));        // "open" from an uncertain hand
 assert.equal(control.gripOpen, false);
 for (let i = 0; i < 3; i++) control.ingest({}, time += 33);         // hand not found at all
 assert.equal(control.gripOpen, false);
 for (let i = 0; i < 12; i++) feed(pinched(.07));
 assert.equal(control.gripOpen, true);                               // seen clearly apart again for long enough
});

test('the pose is held while the fingers close, then follows the hand again', () => {
 const run = hold => {
  const control = new StereoHandControl(new Vector3());
  control.gripGesture = 'pinch';
  control.pinchHold = hold;
  let time = 0;
  // The hand at sideways offset x (metres) with the thumb tip `gap` metres from the index fingertip.
  const feed = (x, gap) => {
   const input = frame(.55, {x});
   const world = input.trackingResult.world[0];
   world[4] = {x: world[8].x + gap, y: world[8].y, z: 0};
   control.ingest(input, time += 33);
  };
  for (let i = 0; i < 4; i++) feed(0, .07);
  control.enable(time);
  const start = control.target().clone();
  // The fingers close over four frames while the tracked hand drifts 3 cm, as a pinch makes it do.
  for (const [x, gap] of [[.008, .055], [.016, .04], [.024, .025], [.03, .012]]) feed(x, gap);
  const duringPinch = control.target().distanceTo(start);
  for (let i = 0; i < 12; i++) feed(.03, .012);   // fingers still: the hold ends after ten such frames
  const settled = control.target().clone();
  for (let i = 1; i <= 4; i++) feed(.03 + .01 * i, .012);   // a real 4 cm move with the pinch kept closed
  return {duringPinch, afterHold: settled.distanceTo(start), followed: control.target().distanceTo(settled),
   closed: !control.gripOpen};
 };
 const held = run(true), free = run(false);
 assert.ok(held.closed && free.closed);
 assert.ok(free.duringPinch > .025);                        // without the hold the drift goes to the arm
 assert.ok(held.duringPinch < .002, `${held.duringPinch}`); // with it the arm stays put while the fingers move
 assert.ok(held.afterHold < .004);                          // and does not jump when the hold ends
 assert.ok(Math.abs(held.followed - .04) < .004, `${held.followed}`);  // then it follows the hand as before
});
