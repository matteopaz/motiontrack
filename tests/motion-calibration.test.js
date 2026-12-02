import test from 'node:test';
import assert from 'node:assert/strict';
import {Vector3} from 'three';
import {CALIBRATION_STEPS, MotionCalibration, PITCH_CALIBRATION_STEPS, truePitch} from '../web/motion-calibration.js';

// A phone standing to the operator's side: "forward" runs along the camera's y, "up" along its z.
const axes = {x: new Vector3(0, 1, 0), y: new Vector3(-1, 0, 0), z: new Vector3(0, 0, 1)};
const rest = new Vector3(-.5, .1, .05);
const reaches = {rest: [0, 0, 0], forward: [.30, 0, .02], up: [.10, 0, .22], down: [.10, 0, -.12],
 left: [.12, .20, 0], right: [.12, -.18, 0]};
const point = key => rest.clone().addScaledVector(axes.x, reaches[key][0])
 .addScaledVector(axes.y, reaches[key][1]).addScaledVector(axes.z, reaches[key][2]);

// order: which point the operator goes to at each of the six prompts.
function run(order = CALIBRATION_STEPS.map(step => step.key)) {
 const calibration = new MotionCalibration();
 let time = 0;
 const captured = [];
 for (const [index, key] of order.entries()) {
  // Travel to the next point (moving samples must not be captured), then hold there.
  const from = calibration.last ?? point(key), to = point(key);
  for (let i = 1; i <= 10; i++) calibration.push(from.clone().lerp(to, i / 10), time += 33);
  for (let i = 0; i < 60 && calibration.index === index; i++) {
   const jitter = new Vector3(.003 * Math.sin(i), .003 * Math.cos(2 * i), 0);
   const got = calibration.push(to.clone().add(jitter), time += 33);
   if (got) captured.push(got);
  }
 }
 return {calibration, captured};
}

test('reaching forward, up, down, left and right gives the workspace axes and the operator’s reach', () => {
 const {calibration, captured} = run();
 assert.deepEqual(captured, ['rest', 'forward', 'up', 'down', 'left', 'right']);
 assert.ok(calibration.done);
 const result = calibration.result({forward: .57, up: .30, down: .09, left: .38, right: .38});
 assert.equal(result.error, undefined);
 for (const [camera, workspace] of [[axes.x, [1, 0, 0]], [axes.y, [0, 1, 0]], [axes.z, [0, 0, 1]]]) {
  // The forward reach rises 2 cm over 30, so the recovered axes are tipped by about 4 degrees.
  assert.ok(camera.clone().applyQuaternion(result.rotation).distanceTo(new Vector3(...workspace)) < .08);
 }
 assert.ok(Math.abs(result.hand.forward - .30) < .01 && Math.abs(result.hand.left + result.hand.right - .38) < .01);
 // Rest is the arm's start (no offset). One gain per axis, the larger of what its two directions need, so
 // every edge of the arm's range is within the operator's reach.
 const near = (value, expected) => assert.ok(Math.abs(value - expected) < .1, `${value} vs ${expected}`);
 near(result.axisGain.x, .57 / .30);
 near(result.axisGain.y, .38 / .18);   // right needs more than left (.38 / .20)
 near(result.axisGain.z, .30 / .22);   // up needs more than down (.09 / .12)
 assert.ok(result.originOffset.length() < 1e-9 && result.axisGainBack.equals(result.axisGain));
 assert.ok(result.axisGain.y * .20 >= .38 - .02 && result.axisGain.z * .12 >= .09);  // the other edges too
 assert.ok(result.rest.distanceTo(rest) < .005);
});

test('a hand that has not moved away from rest is not taken as a reach, and swapped sides are refused', () => {
 const still = new MotionCalibration();
 let time = 0;
 for (let i = 0; i < 80; i++) still.push(rest, time += 33);
 assert.equal(still.step.key, 'forward');  // rest captured, then it waits for a real reach
 const {calibration} = run(['rest', 'forward', 'up', 'down', 'right', 'left']);  // left and right swapped
 assert.match(calibration.result({forward: .5, up: .3, down: .1, left: .3, right: .3}).error, /swapped/);
});

test('with a calibrated rest point the mapping is absolute: rest is the arm’s start, extremes are its extremes', async () => {
 const {StereoHandControl} = await import('../web/stereo-hand-control.js');
 const {Quaternion} = await import('three');
 const start = new Vector3(-.24, 0, .9);
 const control = new StereoHandControl(start);
 // Camera frame = workspace frame here; hand rest at (-.5, 0, 0); forward 2x, left 3x, right 1x, up 1.5x, down .5x.
 control.calibrate(new Quaternion(), new Vector3(2, 3, 1.5), new Vector3(2, 1, .5), new Vector3(-.5, 0, 0));
 const at = (x, y, z) => {
  control.position.latest = {value: new Vector3(-.5 + x, y, z), time: 0, source: 'stereo'};
  control.anchor = control.restPoint.clone();
  control.origin = control.center.clone();
  return control.target();
 };
 assert.ok(at(0, 0, 0).distanceTo(start) < 1e-9);
 assert.ok(at(.3, 0, 0).distanceTo(new Vector3(-.24 + .6, 0, .9)) < 1e-9);
 assert.ok(at(0, .1, .1).distanceTo(new Vector3(-.24, .3, 1.05)) < 1e-9);
 assert.ok(at(0, -.1, -.1).distanceTo(new Vector3(-.24, -.1, .85)) < 1e-9);
});

test('a phone leaning back does not tilt the frame: a hand pointing straight down reads as straight down', () => {
 // The phone looks up at the operator by 30 degrees. Camera frame: x toward the camera, y to the picture's
 // right, z up the picture. In it, true up is (-sin, 0, cos) and true forward (level, toward the phone) is
 // (cos, 0, sin). The operator reaches "forward" along the line of sight, straight at the lens: (1, 0, 0).
 const tilt = Math.PI / 6, sin = Math.sin(tilt), cos = Math.cos(tilt);
 const trueUp = new Vector3(-sin, 0, cos), trueForward = new Vector3(cos, 0, sin), trueLeft = new Vector3(0, 1, 0);
 const home = new Vector3(-.6, 0, 0);
 const calibration = new MotionCalibration();
 calibration.points = {
  rest: home.clone(), forward: home.clone().add(new Vector3(.30, 0, 0)),
  up: home.clone().addScaledVector(trueUp, .20), down: home.clone().addScaledVector(trueUp, -.12),
  left: home.clone().addScaledVector(trueLeft, .20), right: home.clone().addScaledVector(trueLeft, -.18),
 };
 const result = calibration.result({forward: .5, up: .3, down: .1, left: .3, right: .3});
 assert.equal(result.error, undefined);
 const seen = direction => direction.clone().applyQuaternion(result.rotation);
 assert.ok(seen(trueUp.clone().negate()).distanceTo(new Vector3(0, 0, -1)) < 1e-6);  // down is down
 assert.ok(seen(trueForward).distanceTo(new Vector3(1, 0, 0)) < 1e-6);               // level forward is +x
 assert.ok(seen(trueLeft).distanceTo(new Vector3(0, 1, 0)) < 1e-6);
 // The reach at the lens slopes down by the tilt; only its level part counts as forward reach.
 assert.ok(Math.abs(result.hand.forward - .30 * cos) < 1e-6);
});

test('pose steps record the tracker pitch readings and truePitch stretches them', async () => {
 const {MotionCalibration, ALL_CALIBRATION_STEPS: CALIBRATION_STEPS, truePitch} = await import('../web/motion-calibration.js');
 const {Vector3} = await import('three');
 const calibration = new MotionCalibration(CALIBRATION_STEPS);
 const points = {rest: [0, 0, 0], forward: [.2, 0, 0], up: [0, 0, .2], down: [0, 0, -.2], left: [0, .2, 0], right: [0, -.2, 0]};
 // Biased readings: fingers down reads 60 degrees from down, flat 95, up 130 (all in the forward-vertical plane).
 const at = degrees => new Vector3(Math.sin(degrees * Math.PI / 180), 0, -Math.cos(degrees * Math.PI / 180));
 const poses = {poseDown: at(60), poseFlat: at(95), poseUp: at(130)};
 let time = 0;
 for (const step of CALIBRATION_STEPS) {
  let captured = null;
  for (let k = 0; k < 200 && !captured; k++) {
   time += 35;
   captured = calibration.push(new Vector3(...(points[step.key] ?? [0, 0, 0])), time, poses[step.key] ?? at(60));
  }
  assert.equal(captured, step.key);
 }
 const result = calibration.result({forward: .4, up: .4, down: .1, left: .4, right: .4});
 assert.ok(!result.error);
 assert.ok(Math.abs(result.pitch.down - 60) < .5 && Math.abs(result.pitch.flat - 95) < .5 && Math.abs(result.pitch.up - 130) < .5);
 assert.ok(Math.abs(truePitch(60, result.pitch)) < 1e-6);
 assert.ok(Math.abs(truePitch(95, result.pitch) - 90) < 1e-6);
 assert.ok(Math.abs(truePitch(130, result.pitch) - 180) < 1e-6);
 assert.ok(Math.abs(truePitch(77.5, result.pitch) - 45) < 1e-6);
 assert.equal(truePitch(40, result.pitch), 0);
 assert.equal(truePitch(170, result.pitch), 180);
 assert.equal(truePitch(77, null), 77);
});

test('with fingers-down and flat-hand readings only, the lean is stretched between them and held at level', () => {
 assert.deepEqual(PITCH_CALIBRATION_STEPS.map(step => step.key).slice(-2), ['poseDown', 'poseFlat']);
 const pitch = {down: 40, flat: 100, up: null};
 assert.equal(truePitch(40, pitch), 0);
 assert.equal(truePitch(20, pitch), 0);     // below the fingers-down reading: straight down
 assert.equal(truePitch(70, pitch), 45);
 assert.equal(truePitch(100, pitch), 90);
 assert.equal(truePitch(150, pitch), 90);   // past the flat-hand reading: held at level
 assert.equal(truePitch(130, {down: 40, flat: 100, up: 160}), 135);  // with an up reading it goes on
 assert.equal(truePitch(77, null), 77);     // no calibration: as read
});
