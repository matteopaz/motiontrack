import test from 'node:test';
import assert from 'node:assert/strict';
import {add, angleBetween, compose, matrixFromQuaternion, multiply, normalizeQuaternion, quaternionFromMatrix, rotate, slerp} from '../web/geometry.js';
import {ShapeLearner, jointsInPalm, openAngles, palmFrame} from '../web/hand-model.js';
import {HandFitter, fitHand, liftedCentres} from '../web/hand-fit.js';
import {HandTracker} from '../web/hand-tracker.js';
import {Pinch, defaultForward, gravityInCamera, handAngles, handFromAngles, handInWorld, observe, worldFromCamera} from '../web/pose.js';
import {PositionFilter, RotationFilter} from '../web/filter.js';
import {OPEN, SHAPE, fingers, random, see} from './synthetic-hand.js';

const degrees = Math.PI / 180;
const axisAngle = (axis, angle) => {
 const n = Math.hypot(...axis), s = Math.sin(angle / 2) / n;
 return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(angle / 2)];
};
const CAMERA = {fx: 431, fy: 431, cx: 319.5, cy: 239.5, width: 640, height: 480};
// Palm toward the camera, fingers to the picture's left: a hand held flat, palm down, above a phone lying face up.
const PALM_DOWN = quaternionFromMatrix([[0, -1, 0], [-1, 0, 0], [0, 0, -1]]);
const FLAT_PHONE = [0, 0, -1];  // gravity as the phone reports it lying on its back
const lerp = (a, b, f) => a.map((v, i) => v + f * (b[i] - v));
const percentile = (values, share) => [...values].sort((a, b) => a - b)[Math.floor(share * (values.length - 1))];

// What the detector and the depth camera would deliver for the hand at `state`: landmarks in picture fractions
// and a depth picture filled in around each landmark.
function picture(state, options) {
 const {observations} = see(state, options);
 const data = new Float32Array(CAMERA.width * CAMERA.height).fill(NaN);
 const landmarks = observations.map(({ray, range}) => {
  const u = CAMERA.fx * ray[0] / ray[2] + CAMERA.cx, v = CAMERA.fy * ray[1] / ray[2] + CAMERA.cy;
  if (range !== null) {
   for (let y = Math.round(v) - 5; y <= Math.round(v) + 5; y++) for (let x = Math.round(u) - 5; x <= Math.round(u) + 5; x++) {
    if (x >= 0 && y >= 0 && x < CAMERA.width && y < CAMERA.height) data[y * CAMERA.width + x] = range * ray[2];
   }
  }
  return {x: (u + .5) / CAMERA.width, y: (v + .5) / CAMERA.height};
 });
 return {landmarks, depth: {data, width: CAMERA.width, height: CAMERA.height}, camera: CAMERA};
}

test('quaternion and matrix forms agree, and slerp ends at its endpoints', () => {
 for (let trial = 0; trial < 20; trial++) {
  const q = normalizeQuaternion([random() - .5, random() - .5, random() - .5, random() - .5]);
  const p = normalizeQuaternion([random() - .5, random() - .5, random() - .5, random() - .5]);
  assert.ok(angleBetween(quaternionFromMatrix(matrixFromQuaternion(q)), q) < 1e-6);
  assert.ok(angleBetween(quaternionFromMatrix(multiply(matrixFromQuaternion(q), matrixFromQuaternion(p))), compose(q, p)) < 1e-6);
  assert.ok(angleBetween(slerp(q, p, 1), p) < 1e-6 && Math.abs(angleBetween(slerp(q, p, .5), q) - angleBetween(q, p) / 2) < 1e-6);
 }
});

test('the open-hand angles give back the hand the shape was measured from', () => {
 jointsInPalm(SHAPE, openAngles(SHAPE)).forEach((joint, i) => {
  // Finger bones are laid in the palm's plane; the made-up hand already is flat, so they match closely.
  assert.ok(Math.hypot(...joint.map((v, k) => v - OPEN[i][k])) < .004, `joint ${i}`);
 });
});

test('landmarks and depth become lines of sight and distances to the skin', () => {
 const state = {q: PALM_DOWN, t: [.02, -.01, .35], angles: fingers('open')};
 const {observations} = see(state);
 const got = observe(picture(state).landmarks, picture(state).depth, CAMERA);
 got.forEach((seen, i) => {
  assert.ok(angleBetween([...seen.ray, 0], [...observations[i].ray, 0]) < .01);
  assert.ok(Math.abs(seen.range - observations[i].range) < .003, `joint ${i}: ${seen.range} vs ${observations[i].range}`);
 });
});

test('the fit follows the hand through every view and finger pose, however much of it is hidden', () => {
 const errors = [];
 let mostHidden = 0;
 for (const axis of [[1, 0, 0], [0, 1, 0], [1, 1, 1]]) {
  for (const kind of ['open', 'fist', 'pinch']) {
   const fitter = new HandFitter(SHAPE);
   for (let step = 0; step <= 144; step++) {
    const state = {q: compose(axisAngle(axis, step * 2.5 * degrees), [0, 1, 0, 0]), t: [.03, -.02, .4],
     angles: lerp(fingers('open'), fingers(kind), Math.min(1, step / 30))};
    const {observations, hidden} = see(state, {noise: .003, depthNoise: .002});
    mostHidden = Math.max(mostHidden, hidden.filter(Boolean).length);
    const fit = fitter.update(observations, liftedCentres(observations), 'Right', step * 33);
    errors.push(fit ? angleBetween(fit.q, state.q) / degrees : 180);
   }
  }
 }
 assert.ok(mostHidden >= 15, 'the sweep includes views with most of the hand hidden');
 assert.ok(percentile(errors, .5) < 5, `median error ${percentile(errors, .5)}`);
 assert.ok(percentile(errors, .95) < 13, `95th percentile ${percentile(errors, .95)}`);
 assert.ok(errors.filter(error => error > 25).length < errors.length / 100, 'almost never far off');
});

test('poses with the palm hidden are found from a standing start', () => {
 const cases = {
  'flat hand pointing at the camera': {q: quaternionFromMatrix([[1, 0, 0], [0, 0, 1], [0, -1, 0]]), kind: 'open'},
  'fist pointing at the camera, thumb side up': {q: quaternionFromMatrix([[0, 0, 1], [-1, 0, 0], [0, -1, 0]]), kind: 'fist'},
  'back of the hand, fingers down': {q: quaternionFromMatrix([[-1, 0, 0], [0, 1, 0], [0, 0, -1]]), kind: 'open'},
 };
 for (const [name, {q, kind}] of Object.entries(cases)) {
  const state = {q: compose(axisAngle([1, .3, 0], 12 * degrees), q), t: [0, 0, .4], angles: fingers(kind)};
  const {observations, hidden} = see(state, {noise: .002, depthNoise: .001});
  const fit = new HandFitter(SHAPE).update(observations, liftedCentres(observations), 'Right', 0);
  assert.ok(fit && angleBetween(fit.q, state.q) < 15 * degrees, `${name}: ${fit && angleBetween(fit.q, state.q) / degrees} degrees off with ${hidden.filter(Boolean).length} joints hidden`);
 }
});

test('the hand cannot hide behind what the camera sees', () => {
 // Started 4 cm too far away, every line of sight would end on skin the camera did not see there.
 const state = {q: PALM_DOWN, t: [0, 0, .35], angles: fingers('open')};
 const {observations} = see(state);
 const fit = fitHand(SHAPE, observations, {...state, t: [0, 0, .39]});
 assert.ok(Math.abs(fit.t[2] - .35) < .003, `ended at ${fit.t[2]}`);
 assert.equal(fit.seen, 21);
});

test('a hand shape is learned from open-hand frames', () => {
 const learner = new ShapeLearner();
 let shape = null;
 for (let i = 0; i < 40 && !shape; i++) {
  const {observations} = see({q: compose(PALM_DOWN, axisAngle([0, 0, 1], .02 * i)), t: [.01, 0, .33], angles: fingers('open')}, {noise: .001, depthNoise: .001});
  shape = learner.add(liftedCentres(observations), 'Right');
 }
 assert.ok(shape, 'learned');
 shape.fingers.forEach((finger, f) => finger.lengths.forEach((size, k) =>
  assert.ok(Math.abs(size - SHAPE.fingers[f].lengths[k]) < .004, `finger ${f} bone ${k}: ${size} vs ${SHAPE.fingers[f].lengths[k]}`)));
});

test('tracker: a flat hand, palm down, over a flat phone reads zero; turning it reads the turn', () => {
 const tracker = new HandTracker({side: 'Right', shape: SHAPE});
 const world = worldFromCamera(gravityInCamera(FLAT_PHONE), defaultForward(gravityInCamera(FLAT_PHONE)));
 const toCamera = quaternionFromMatrix([0, 1, 2].map(i => world.map(axis => axis[i])));
 const back = [-toCamera[0], -toCamera[1], -toCamera[2], toCamera[3]];
 let time = 0, result;
 const hold = (roll, pitch, yaw, frames = 12) => {
  const turn = compose(axisAngle([0, 0, 1], yaw * degrees), compose(axisAngle([0, 1, 0], pitch * degrees), axisAngle([1, 0, 0], roll * degrees)));
  const q = compose(compose(toCamera, compose(turn, back)), PALM_DOWN);
  for (let i = 0; i < frames; i++) result = tracker.update({...picture({q, t: [.02, .01, .34], angles: fingers('open')}), label: 'Right', gravity: FLAT_PHONE, time: time += 33});
  return result;
 };
 const wrap = value => ((value + 540) % 360) - 180;
 // Each pose is reached through steps a hand could make, as the tracker will not accept a leap.
 for (const [roll, pitch, yaw] of [[0, 0, 0], [0, 0, 30], [0, 0, 60], [0, 30, 30], [0, 30, 0], [30, 0, 0], [60, 0, 0], [90, 0, 0], [130, 0, 0], [180, 0, 0]]) {
  const out = hold(roll, pitch, yaw);
  assert.equal(out.status, 'tracked', `${[roll, pitch, yaw]}`);
  for (const [got, want] of [[out.raw.roll, roll], [out.raw.pitch, pitch], [out.raw.yaw, yaw]]) {
   assert.ok(Math.abs(wrap(got - want)) < 4, `${[roll, pitch, yaw]} read as ${JSON.stringify(out.raw)}`);
  }
 }
});

test('tracker: one frame with the fingers mixed up does not flip the hand', () => {
 const tracker = new HandTracker({side: 'Right', shape: SHAPE});
 const state = {q: PALM_DOWN, t: [0, 0, .34], angles: fingers('open')};
 let time = 0, out;
 for (let i = 0; i < 10; i++) out = tracker.update({...picture(state), label: 'Right', gravity: FLAT_PHONE, time: time += 33});
 const before = out.pose.angles.roll;
 const mixed = picture({...state, q: compose(state.q, [0, 1, 0, 0])});  // the same hand seen as if turned palm up
 out = tracker.update({...mixed, label: 'Left', gravity: FLAT_PHONE, time: time += 33});
 assert.equal(out.status, 'held');
 assert.ok(Math.abs(out.pose.angles.roll - before) < 1);
 out = tracker.update({...picture(state), label: 'Right', gravity: FLAT_PHONE, time: time += 33});
 assert.equal(out.status, 'tracked');
});

test('roll, pitch and yaw survive a round trip, also for a left hand frame', () => {
 for (const angles of [{roll: 0, pitch: 0, yaw: 0}, {roll: 30, pitch: -20, yaw: 45}, {roll: -170, pitch: 60, yaw: -120}, {roll: 90, pitch: 0, yaw: 0}]) {
  const got = handAngles(handFromAngles(angles));
  for (const axis of ['roll', 'pitch', 'yaw']) assert.ok(Math.abs(got[axis] - angles[axis]) < 1e-6, `${JSON.stringify(got)} vs ${JSON.stringify(angles)}`);
 }
 const frame = palmFrame(OPEN.map(([x, y, z]) => rotate(PALM_DOWN, [-x, y, z]).map((v, i) => v + [0, 0, .35][i])), 'Left');
 const world = worldFromCamera(gravityInCamera(FLAT_PHONE), defaultForward(gravityInCamera(FLAT_PHONE)));
 for (const value of Object.values(handAngles(handInWorld(world, frame.rotation)))) assert.ok(Math.abs(value) < 1.5);
});

test('pinch closes under 3 cm and opens over 5 cm, on two frames, and holds when unseen', () => {
 const pinch = new Pinch();
 assert.deepEqual([.08, .025, .025, .04, null, .06, .06].map(gap => pinch.update(gap)), [false, false, true, true, true, true, false]);
});

test('the phone standing up maps gravity and forward as expected', () => {
 // Phone upright in portrait: gravity along the phone's -y. The camera looks along +z, so forward (toward the phone) is -z.
 const gravity = gravityInCamera([0, -1, 0]);
 const world = worldFromCamera(gravity, defaultForward(gravity));
 assert.deepEqual(world[2].map(v => Math.round(v) + 0), [-1, 0, 0]);
 assert.deepEqual(world[0].map(v => Math.round(v) + 0), [0, 0, -1]);
});

test('filters hold a still value, follow a moving one, and settle after a step', () => {
 const position = new PositionFilter(), rotation = new RotationFilter();
 let p, q;
 for (let i = 0; i < 60; i++) {
  p = position.update([i < 30 ? 0 : .1, 0, 0], i / 30);
  q = rotation.update(i < 30 ? [0, 0, 0, 1] : axisAngle([0, 0, 1], 1), i / 30);
 }
 assert.ok(Math.abs(p[0] - .1) < .002 && angleBetween(q, axisAngle([0, 0, 1], 1)) < .02);
 const noisy = new PositionFilter();
 let spread = 0;
 for (let i = 0; i < 90; i++) {
  const out = noisy.update([.002 * (random() - .5), 0, 0], i / 30);
  if (i > 30) spread = Math.max(spread, Math.abs(out[0]));
 }
 assert.ok(spread < .0007, `still-hand noise of 2 mm is cut to ${spread}`);
});
