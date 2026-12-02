import assert from 'node:assert/strict';
import test from 'node:test';
import {add, angleBetween, apply, matrixFromQuaternion, multiply, quaternionFromMatrix, sub, transpose} from '../web/geometry.js';
import {Teleop, capLean, turnBetween} from '../web/mapping.js';
import {handFromAngles} from '../web/pose.js';

const column = (matrix, i) => matrix.map(row => row[i]);
const near = (a, b, tolerance = 1e-9) => a.every((v, i) => Math.abs(v - b[i]) < tolerance);
const hand = (angles, position = [0, 0, 0], extra = {}) => ({position, rotation: handFromAngles(angles), closed: false, gap: .1, ...extra});
// The gripper as the arm starts with it: fingers straight down, jaws opening left and right.
const DOWN = [[0, 1, 0], [1, 0, 0], [0, 0, -1]];
const gripperAt = (rotation, p = [.1, 0, 1]) => ({p, q: quaternionFromMatrix(rotation)});
const FLAT = {roll: 0, pitch: 0, yaw: 0}, FINGERS_DOWN = {roll: 0, pitch: 90, yaw: 0};
// A teleop that has just started with `angles` for the hand and `rotation` for the gripper.
function started(angles = FLAT, rotation = DOWN, options = {}) {
 // No slack on the hand's orientation unless a test asks for it, so that turns can be checked exactly.
 const teleop = new Teleop({slack: 0, ...options}), gripper = gripperAt(rotation), pose = hand(angles);
 teleop.engage(pose, gripper);
 return {teleop, gripper, pose};
}
const asked = (teleop, angles, gripper, time = 10) => matrixFromQuaternion(teleop.update(hand(angles), gripper, time).q);
// The rotation that takes orientation `from` to orientation `to`, as an axis times an angle in degrees.
function turn(from, to) {
 const [x, y, z, w] = quaternionFromMatrix(multiply(to, transpose(from)));
 const size = Math.hypot(x, y, z), angle = 2 * Math.atan2(size, w) * 180 / Math.PI;
 return size < 1e-9 ? [0, 0, 0] : [x, y, z].map(v => v / size * angle);
}

test('the shortest turn between two directions takes one onto the other', () => {
 for (const [from, to] of [[[1, 0, 0], [0, 0, -1]], [[0, 0, -1], [0, 0, -1]], [[0, 0, 1], [0, 0, -1]], [[.6, .8, 0], [0, -.6, .8]]]) {
  const rotation = turnBetween(from, to, [0, 1, 0]);
  assert.ok(near(apply(rotation, from), to, 1e-9));
  assert.ok(near(multiply(rotation, transpose(rotation)).flat(), [1, 0, 0, 0, 1, 0, 0, 0, 1], 1e-9));
 }
});

test('a gripper leaning too far is brought back to the limit, leaning the same way with the same spin', () => {
 const most = 55 * Math.PI / 180;
 const lean = (angle, heading) => multiply(handFromAngles({roll: 0, pitch: 0, yaw: heading}), multiply(handFromAngles({roll: 0, pitch: -angle, yaw: 0}), DOWN));
 assert.deepEqual(capLean(lean(40, 30), most), lean(40, 30));
 for (const [angle, heading] of [[80, 0], [100, 140], [170, -60]]) {
  const capped = capLean(lean(angle, heading), most);
  assert.ok(near(capped.flat(), lean(55, heading).flat(), 1e-9));
 }
 // Straight up has no side to come down on; it still comes down to the limit.
 const up = capLean([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], most);
 assert.ok(Math.abs(Math.acos(-column(up, 2)[2]) - most) < 1e-9);
});

test('starting never moves the gripper, whatever pose the hand and the gripper are in', () => {
 // A gripper leaning 35 degrees and spun, as the arm might be left after a pause.
 const tilted = multiply(multiply(handFromAngles({roll: 20, pitch: 30, yaw: -50}), handFromAngles(FLAT)), DOWN);
 for (const angles of [FLAT, FINGERS_DOWN, {roll: 80, pitch: -30, yaw: 40}, {roll: 180, pitch: 10, yaw: 0}, {roll: 0, pitch: -90, yaw: 0}]) {
  for (const rotation of [DOWN, tilted]) {
   const {teleop, gripper, pose} = started(angles, rotation);
   const first = teleop.update(pose, gripper, 10);
   assert.ok(near(first.p, gripper.p, 1e-9));
   assert.ok(angleBetween(first.q, gripper.q) < 1e-6);
  }
 }
});

test('from a flat hand: a roll spins the gripper about its own axis, a pitch pitches it, a swing swings its tip', () => {
 const {teleop, gripper} = started(FLAT, DOWN);
 // Roll 70 degrees about the fingers: the gripper still points straight down and has spun 70 degrees, the same
 // way round as the hand when each is looked at along its fingers.
 const rolled = asked(teleop, {roll: 70, pitch: 0, yaw: 0}, gripper);
 assert.ok(near(turn(DOWN, rolled), [0, 0, -70], 1e-6));
 // Fingertips dip 30 degrees: the same turn about the same sideways axis.
 assert.ok(near(turn(DOWN, asked(teleop, {roll: 0, pitch: 30, yaw: 0}, gripper)), [0, 30, 0], 1e-6));
 // Fingers swing 25 degrees to the left: the gripper's tip swings to the left.
 const swung = asked(teleop, {roll: 0, pitch: 0, yaw: 25}, gripper);
 assert.ok(Math.abs(column(swung, 2)[1] - Math.sin(25 * Math.PI / 180)) < 1e-9);
 assert.ok(Math.abs(column(swung, 2)[0]) < 1e-9);
});

test('with the fingers along the gripper at the start, the gripper turns exactly as the hand does', () => {
 const {teleop, gripper, pose} = started(FINGERS_DOWN, DOWN);
 for (const angles of [{roll: 0, pitch: 60, yaw: 30}, {roll: 40, pitch: 45, yaw: -20}, {roll: 0, pitch: 90, yaw: 80}]) {
  const handTurn = turn(pose.rotation, handFromAngles(angles));
  assert.ok(near(turn(DOWN, asked(teleop, angles, gripper)), handTurn, 1e-6));
 }
});

test('the hand pose that stands for a gripper pose is the reverse of the mapping', () => {
 const {teleop} = started({roll: 30, pitch: -20, yaw: 10}, DOWN);
 const pose = handFromAngles({roll: 100, pitch: 10, yaw: -15});
 assert.ok(near(teleop.handFor(teleop.gripperFor(pose)).flat(), pose.flat(), 1e-9));
});

test('the lean setting scales how far the gripper tilts and leaves its spin alone', () => {
 const leanOf = rotation => Math.acos(Math.min(1, -column(rotation, 2)[2])) * 180 / Math.PI;
 const half = started(FLAT, DOWN, {lean: .5});
 const tilted = asked(half.teleop, {roll: 0, pitch: -40, yaw: 0}, half.gripper);
 assert.ok(Math.abs(leanOf(tilted) - 20) < 1e-6);
 assert.ok(column(tilted, 2)[0] > 0 && Math.abs(column(tilted, 2)[1]) < 1e-9, 'still leaning the way the hand asks');
 const none = started(FLAT, DOWN, {lean: 0});
 const spun = asked(none.teleop, {roll: 50, pitch: -40, yaw: 20}, none.gripper);
 assert.ok(leanOf(spun) < 1e-4, 'straight down whatever the hand\'s tilt');
 assert.ok(Math.abs(turn(DOWN, asked(none.teleop, {roll: 50, pitch: 0, yaw: 0}, none.gripper, 40))[2] + 50) < 1e-4, 'a roll still spins it');
});

test('a hand that wobbles within the slack leaves the gripper still; past it the gripper follows that far behind', () => {
 const {teleop, gripper} = started(FLAT, DOWN, {slack: 3 * Math.PI / 180});
 let time = 0;
 const ask = roll => matrixFromQuaternion(teleop.update(hand({roll, pitch: 0, yaw: 0}), gripper, time += 33).q);
 for (const roll of [1, -2, 2.5, -1, 0]) assert.ok(near(turn(DOWN, ask(roll)), [0, 0, 0], 1e-6));
 assert.ok(near(turn(DOWN, ask(10)), [0, 0, -7], 1e-6));
 assert.ok(near(turn(DOWN, ask(30)), [0, 0, -27], 1e-6));
 // Turning back, nothing moves until the hand has come back through the slack.
 assert.ok(near(turn(DOWN, ask(25)), [0, 0, -27], 1e-6));
 assert.ok(near(turn(DOWN, ask(20)), [0, 0, -23], 1e-6));
});

test('the palm moves the grip point by the gain, and turning the hand in place does not move it', () => {
 const {teleop, gripper, pose} = started(FLAT, DOWN, {gain: 2});
 const moved = teleop.update({...pose, position: [.05, -.02, .01]}, gripper, 10);
 assert.ok(near(sub(moved.p, gripper.p), [.1, -.04, .02], 1e-9));
 const turned = teleop.update(hand({roll: 60, pitch: -40, yaw: 30}), gripper, 40);
 assert.ok(near(turned.p, gripper.p, 1e-9));
 assert.ok(angleBetween(turned.q, gripper.q) > .5);
});

test('past the limit the gripper leans as far as it may, the way the hand asks, and comes back with the hand', () => {
 const {teleop, gripper} = started(FLAT, DOWN);
 const leanOf = rotation => Math.acos(-column(rotation, 2)[2]) * 180 / Math.PI;
 // Fingertips up 90 degrees pitches the gripper forward; it stops at the limit, still pointing forward.
 const far = asked(teleop, {roll: 0, pitch: -90, yaw: 0}, gripper);
 assert.ok(Math.abs(leanOf(far) - 55) < 1e-6);
 assert.ok(column(far, 2)[0] > .8 && Math.abs(column(far, 2)[1]) < 1e-9);
 assert.ok(Math.abs(leanOf(asked(teleop, {roll: 0, pitch: -30, yaw: 0}, gripper, 40)) - 30) < 1e-6);
});

test('the pose stands still while the gripper closes, and control carries on from there', () => {
 const {teleop, gripper, pose} = started(FLAT, DOWN, {gain: 1, holdMs: 330});
 let time = 0;
 const step = (dx, closed, angles = FLAT) => teleop.update({...hand(angles, [dx, 0, 0]), closed}, gripper, time += 33);
 for (let i = 0; i < 6; i++) step(0, false);
 // The fingers start to close: before the pinch is seen the hand has been nudged 8 mm and tipped 6 degrees.
 step(.004, false, {roll: 0, pitch: 3, yaw: 0}); step(.008, false, {roll: 0, pitch: 6, yaw: 0});
 const tipped = {roll: 0, pitch: 6, yaw: 0};
 const closing = step(.008, true, tipped);
 assert.deepEqual([closing.closed, closing.opening], [true, 0]);
 assert.ok(near(closing.p, gripper.p, 1e-9), 'held at the pose from before the nudge');
 assert.ok(angleBetween(closing.q, gripper.q) < 1e-6);
 for (let i = 0; i < 9; i++) assert.ok(near(step(.012, true, tipped).p, gripper.p, 1e-9), 'still held');
 // The hold is over: nothing moves, and the hand's later movement counts from here.
 const after = step(.012, true, tipped);
 assert.ok(near(after.p, gripper.p, 1e-9));
 assert.ok(angleBetween(after.q, gripper.q) < 1e-6);
 const moved = step(.042, true, tipped);
 assert.ok(near(sub(moved.p, gripper.p), [.03, 0, 0], 1e-9));
 assert.ok(angleBetween(moved.q, gripper.q) < 1e-6);
 // Opening again holds again; a second change during a hold only makes it last longer.
 const opening = step(.042, false, tipped);
 assert.equal(opening.closed, false);
 assert.ok(near(sub(opening.p, gripper.p), [.03, 0, 0], 1e-9));
});

test('the jaws are wide open unless the hand pinches or the space bar holds them shut', () => {
 const {teleop, gripper, pose} = started();
 // A relaxed hand, thumb resting by the index finger, is still an open gripper.
 let out = teleop.update({...pose, gap: .035}, gripper, 33);
 assert.deepEqual([out.closed, out.opening], [false, 1]);
 out = teleop.update({...pose, closed: true}, gripper, 66);
 assert.deepEqual([out.closed, out.opening], [true, 0]);
 out = teleop.update(pose, gripper, 600);
 assert.deepEqual([out.closed, out.opening], [false, 1]);
 teleop.latch = true;
 out = teleop.update(pose, gripper, 1200);
 assert.deepEqual([out.closed, out.opening], [true, 0]);
 teleop.latch = false;
 assert.equal(teleop.update(pose, gripper, 1800).closed, false);
});

test('a lost hand stops the arm; back late it carries on from where the gripper is, back after a blink from where it was', () => {
 const {teleop, gripper, pose} = started(FLAT, DOWN, {gain: 2, easeMs: 0});
 teleop.update(pose, gripper, 10);
 assert.equal(teleop.update(null, gripper, 40), null);
 // Back two seconds later and 30 cm away: no lurch.
 const back = teleop.update({...pose, position: [.3, 0, 0]}, gripper, 2040);
 assert.ok(near(back.p, gripper.p, 1e-9));
 const on = teleop.update({...pose, position: [.31, 0, 0]}, gripper, 2075);
 assert.ok(near(sub(on.p, gripper.p), [.02, 0, 0], 1e-9));
 // Back after a blink, the mapping is the one it was.
 teleop.update(null, gripper, 2100);
 const blink = teleop.update({...pose, position: [.33, 0, 0]}, gripper, 2200);
 assert.ok(near(sub(blink.p, gripper.p), [.06, 0, 0], 1e-9));
 // However long the hand was gone, its starting pose still means the gripper's starting pose.
 teleop.update(null, gripper, 2300);
 const turned = teleop.update(hand({roll: 40, pitch: 0, yaw: 0}, [.5, 0, 0]), gripper, 9000);
 assert.ok(near(turn(DOWN, matrixFromQuaternion(turned.q)), [0, 0, -40], 1e-6));
});

test('after a blink the gripper eases to the hand instead of jumping', () => {
 const {teleop, gripper, pose} = started(FLAT, DOWN, {gain: 1, easeMs: 400, easeSpeed: 10});
 teleop.update(pose, gripper, 10);
 teleop.update(null, gripper, 40);
 const moved = {...pose, position: [.04, 0, 0]};
 const first = teleop.update(moved, gripper, 240), middle = teleop.update(moved, gripper, 440), last = teleop.update(moved, gripper, 700);
 assert.ok(near(first.p, gripper.p, 1e-9));
 assert.ok(Math.abs(middle.p[0] - gripper.p[0] - .02) < 1e-9);
 assert.ok(near(sub(last.p, gripper.p), [.04, 0, 0], 1e-9));
});

test('a calibrated range sets the gains: that much hand travel covers the arm\'s range', () => {
 const {teleop, gripper, pose} = started(FLAT, DOWN);
 teleop.setRange({low: [-.1, -.2, 0], high: [.2, .2, .3]}, {low: [-.3, -.4, 1], high: [.3, .4, 1.45]});
 assert.ok(near(teleop.gains, [2, 2, 1.5], 1e-9));
 const moved = teleop.update({...pose, position: [.1, .1, .1]}, gripper, 10);
 assert.ok(near(sub(moved.p, gripper.p), [.2, .2, .15], 1e-9));
 teleop.setRange(null);
 assert.ok(near(teleop.gains, [2, 2, 2], 1e-9));
});
