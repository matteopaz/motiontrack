import test from 'node:test';
import assert from 'node:assert/strict';
import {Matrix4, Vector3} from 'three';
import {palmDownRotation, palmToCameraRotation, StereoHandControl} from '../web/stereo-hand-control.js';
import {ingestPose, poseFromPacket} from '../web/camteleop-pose.js';
import {HAND_UP_CALIBRATION_STEPS, MotionCalibration} from '../web/motion-calibration.js';

const close = (a, b, eps = 1e-6) => assert.ok(a.distanceTo(b) < eps, `${a.toArray()} vs ${b.toArray()}`);
// A right hand in its own axes, metres: x from the little finger's knuckle to the index finger's, y along the
// fingers, z out of the palm. Joints numbered as MediaPipe and the tracker number them.
const HAND = Array.from({length: 21}, (_, i) => new Vector3(.01 * (i % 4), .1 + .01 * i, -.01));
HAND[0] = new Vector3(0, 0, 0);
[[5, .03, .09], [9, .01, .095], [13, -.01, .09], [17, -.03, .08]].forEach(([i, x, y]) => { HAND[i] = new Vector3(x, y, 0); });
// The tracker's packet for that hand with its fingers along `fingers` and its palm facing `palm` (both in the
// tracker's camera frame: x right, y down, z forward), the palm centre at `at` (millimetres).
function packet(fingers, palm, at = [100, 50, 600], extra = {}) {
 const turn = new Matrix4().makeBasis(new Vector3().crossVectors(fingers, palm), fingers, palm);
 const centre = [0, 5, 9, 13, 17].reduce((sum, i) => sum.add(HAND[i]), new Vector3()).divideScalar(5);
 const joints = HAND.map(point => point.clone().sub(centre).applyMatrix4(turn).multiplyScalar(1000).add(new Vector3(...at)).toArray());
 return {status: 'tracking', sequence: 1, joints_mm: joints, palm_mm: at, confidence: 'supported', age_ms: 80, received_age_ms: 55, ...extra};
}
const TOWARD_CAMERA = new Vector3(0, 0, -1), DOWN = new Vector3(0, 1, 0), UP = new Vector3(0, -1, 0);
const fingersOf = pose => new Vector3(0, 1, 0).applyQuaternion(pose.rotation);
// Degrees from straight down, as the calibration reads a pose (camera level and facing the operator).
const lean = pose => Math.acos(-fingersOf(pose).z) * 180 / Math.PI;

test('position comes through in metres in the page camera frame: x toward the camera, y right, z up', () => {
 const pose = poseFromPacket(packet(TOWARD_CAMERA, DOWN, [100, 50, 600]));
 close(pose.position, new Vector3(-.6, .1, -.05));
 assert.equal(pose.receivedAge, 55);
 assert.equal(pose.captureAge, 80);
});

test('a flat hand and a palm shown to the camera are the hand poses our own tracker reports for them', () => {
 // Flat, palm down, fingers toward the phone: the page's palm-down hand.
 const flat = poseFromPacket(packet(TOWARD_CAMERA, DOWN));
 assert.ok(flat.rotation.angleTo(palmDownRotation) < 1e-6);
 close(fingersOf(flat), new Vector3(1, 0, 0));
 // Fingers up, palm toward the phone: the page's palm-to-camera hand.
 const shown = poseFromPacket(packet(UP, TOWARD_CAMERA));
 assert.ok(shown.rotation.angleTo(palmToCameraRotation) < 1e-6);
 close(fingersOf(shown), new Vector3(0, 0, 1));
 // The calibration's two pose prompts are these, in this order, and it needs the second to read at least 12
 // degrees further from straight down than the first: 90 and 180 here.
 assert.ok(Math.abs(lean(flat) - 90) < 1e-6 && Math.abs(lean(shown) - 180) < 1e-3);
 // Half way between, the reading is half way.
 const half = poseFromPacket(packet(new Vector3(0, -1, -1).normalize(), new Vector3(0, 1, -1).normalize()));
 assert.ok(Math.abs(lean(half) - 135) < 1e-6);
});

test('packets without a usable hand give nothing', () => {
 const good = packet(TOWARD_CAMERA, DOWN);
 for (const bad of [null, {status: 'waiting'}, {status: 'no_hand', age_ms: 50, received_age_ms: 30}, {...good, status: 'no_tracker'},
  {...good, joints_mm: good.joints_mm.slice(1)}, {...good, palm_mm: [1, 2, NaN]}, {...good, received_age_ms: undefined},
  {...good, joints_mm: good.joints_mm.map(() => [0, 0, 600])}]) assert.equal(poseFromPacket(bad), null);
});

test('our calibration and control run on the tracker poses', () => {
 const home = new Vector3(-.1, 0, 1);
 const control = new StereoHandControl(home, 1);
 let time = 0;
 // The phone faces the operator, level, 60 cm ahead of the rest point. Its axes in the arm's (x forward, y left,
 // z up): right = +y, down = -z, forward = -x.
 const show = (offset, fingers = TOWARD_CAMERA, palm = DOWN) => {
  const at = new Vector3(-.6, 0, 0).add(offset);
  ingestPose(control, poseFromPacket(packet(fingers, palm, [1000 * at.y, -1000 * at.z, -1000 * at.x])), time += 33);
 };
 const calibrating = new MotionCalibration(HAND_UP_CALIBRATION_STEPS);
 const steps = [[[0, 0, 0]], [[.2, 0, 0]], [[0, 0, .2]], [[0, 0, -.1]], [[0, .2, 0]], [[0, -.2, 0]],
  [[0, 0, 0], TOWARD_CAMERA, DOWN], [[0, 0, 0], UP, TOWARD_CAMERA]];
 for (const [offset, fingers, palm] of steps) {
  for (let i = 0; i < 120; i++) {
   const before = calibrating.index;
   show(new Vector3(...offset), fingers, palm);
   assert.ok(control.ready(time));
   const sample = control.position.latest;
   assert.equal(sample.source, 'stereo');
   calibrating.push(sample.value, sample.time, new Vector3(0, 1, 0).applyQuaternion(control.rotation.latest.value));
   if (calibrating.index > before) break;
  }
 }
 assert.ok(calibrating.done);
 const result = calibrating.result({forward: .3, up: .3, down: .1, left: .3, right: .3});
 assert.equal(result.error, undefined);
 assert.ok(Math.abs(result.hand.forward - .2) < 1e-6 && Math.abs(result.hand.down - .1) < 1e-6);
 // Flat hand read 90 degrees from straight down, palm to the camera 180: far enough apart to be used.
 assert.ok(Math.abs(result.pitch.down - 90) < .01 && Math.abs(result.pitch.flat - 180) < .01);
 control.calibrate(result.rotation, new Vector3(1, 1, 1), new Vector3(1, 1, 1), result.rest, null);
 show(new Vector3());
 assert.ok(control.enable(time));
 // 10 cm forward, 5 cm to the left and 4 cm up of rest is that far from the arm's start.
 for (let i = 0; i < 40; i++) { show(new Vector3(.1, .05, .04)); control.render(time, .033); }
 close(control.renderPosition, home.clone().add(new Vector3(.1, .05, .04)), 2e-3);
 assert.ok(control.renderRotation.angleTo(palmDownRotation) < .02);
 // No pose for longer than the control's limit: the hand is no longer taken as tracked.
 assert.equal(control.ready(time + 181), false);
});

test('the tracker\'s own orientation gives the same hand as its joints, up to the palm\'s skew', async () => {
 const {poseFromPacket, trackerRotation} = await import('../web/camteleop-pose.js');
 const {Vector3} = await import('three');
 // A flat right hand as the tracker's camera sees it (x right, y down, z forward, mm), knuckles not square to the wrist.
 const joints = Array.from({length: 21}, () => [0, 0, 500]);
 joints[0] = [0, 60, 500]; joints[5] = [-35, -20, 500]; joints[9] = [-12, -28, 500]; joints[13] = [10, -24, 500]; joints[17] = [30, -12, 500];
 joints[4] = [-60, 10, 500]; joints[8] = [-40, -90, 500];
 // Its orientation, built as its palm_axes does: x little-to-index, z = x cross forward, y = z cross x.
 const v = i => new Vector3(...joints[i]);
 const x = v(5).sub(v(17)).normalize();
 const forward = v(5).add(v(9)).add(v(13)).add(v(17)).multiplyScalar(.25).sub(v(0));
 const z = x.clone().cross(forward).normalize(), y = z.clone().cross(x);
 const orientation = [[x.x, y.x, z.x], [x.y, y.y, z.y], [x.z, y.z, z.z]];
 const packet = {status: 'tracking', joints_mm: joints, palm_mm: [0, 0, 500], received_age_ms: 50, orientation};
 const ours = poseFromPacket(packet).rotation, his = poseFromPacket(packet, {rotationFrom: 'tracker'}).rotation;
 const apart = 2 * Math.acos(Math.min(1, Math.abs(ours.dot(his)))) * 180 / Math.PI;
 assert.ok(apart > .1 && apart < 15, `the two differ by the skew only, ${apart.toFixed(1)} degrees`);
 // Both put the palm normal the same way.
 const normal = q => new Vector3(0, 0, 1).applyQuaternion(q);
 assert.ok(normal(ours).dot(normal(his)) > .999);
 assert.equal(trackerRotation([[1, 0, 0], [0, 1, 0]]), null);
 assert.ok(poseFromPacket(packet).pinch > .76, 'an open hand reads as open');
});
