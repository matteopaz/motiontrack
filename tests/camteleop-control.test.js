import test from 'node:test';
import assert from 'node:assert/strict';
import {Quaternion, Vector3} from 'three';
import {palmDownRotation} from '../web/stereo-hand-control.js';
import {CamTeleopControl, poseFromPacket} from '../web/camteleop-control.js';
import {MotionCalibration} from '../web/motion-calibration.js';

const close = (a, b, eps = 1e-6) => assert.ok(a.distanceTo(b) < eps, `${a.toArray()} vs ${b.toArray()}`);
// The tracker's orientation: columns are little-to-index, wrist-to-knuckles, and their cross product.
const rows = (x, y) => { const z = new Vector3().crossVectors(x, y); return [0, 1, 2].map(i => [x, y, z].map(v => v.getComponent(i))); };
const packet = (extra = {}) => ({status: 'tracking', frame: 'workspace', generation: 3, position: [100, 200, 50],
 orientation: rows(new Vector3(-1, 0, 0), new Vector3(0, 1, 0)), sample_ms: 0, capture_host_ms: 0, ...extra});

test('a calibrated-workspace pose lands in the arm axes: forward, left, up, in metres', () => {
 // Workspace: x right, y forward, z up, millimetres. Right hand flat, palm down, fingers forward.
 const pose = poseFromPacket(packet());
 close(pose.position, new Vector3(.2, -.1, .05));
 assert.equal(pose.frame, 'workspace/3');
 // Fingers (hand y) forward, palm (hand z) down: the page's palm-down pose.
 close(new Vector3(0, 1, 0).applyQuaternion(pose.rotation), new Vector3(1, 0, 0));
 close(new Vector3(0, 0, 1).applyQuaternion(pose.rotation), new Vector3(0, 0, -1));
 assert.ok(pose.rotation.angleTo(palmDownRotation) < 1e-6);
});

test('a camera-frame pose lands in the page camera frame: x toward the camera, y right, z up', () => {
 // Camera: x right, y down, z forward. A hand 600 mm ahead, 100 right, 50 below the axis, fingers up, palm to the lens.
 const pose = poseFromPacket(packet({frame: 'camera', generation: null, position: [100, 50, 600],
  orientation: rows(new Vector3(1, 0, 0), new Vector3(0, -1, 0))}));
 close(pose.position, new Vector3(-.6, .1, -.05));
 close(new Vector3(0, 1, 0).applyQuaternion(pose.rotation), new Vector3(0, 0, 1));   // fingers up
 close(new Vector3(0, 0, 1).applyQuaternion(pose.rotation), new Vector3(1, 0, 0));   // palm toward the camera
 assert.equal(pose.frame, 'camera/');
});

test('packets without a usable pose give nothing', () => {
 for (const bad of [null, {status: 'waiting'}, {status: 'weak'}, {status: 'no_pitch'}, packet({frame: 'other'}),
  packet({position: [1, 2, NaN]}), packet({orientation: [[1, 0, 0], [0, 1, 0]]})]) assert.equal(poseFromPacket(bad), null);
});

test('the page calibration and control run on cam-teleop poses', () => {
 const home = new Vector3(-.1, 0, 1);
 const control = new CamTeleopControl(home, 1);
 let time = 0;
 // The operator: rest point 600 mm in front of the camera, which looks along the arm's +x (forward).
 // Camera axes in the arm's frame: x right = -y, y down = -z, z forward = +x.
 const toCamera = v => [-1000 * v.y, -1000 * v.z, 1000 * v.x];
 const hand = new Vector3();
 const show = offset => {
  hand.copy(offset);
  const at = new Vector3(.6, 0, 0).add(offset);
  // Fingers forward (+x of the arm = camera z), index on the left (+y of the arm = camera -x).
  control.ingestPose(poseFromPacket(packet({frame: 'camera', generation: null, position: toCamera(at),
   orientation: rows(new Vector3(-1, 0, 0), new Vector3(0, 0, 1))})), time += 33);
 };
 const calibrating = new MotionCalibration();
 for (const offset of [[0, 0, 0], [.2, 0, 0], [0, 0, .2], [0, 0, -.1], [0, .2, 0], [0, -.2, 0]]) {
  for (let i = 0; i < 80 && calibrating.index < 6; i++) {
   const before = calibrating.index;
   show(new Vector3(...offset));
   assert.ok(control.ready(time));
   calibrating.push(control.position.latest.value, time);
   if (calibrating.index > before) break;
  }
 }
 assert.ok(calibrating.done);
 const result = calibrating.result({forward: .3, up: .3, down: .1, left: .3, right: .3});
 assert.equal(result.error, undefined);
 control.calibrate(result.rotation, new Vector3(1, 1, 1), new Vector3(1, 1, 1), result.rest, null);
 show(new Vector3());
 assert.ok(control.enable(time));
 // 10 cm forward, 5 cm to the left and 4 cm up of rest is that far from the arm's start.
 for (let i = 0; i < 40; i++) { show(new Vector3(.1, .05, .04)); control.render(time, .033); }
 close(control.renderPosition, home.clone().add(new Vector3(.1, .05, .04)), 2e-3);
 // The hand is flat, palm down, fingers forward.
 assert.ok(control.renderRotation.angleTo(palmDownRotation) < .02);
 control.clearCalibration();
 assert.equal(control.calibration, null);
 assert.equal(control.enabled, false);
});
