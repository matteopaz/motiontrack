import test from 'node:test';
import assert from 'node:assert/strict';
import {Vector3, Quaternion} from 'three';
import {HandPoseTracker} from '../web/hand-pose.js';

function sample(sent, angle = 0, side = 'Right', scale = 1) {
 const turn = new Quaternion().setFromAxisAngle(new Vector3(0, 0, 1), angle);
 const wrist = [0, -.05, 0];
 const points = [wrist, wrist, wrist, wrist, wrist];
 for (const x of [.04, .015, -.015, -.04]) {
  for (let i = 0; i < 4; i++) points.push([x, .018 + i * .02, 0]);
 }
 const rotated = points.map(p => new Vector3(...p).applyQuaternion(turn));
 return {
  sent,
  landmarks:[rotated.map(({x, y}) => ({x:.5 + .9*x/.6, y:.5 + 1.2*y/.6}))],
  world:[rotated.map(p => p.clone().multiplyScalar(scale))],
  handedness:[[{categoryName:side, score:.99}]],
 };
}

test('normalized pose depth is invariant to model scale drift', () => {
 const tracker = new HandPoseTracker();
 const a = tracker.update(sample(0), 4/3).pose;
 const b = tracker.update(sample(33, 0, 'Right', .8), 4/3).pose;
 assert.ok(a && b);
 assert.ok(Math.hypot(...a.p.map((v, i) => v - b.p[i])) < 1e-8);
});

test('calibration locks the hand and one bad orientation cannot flip the tool', () => {
 const tracker = new HandPoseTracker();
 assert.ok(tracker.update(sample(10), 4/3).pose);
 assert.equal(tracker.beginCalibration(15).side, 'Right');
 tracker.finishCalibration();
 assert.equal(tracker.update(sample(43, 0, 'Left'), 4/3).pose, null);
 assert.equal(tracker.update(sample(76, 1.8), 4/3).status, 'VERIFYING POSE');
 assert.ok(tracker.update(sample(109, .03), 4/3).pose);
 assert.equal(tracker.update(sample(142, 1.8), 4/3).pose, null);
 assert.ok(tracker.update(sample(175, 1.81), 4/3).pose);
});
