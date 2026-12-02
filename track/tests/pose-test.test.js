import test from 'node:test';
import assert from 'node:assert/strict';
import {POSES, scorePose, summarize} from '../web/pose-test.js';
import {handAngles, handFromAngles} from '../web/pose.js';

const frames = (step, count, raw, extra = {}) => Array.from({length: count}, () => ({step, phase: 'hold', tracked: true, raw, closed: false, delay: 80, ...extra}));

test('each pose shown as a guide would itself pass', () => {
 for (const side of ['Right', 'Left']) {
  for (const pose of POSES(side)) {
   const raw = handAngles(handFromAngles(pose.show));
   const result = scorePose(pose, frames(0, 10, raw, {closed: pose.want.closed ?? false}));
   assert.ok(result.pass, `${side}: ${pose.say} -> ${JSON.stringify(raw)}`);
  }
 }
});

test('a run is scored pose by pose against what was asked', () => {
 const poses = POSES('Right');
 const log = [
  ...frames(0, 30, {roll: 3, pitch: -4, yaw: 6}),
  ...frames(1, 30, {roll: 5, pitch: 2, yaw: 47}),
  ...frames(2, 30, {roll: 5, pitch: 2, yaw: 40}),                     // asked for right, read left
  ...frames(7, 30, {roll: 84, pitch: 5, yaw: 0}),
  ...frames(8, 15, {roll: 176, pitch: 0, yaw: 0}), ...frames(8, 15, {roll: -177, pitch: 0, yaw: 0}),
  ...frames(10, 30, {roll: 0, pitch: 0, yaw: 0}, {closed: true}),
  ...frames(11, 10, {roll: 0, pitch: 0, yaw: 0}), ...frames(11, 20, {roll: 0, pitch: 0, yaw: 0}, {tracked: false}),
 ];
 const summary = summarize(poses, log);
 assert.deepEqual(summary.poses.map(pose => pose.pass), [true, true, false, false, false, false, false, true, true, false, true, false]);
 assert.equal(summary.poses[2].ok.yaw, false);
 assert.ok(Math.abs(Math.abs(summary.poses[8].roll) - 180) < 5, 'readings either side of 180 are not averaged to 0');
 assert.equal(summary.poses[11].tracked, 33);
 assert.equal(summary.delayMs, 80);
});

test('a left hand rolls its thumb up the other way', () => {
 const want = POSES('Left')[7].want.roll;
 assert.ok(want.min < -90 && want.max > -90);
});
