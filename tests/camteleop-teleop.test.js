import test from 'node:test';
import assert from 'node:assert/strict';
import {Quaternion, Vector3} from 'three';
import {CamTeleopTeleop, advanceHandTarget, calibratedTarget, palmInWorld, rotationError} from '../web/camteleop-teleop.js';

const close = (a, b, eps = 1e-6) => assert.ok(a.distanceTo(b) < eps, `${a.toArray()} vs ${b.toArray()}`);
const sameTurn = (a, b, eps = 1e-6) => assert.ok(a.angleTo(b) < eps, `${a.toArray()} vs ${b.toArray()}`);
// The tracker's orientation: columns are little-to-index, wrist-to-knuckles and their cross product.
const rows = (x, y) => { const z = new Vector3().crossVectors(x, y); return [0, 1, 2].map(i => [x, y, z].map(v => v.getComponent(i))); };
// Workspace axes: x right, y forward, z up. A flat right palm pointing forward, turned by `turn` (a workspace-frame quaternion).
const flat = (turn = new Quaternion()) => rows(new Vector3(-1, 0, 0).applyQuaternion(turn), new Vector3(0, 1, 0).applyQuaternion(turn));
const packet = (extra = {}) => ({status: 'tracking', confidence: 'supported', frame: 'workspace', generation: 1,
 position: [0, 0, 0], orientation: flat(), sample_ms: 0, ...extra});
// The gripper at its start: straight down, as robosuite has it.
const zero = () => ({position: new Vector3(-.1, 0, 1), orientation: new Quaternion(Math.SQRT1_2, Math.SQRT1_2, 0, 0)});
const about = (x, y, z, degrees) => new Quaternion().setFromAxisAngle(new Vector3(x, y, z), degrees * Math.PI / 180);

test('the palm lands in the arm axes: workspace right is -y, forward is +x', () => {
 const hand = palmInWorld(packet({position: [100, 200, 50]}));
 close(hand.position, new Vector3(.2, -.1, .05));
 // From the camera frame (x right, y down, z forward) the same.
 close(palmInWorld(packet({frame: 'camera', position: [100, -50, 200]})).position, new Vector3(.2, -.1, .05));
});

test('calibrated: the workspace origin with a flat palm is the start pose, and gains scale travel and turns', () => {
 const start = calibratedTarget(zero(), palmInWorld(packet()), 1.8, 1.5);
 close(start.position, zero().position);
 sameTurn(start.orientation, zero().orientation);
 // 10 cm forward and 5 cm up, hand yawed 20 degrees to the left (about workspace up).
 const moved = calibratedTarget(zero(), palmInWorld(packet({position: [0, 100, 50], orientation: flat(about(0, 0, 1, 20))})), 1.8, 1.5);
 close(moved.position, zero().position.clone().add(new Vector3(.18, 0, .09)));
 sameTurn(moved.orientation, about(0, 0, 1, 30).multiply(zero().orientation));
});

test('relative: the gripper starts where it is and follows the hand\'s scaled changes', () => {
 const teleop = new CamTeleopTeleop();
 const tool = {position: new Vector3(.05, .1, 1.1), orientation: about(0, 0, 1, 40).multiply(zero().orientation)};
 const at = (position, turn, sample) => packet({frame: 'gravity_aligned', position, orientation: flat(turn), sample_ms: sample});
 teleop.observe(at([30, 40, 50], about(1, 0, 0, 10), 0), 1000, 20, tool, zero());
 let goal = teleop.target(1000);
 close(goal.position, tool.position);         // nothing moves on the first pose, whatever the hand's pose
 sameTurn(goal.orientation, tool.orientation);
 assert.equal(goal.velocity, null);
 // 33 ms later the hand is 10 mm further forward and rolled 4 degrees more about forward (workspace y = the arm's x).
 teleop.observe(at([30, 50, 50], about(0, 1, 0, 4).multiply(about(1, 0, 0, 10)), 33), 1033, 20, tool, zero());
 goal = teleop.target(1033);
 close(goal.position, tool.position.clone().add(new Vector3(.018, 0, 0)));
 sameTurn(goal.orientation, about(1, 0, 0, 6).multiply(tool.orientation));
 close(new Vector3(...goal.velocity.linear), new Vector3(.018 / .033, 0, 0), 1e-6);
 close(new Vector3(...goal.velocity.angular), new Vector3(6 * Math.PI / 180 / .033, 0, 0), 1e-6);
 // The velocity only holds until the next sample was due.
 assert.equal(teleop.target(1070).velocity, null);
 // No fresh pose for the timeout: hold, and the next pose starts over from the gripper.
 assert.equal(teleop.target(1600), null);
 teleop.observe(at([300, 50, 50], new Quaternion(), 700), 1700, 20, tool, zero());
 close(teleop.target(1700).position, tool.position);
});

test('weak fits move the target but give no velocity; stale or missing poses do not move it', () => {
 const teleop = new CamTeleopTeleop();
 const tool = zero();
 teleop.observe(packet({frame: 'camera', sample_ms: 0}), 0, 10, tool, zero());
 teleop.observe(packet({frame: 'camera', sample_ms: 33, position: [10, 0, 0], confidence: 'weak'}), 33, 10, tool, zero());
 assert.equal(teleop.target(33).velocity, null);
 close(teleop.target(33).position, tool.position.clone().add(new Vector3(0, -.018, 0)));
 const before = teleop.target(40).position.clone();
 teleop.observe({status: 'waiting'}, 60, undefined, tool, zero());
 teleop.observe(packet({frame: 'camera', sample_ms: 66, position: [500, 0, 0]}), 66, 900, tool, zero());  // published 900 ms ago
 close(teleop.target(70).position, before);
});

test('a calibrated workspace is absolute, and after Recenter relative until the frame changes', () => {
 const teleop = new CamTeleopTeleop();
 const tool = {position: new Vector3(.3, .2, 1.2), orientation: zero().orientation};
 teleop.observe(packet({position: [0, 100, 0], sample_ms: 0}), 0, 10, tool, zero());
 close(teleop.target(0).position, zero().position.clone().add(new Vector3(.18, 0, 0)));  // not where the tool is
 teleop.recenter();
 assert.equal(teleop.target(10), null);
 teleop.observe(packet({position: [0, 100, 0], sample_ms: 33}), 33, 10, tool, zero());
 close(teleop.target(33).position, tool.position);  // taken up from the gripper
 teleop.observe(packet({position: [0, 110, 0], sample_ms: 66}), 66, 10, tool, zero());
 close(teleop.target(66).position, tool.position.clone().add(new Vector3(.018, 0, 0)));
 // The tracker's workspace is calibrated again: absolute once more.
 teleop.observe(packet({generation: 2, position: [0, 0, 0], sample_ms: 99}), 99, 10, tool, zero());
 close(teleop.target(99).position, zero().position);
});

test('rotationError is the shortest world-frame turn', () => {
 close(rotationError(about(0, 0, 1, 350), new Quaternion()), new Vector3(0, 0, -10 * Math.PI / 180), 1e-9);
});
