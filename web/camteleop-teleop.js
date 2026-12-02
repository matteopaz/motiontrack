// cam-teleop's hand-to-gripper mapping, for the Panda page: a port of the mapping functions in its
// playground/diff-ik.js and of `observe` in playground/arm-view.js (github.com/matteopaz/cam-teleop, commit 60a90c4).
//
// Before the tracker's workspace is calibrated the gripper follows the hand's changes from wherever both are when
// a fresh pose first arrives. Once it is calibrated the mapping is absolute: the hand at the workspace origin is
// the gripper at `zero` (here: where the episode started), and a flat palm pointing forward is the gripper's
// start orientation. Hand travel is scaled by `workspaceGain`, hand turns by `wristGain`. The sim's controller
// (camteleop_control.py) follows the target; keeping the fingertips off the table is done there too.
import {Matrix4, Quaternion, Vector3} from 'three';

export const DEFAULTS = {workspaceGain: 1.8, wristGain: 1.5, timeout: 500};
export const FRAME_LABELS = {camera: 'camera frame', gravity_aligned: 'phone tilt', stroke_preview: 'measuring forward',
 workspace: 'calibrated frame'};

const rotationFromRows = rows => new Quaternion().setFromRotationMatrix(new Matrix4().set(
 rows[0][0], rows[0][1], rows[0][2], 0, rows[1][0], rows[1][1], rows[1][2], 0, rows[2][0], rows[2][1], rows[2][2], 0, 0, 0, 0, 1)).normalize();
// The native camera axes are right/down/forward; the tracker's other frames are right/forward/up.
const cameraToWorld = new Quaternion().setFromAxisAngle(new Vector3(1, 0, 0), -Math.PI / 2);
// The table is in front of the Panda along +X: workspace right is the arm's -Y, forward its +X, up +Z.
export const workspaceToPanda = new Quaternion().setFromAxisAngle(new Vector3(0, 0, 1), -Math.PI / 2);
// A flat right palm pointing forward has its normal down and its thumb toward workspace -X.
const neutralPalm = workspaceToPanda.clone().multiply(new Quaternion(0, 1, 0, 0));

/** The palm of a tracker packet in the arm's axes: {position (metres), orientation}. */
export function palmInWorld(packet) {
 const position = new Vector3().fromArray(packet.position).multiplyScalar(.001);
 const orientation = rotationFromRows(packet.orientation);
 if (packet.frame === 'camera') {
  position.applyQuaternion(cameraToWorld);
  orientation.premultiply(cameraToWorld);
 }
 position.applyQuaternion(workspaceToPanda);
 orientation.premultiply(workspaceToPanda);
 return {position, orientation};
}

/** The turn from `origin` to `target`, scaled by `gain`. */
function scaledRotation(target, origin, gain) {
 return new Quaternion().slerp(target.clone().multiply(origin.clone().invert()).normalize(), gain);
}

/** World-frame shortest rotation (as a rotation vector) taking `current` to `target`. */
export function rotationError(target, current) {
 const r = target.clone().multiply(current.clone().invert()).normalize();
 if (r.w < 0) r.set(-r.x, -r.y, -r.z, -r.w);
 const v = new Vector3(r.x, r.y, r.z);
 const sine = v.length();
 return v.multiplyScalar(sine ? 2 * Math.atan2(sine, r.w) / sine : 0);
}

/** Calibrated workspace: the gripper pose a hand pose stands for, absolutely. */
export function calibratedTarget(zero, hand, gain, wristGain = 1) {
 return {position: zero.position.clone().addScaledVector(hand.position, gain),
  orientation: scaledRotation(hand.orientation, neutralPalm, wristGain).multiply(zero.orientation)};
}

/** Move `goal` by the hand's scaled change since `previous`. Returns the target's velocity (m/s, rad/s), or null
 * unless both samples are well supported by stereo. */
export function advanceHandTarget(goal, hand, previous, gain, spanMs, wristGain = 1) {
 const translation = hand.position.clone().sub(previous.position).multiplyScalar(gain);
 goal.position.add(translation);
 goal.orientation.premultiply(scaledRotation(hand.orientation, previous.orientation, wristGain)).normalize();
 if (hand.confidence !== 'supported' || previous.confidence !== 'supported') return null;
 return {linear: translation.multiplyScalar(1000 / spanMs),
  angular: rotationError(hand.orientation, previous.orientation).multiplyScalar(wristGain * 1000 / spanMs)};
}

export class CamTeleopTeleop {
 constructor(settings = {}) {
  this.settings = {...DEFAULTS, ...settings};
  this.reset();
 }

 /** Stop following: the next fresh pose starts over from where the gripper then is. */
 hold() {
  this.goal = this.anchor = this.previous = this.velocity = null;
  this.lastReceived = this.velocityUntil = -Infinity;
 }

 /** As hold, and the hand is then taken up relative to the gripper even in a calibrated workspace (after the
  * arm has gone back to its start joints), until the tracker's frame changes. */
 recenter() {
  this.hold();
  this.recenterPending = true;
 }

 reset() {
  this.hold();
  this.recenterPending = false;
  this.centeredFrame = this.frame = null;
 }

 /**
  * Take one packet of the tracker's arm-target stream. `now`: ms on the page's clock. `age`: how long ago the
  * tracker published it, ms. `tool`: the gripper as it is now, `zero`: the gripper pose the calibrated workspace
  * origin stands for; both {position: Vector3, orientation: Quaternion} in the arm's world.
  */
 observe(packet, now, age, tool, zero) {
  const {workspaceGain, wristGain, timeout} = this.settings;
  if (packet.status !== 'tracking' || !Number.isFinite(age) || age > timeout) {
   this.velocity = null;
   if (this.previous) this.previous.confidence = null;
   if (now - this.lastReceived > timeout) this.hold();
   return;
  }
  const hand = palmInWorld(packet);
  hand.confidence = packet.confidence;
  const frame = packet.frame + '/' + packet.generation;
  if (frame !== this.centeredFrame) this.centeredFrame = null;
  if (this.recenterPending) {
   this.centeredFrame = frame;
   this.recenterPending = false;
  }
  const span = this.previous ? packet.sample_ms - this.previous.sample_ms : 0;
  if (this.anchor?.frame === frame && span === 0) return;
  if (!this.anchor || this.anchor.frame !== frame || now - this.lastReceived > timeout || span < 0 || span > timeout) {
   this.goal = {position: tool.position.clone(), orientation: tool.orientation.clone()};
   this.anchor = {frame};
   this.velocity = null;
  } else {
   this.velocity = advanceHandTarget(this.goal, hand, this.previous, workspaceGain, span, wristGain);
   this.velocityUntil = now + span;
  }
  if (packet.frame === 'workspace' && frame !== this.centeredFrame) {
   this.goal = calibratedTarget(zero, hand, workspaceGain, wristGain);
   if (this.velocity) {
    const prior = calibratedTarget(zero, this.previous, workspaceGain, wristGain);
    this.velocity.angular = rotationError(this.goal.orientation, prior.orientation).multiplyScalar(1000 / span);
   }
  }
  this.previous = {...hand, sample_ms: packet.sample_ms};
  this.lastReceived = now;
  this.frame = packet.frame;
 }

 /** The pose to ask of the gripper now: {position, orientation, velocity}, or null when the arm should hold
  * (no fresh pose for `timeout`). `velocity` is {linear, angular, ms} while the hand's last velocity still holds. */
 target(now) {
  if (this.goal && now - this.lastReceived > this.settings.timeout) this.hold();
  if (!this.goal) return null;
  const moving = this.velocity && now < this.velocityUntil;
  return {...this.goal, velocity: moving ? {linear: this.velocity.linear.toArray(), angular: this.velocity.angular.toArray(),
   ms: this.velocityUntil - now} : null};
 }
}
