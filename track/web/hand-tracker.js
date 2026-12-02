// One frame in, one hand pose out: the pipeline the page and the offline replay share.
//   landmarks + depth -> lines of sight and distances -> jointed-hand fit -> operator's world frame -> smoothing
import {angleBetween, apply, distance, matrixFromQuaternion, quaternionFromMatrix} from './geometry.js';
import {ShapeLearner} from './hand-model.js';
import {HandFitter, liftedCentres} from './hand-fit.js';
import {Pinch, defaultForward, gravityInCamera, handAngles, handInWorld, observe, worldFromCamera} from './pose.js';
import {PositionFilter, RotationFilter} from './filter.js';

// A fit is believed when its joints sit this close to where the picture puts them (m, root mean square) and
// at least this many joints have a measured distance that agrees with it.
const BELIEVED_OFF = .015, BELIEVED_SEEN = 8;
const HOLD_MS = 500;  // how long the last believed pose stands in when a frame's fit is not believed
// No hand turns this far between two frames. A fit that does is the detector mixing the fingers up (it does
// that in edge-on views, usually while also calling the hand the wrong side), so the last pose stands until the
// new one has stayed put this long: briefly if the detector names the right hand, longer if it does not.
const JUMP = .8, JUMP_MS = 170, MISNAMED_JUMP_MS = 4000;

export class HandTracker {
 /** `side`: 'Left' or 'Right'. `shape`: a hand shape learned earlier, or null to learn one. `forward`: the
  * operator's forward direction in the camera's frame, or null for the default. */
 constructor({side, shape = null, forward = null}) {
  Object.assign(this, {side, shape, forward, learner: new ShapeLearner(), fitter: shape && new HandFitter(shape),
   pinch: new Pinch(), position: new PositionFilter(), rotation: new RotationFilter(), gravity: null, world: null,
   pose: null, believedAt: -Infinity, believed: null, jump: null});
 }

 /** The phone lying on its back, camera looking up. */
 get flat() { return !this.gravity || Math.abs(this.gravity[2]) > .7 * Math.hypot(...this.gravity); }

 /** Make the direction the hand's fingers point now (level part of it) the operator's forward. */
 setForward() {
  if (!this.pose || !this.world) return false;
  const fingers = this.pose.rotation.map(row => row[1]);
  this.forward = [0, 1, 2].map(i => this.world[0][i] * fingers[0] + this.world[1][i] * fingers[1] + this.world[2][i] * fingers[2]);
  this.position.reset();
  this.rotation.reset();
  return true;
 }

 /**
  * `landmarks`: the detector's 21 points in picture fractions, or null when it found no hand. `label`: the side
  * the detector thinks the hand is. `gravity`: from the phone's motion sensor. `time` in ms. Returns {status, learning, pose, raw, fit, observations, closed, gap}:
  * `pose` is the smoothed hand in the world frame (x away from the operator, y to their left, z up) with
  * position, q, rotation and angles; `raw` the unsmoothed roll, pitch, yaw of this frame; `fit` the jointed hand.
  */
 update({landmarks, label = null, depth, camera, gravity, time}) {
  if (gravity) {
   const measured = gravityInCamera(gravity);
   this.gravity = this.gravity ? this.gravity.map((v, i) => v + .1 * (measured[i] - v)) : measured;
   this.world = worldFromCamera(this.gravity, this.forward ?? defaultForward(this.gravity));
  }
  const result = {status: 'no-hand', learning: 0, pose: this.pose, raw: null, fit: null, observations: null,
   closed: this.pinch.closed, gap: null};
  if (!landmarks || !this.world) return this.fade(result, time);
  const observations = result.observations = observe(landmarks, depth, camera);
  const centres = liftedCentres(observations);
  if (!this.shape) {
   this.shape = this.learner.add(centres, this.side);
   if (this.shape) this.fitter = new HandFitter(this.shape);
   result.status = 'learning';
   result.learning = this.learner.remaining;
   if (!this.shape) return result;
  }
  const fit = result.fit = this.fitter.update(observations, centres, this.side, time);
  if (!fit || fit.offPicture > BELIEVED_OFF || fit.seen < BELIEVED_SEEN) return this.fade(result, time, 'held');
  if (this.believed && time - this.believedAt < 2 * MISNAMED_JUMP_MS && angleBetween(fit.q, this.believed) > JUMP) {
   if (!this.jump || angleBetween(fit.q, this.jump.q) > JUMP / 2) this.jump = {q: fit.q, since: time};
   if (time - this.jump.since < (label && label !== this.side ? MISNAMED_JUMP_MS : JUMP_MS)) return this.fade(result, time, 'held');
  }
  this.jump = null;
  this.believed = fit.q;
  const rotation = handInWorld(this.world, matrixFromQuaternion(fit.q));
  const q = this.rotation.update(quaternionFromMatrix(rotation), time / 1000);
  const position = this.position.update(apply(this.world, fit.t), time / 1000);
  result.gap = distance(fit.joints[4], fit.joints[8]);
  result.closed = this.pinch.update(result.gap);
  result.raw = handAngles(rotation);
  result.pose = this.pose = {position, q, rotation: matrixFromQuaternion(q), angles: handAngles(matrixFromQuaternion(q)),
   fingers: fit.angles, distance: fit.t[2]};
  this.believedAt = time;
  result.status = 'tracked';
  return result;
 }

 // A hand that is seen but whose fit is not believed: the last pose stands for a moment, then it counts as lost.
 fade(result, time, status = result.status) {
  if (status !== 'no-hand') result.status = time - this.believedAt < HOLD_MS ? 'held' : 'lost';
  return result;
 }
}
