import {Quaternion, Vector3} from 'three';
import {fitHandPosition, palmIndices} from './hand-position.js?v=servo-review';
import {palmOrientation} from './hand-orientation.js';

const distance = (a, b) => Math.hypot(...a.map((v, i) => v - b[i]));
const angle = (a, b) => new Quaternion().fromArray(a).angleTo(new Quaternion().fromArray(b));
const vector = p => new Vector3(p.x, p.y, p.z);

// Gap between the thumb tip and the index fingertip, as a fraction of the palm's width (index knuckle to little
// finger knuckle): about 0.1 to 0.2 when they touch, 1 or more with the hand open.
export function pinchGap(world) {
 const points = [4, 8, 5, 17].map(i => world?.[i]);
 if (points.some(p => !p || ![p.x, p.y, p.z].every(Number.isFinite))) return null;
 const [thumb, index, first, last] = points.map(vector);
 const palm = first.distanceTo(last);
 return palm > 1e-6 ? thumb.distanceTo(index) / palm : null;
}

export function openness(world) {
 let total = 0;
 for (const [mcp, pip, tip] of [[5, 6, 8], [9, 10, 12], [13, 14, 16], [17, 18, 20]]) {
  const points = [mcp, pip, tip].map(i => world?.[i]);
  if (points.some(p => !p || ![p.x, p.y, p.z].every(Number.isFinite))) return null;
  const [base, joint, end] = points.map(vector);
  const a = base.sub(joint).normalize(), b = end.sub(joint).normalize();
  total += Math.min(1, Math.max(0, (-a.dot(b) - .1) / .8));
 }
 return total / 4;
}

export class HandPoseTracker {
 constructor() {
  this.reset();
 }

 reset() {
  this.last = null;
  this.pending = null;
  this.side = null;
  this.calibrating = false;
 }

 beginCalibration(frameTime) {
  this.pending = null;
  this.calibrating = true;
  const recent = this.last && frameTime - this.last.frame < 100 ? this.last : null;
  this.side = recent?.side ?? null;
  if (!recent) this.last = null;
  return recent;
 }

 finishCalibration() {
  this.calibrating = false;
 }

 update(result, aspect, stereoPosition = null) {
  const image = result.landmarks?.[0], world = result.world?.[0];
  const label = result.handedness?.[0]?.[0];
  const reject = status => {
   this.pending = null;
   return {status, pose: null};
  };
  if (!image || !world || !label) return reject('SEARCHING');
  if (this.side && label.categoryName !== this.side) return reject('OTHER HAND / HOLD');
  if (label.score < .64 || palmIndices.some(i => {
   const p = image[i];
   return !p || Math.min(p.x, p.y) < -.025 || Math.max(p.x, p.y) > 1.025;
  })) return reject('PALM PARTLY LOST');

  // This scale cancels in the calibrated map. A fixed scale makes the
  // measurement independent of the network's per-frame estimate of hand size.
  const fit = fitHandPosition(image, world, aspect, .043);
  const orientation = palmOrientation(world, label.categoryName);
  const grip = openness(world);
  if (!fit || fit.radius < .023 || fit.alignment < .50 || !orientation || grip === null) {
   return reject('PALM POSE UNRELIABLE');
  }
  const pose = {p: stereoPosition ?? fit.p, r: orientation.toArray(), grip};
  const candidate = {pose, frame: result.sent, side: label.categoryName};
  if (this.last) {
   const dt = Math.max(0, Math.min(.070, (result.sent - this.last.frame) / 1000));
   const suspect = distance(pose.p, this.last.pose.p) > .025 + 1.8 * dt
     || angle(pose.r, this.last.pose.r) > .23 + 9 * dt
     || label.categoryName !== this.last.side;
   if (suspect) {
    const confirmed = this.pending && result.sent - this.pending.frame < 100
      && this.pending.side === candidate.side
      && distance(pose.p, this.pending.pose.p) < .085
      && angle(pose.r, this.pending.pose.r) < .55;
    if (!confirmed) {
     this.pending = candidate;
     return {status: 'VERIFYING POSE', pose: null};
    }
   }
  }
  this.pending = null;
  this.last = candidate;
  if (this.calibrating && !this.side) this.side = candidate.side;
  return {status: 'HAND TRACKED', pose, alignment: fit.alignment};
 }
}
