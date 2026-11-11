import {Quaternion, Vector3} from 'three';

const HISTORY_MS = 440;
const MIN_SPAN_MS = 250;
const MAX_AGE_MS = 110;
const MAX_POSITION_SPREAD = .019;
const MAX_ROTATION_SPREAD = 17 * Math.PI / 180;
const TOOL_FORWARD = new Vector3(0, 1, 0);
const TOOL_NORMAL = new Vector3(0, 0, 1);
const ENDPOINTS = {left:[1, 1], right:[1, -1], up:[2, 1], down:[2, -1], near:[0, -1], far:[0, 1]};

function median(values) {
 const sorted = [...values].sort((a, b) => a - b);
 const middle = Math.floor(sorted.length / 2);
 return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

function meanRotation(rotations) {
 // A quaternion and its negation represent the same rotation. Align the
 // samples before averaging so the signs cannot cancel.
 const reference = rotations[0];
 const sum = [0, 0, 0, 0];
 for (const rotation of rotations) {
  const sign = rotation.dot(reference) < 0 ? -1 : 1;
  const elements = rotation.toArray();
  for (let i = 0; i < sum.length; i++) sum[i] += sign * elements[i];
 }
 return new Quaternion().fromArray(sum).normalize();
}

function visibleReference(rotation) {
 const normal = TOOL_NORMAL.clone().applyQuaternion(rotation);
 const fingers = TOOL_FORWARD.clone().applyQuaternion(rotation);
 return normal.x > .32 && normal.z < -.30 && fingers.x > .45;
}

const TILT_HINT = 'Raise your fingertips about 45° so the laptop can see your palm.';
const TRACKING_HINTS = {
 'SEARCHING': 'No hand detected. Hold an open hand near the middle of the camera view and raise your fingertips.',
 'OTHER HAND / HOLD': 'Use the same hand you started calibration with.',
 'PALM PARTLY LOST': 'Center your hand in the camera view and keep the wrist and knuckles visible.',
 'PALM POSE UNRELIABLE': TILT_HINT,
 'VERIFYING POSE': 'Hold your hand still while tracking catches up.',
 'STALE FRAME / HOLD': 'Camera frames are delayed. Hold this pose for a moment.',
 'INFERENCE FRAME LOST': 'Tracking missed a frame. Hold this pose for a moment.',
};

export class CalibrationCapture {
 constructor() {
  this.clear();
 }

 clear() {
  this.frames = [];
  this.status = 'SEARCHING';
 }

 update(pose, frame, hand, status = pose ? 'HAND TRACKED' : 'SEARCHING') {
  this.status = status;
  if (!pose) return;
  const last = this.frames.at(-1);
  if (last && frame <= last.frame) return;
  if (last && (frame - last.frame > MAX_AGE_MS || hand !== last.hand)) this.frames = [];
  this.frames.push({pose, frame, hand});
  this.frames = this.frames.filter(sample => frame - sample.frame <= HISTORY_MS);
 }

 isFresh(now) {
  const last = this.frames.at(-1);
  return last && now - last.frame <= MAX_AGE_MS;
 }

 read(now, step = 'center', center = null) {
  if (!this.isFresh(now)) {
   return {hint:TRACKING_HINTS[this.status] ?? 'Waiting for a fresh hand pose.'};
  }
  const last = this.frames.at(-1);
  const recent = this.frames.filter(sample => now - sample.frame <= HISTORY_MS);
  if (recent.length < 6 || last.frame - recent[0].frame < MIN_SPAN_MS) {
   return {hint:'Hold this pose briefly.'};
  }
  const positions = [0, 1, 2].map(axis => median(recent.map(({pose}) => pose.p[axis])));
  const inliers = recent.filter(({pose}) =>
   Math.hypot(...pose.p.map((value, i) => value - positions[i])) <= MAX_POSITION_SPREAD);
  if (inliers.length < Math.max(6, Math.ceil(.8 * recent.length))
      || inliers.at(-1).frame - inliers[0].frame < MIN_SPAN_MS
      || now - inliers.at(-1).frame > MAX_AGE_MS) {
   return {hint:'Hold your hand still.'};
  }
  const rotations = inliers.map(({pose}) => new Quaternion().fromArray(pose.r).normalize());
  const rotation = meanRotation(rotations);
  if (!visibleReference(rotation)) {
   return {hint:TILT_HINT};
  }
  if (center) {
   const [axis, sign] = ENDPOINTS[step];
   if (sign * (positions[axis] - center.p[axis]) < .025) {
    return {hint:'Move farther from center in the direction shown.'};
   }
   const reference = new Quaternion().fromArray(center.r);
   if (rotations.some(rotation => reference.angleTo(rotation) > .75)) {
    return {hint:'Keep your wrist in the same position as at center.'};
   }
  }
  if (rotations.some(sample => rotation.angleTo(sample) > MAX_ROTATION_SPREAD)) {
   return {hint:'Hold your wrist still.'};
  }
  return {hint:'Ready. Press Space or click Capture.', anchor:{p:positions, r:rotation.toArray()}, hand:last.hand};
 }
}
