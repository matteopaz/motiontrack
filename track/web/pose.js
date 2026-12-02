// From the detector's landmarks and the depth picture to what the hand fit needs, and from the camera's frame
// to the operator's world: which way is up, which way is forward, and the hand's roll, pitch and yaw.
import {apply, cross, dot, median, normalize, scale, sub, transpose} from './geometry.js';
import {PALM} from './hand-model.js';

const NEAR = .10, FAR = 1.5;
// The hand is everything from this far in front of the palm to this far behind it; beyond is background.
const IN_FRONT = .20, BEHIND = .13;

/**
 * What the camera reports for each landmark: the line of sight through it (`ray`, a unit vector in the camera's
 * frame: x right, y down, z along the view) and the distance to the skin along that line (`range`, metres, or
 * null where the depth camera has no reading on the hand). `landmarks` are in picture fractions, `depth` is
 * {data, width, height} in metres over the same view, `camera` holds the picture's fx, fy, cx, cy, width, height.
 */
export function observe(landmarks, depth, camera) {
 const {data, width, height} = depth;
 const palmPixels = Math.hypot((landmarks[5].x - landmarks[17].x) * width, (landmarks[5].y - landmarks[17].y) * height);
 const radius = Math.max(1, Math.min(4, Math.round(.09 * palmPixels)));
 const area = (2 * radius + 1) ** 2;
 const around = (landmark, near, far) => {
  const u = Math.round(landmark.x * width - .5), v = Math.round(landmark.y * height - .5), values = [];
  for (let y = Math.max(0, v - radius); y <= Math.min(height - 1, v + radius); y++) {
   for (let x = Math.max(0, u - radius); x <= Math.min(width - 1, u + radius); x++) {
    const z = data[y * width + x];
    if (z > near && z < far) values.push(z);
   }
  }
  return values;
 };
 const coarse = indices => indices.map(i => around(landmarks[i], NEAR, FAR)).filter(values => values.length >= 3).map(median);
 let palm = coarse(PALM);
 if (palm.length < 2) palm = coarse(landmarks.map((_, i) => i));
 const middle = palm.length >= 2 ? median(palm) : null;
 return landmarks.map(landmark => {
  const a = (landmark.x * camera.width - .5 - camera.cx) / camera.fx, b = (landmark.y * camera.height - .5 - camera.cy) / camera.fy;
  const stretch = Math.hypot(a, b, 1);
  const values = middle === null ? [] : around(landmark, middle - IN_FRONT, middle + BEHIND);
  return {ray: [a / stretch, b / stretch, 1 / stretch], range: values.length < Math.max(3, .25 * area) ? null : median(values) * stretch};
 });
}

/**
 * Open or closed, from the thumb-to-index fingertip gap: closes under 3 cm, opens over 5 cm, each only after
 * two frames in a row, and keeps its state while the gap is not known.
 */
export class Pinch {
 constructor(close = .03, open = .05) {
  Object.assign(this, {close, open, closed: false, pending: 0});
 }

 update(gap) {
  if (gap === null) { this.pending = 0; return this.closed; }
  const wants = this.closed ? gap > this.open : gap < this.close;
  this.pending = wants ? this.pending + 1 : 0;
  if (this.pending >= 2) { this.closed = !this.closed; this.pending = 0; }
  return this.closed;
 }
}

/**
 * The world's axes written in the camera's frame, as matrix rows (forward, left, up): multiply a camera-frame
 * vector by it to get world coordinates. Up is opposite to gravity. Forward is the horizontal part of `forward`.
 */
export function worldFromCamera(gravity, forward) {
 const up = scale(normalize(gravity), -1);
 const ahead = normalize(sub(forward, scale(up, dot(forward, up))));
 return [ahead, cross(up, ahead), up];
}

/** Gravity from the phone's motion sensor (phone axes: x right, y to the top edge, z out of the screen), in the
 * front camera's frame. */
export const gravityInCamera = ([x, y, z]) => [-y, x, z];

/**
 * Which way is "away from the operator" before they have pointed it out: with the phone lying flat it is the
 * phone's top edge; with the phone standing it is back toward the phone, since the operator faces the screen.
 */
export function defaultForward(gravity) {
 const flat = Math.abs(normalize(gravity)[2]) > .7;
 return flat ? [-1, 0, 0] : [0, 0, -1];
}

// The hand's frame (x toward the thumb side, y along the fingers, z out of the palm) against a body frame with
// x along the fingers, y to the left and z out of the back of the hand: the same axes relabelled.
const BODY = [[0, 1, 0], [1, 0, 0], [0, 0, -1]];

/** The hand's orientation in the world as a matrix (hand to world), from its camera-frame rotation matrix and
 * the rows of worldFromCamera. */
export const handInWorld = (world, rotation) => world.map(axis => apply(transpose(rotation), axis));

/**
 * Roll, pitch and yaw of the hand in degrees, zero with the palm flat, facing down, fingers pointing away from
 * the operator. Yaw: fingers swing left (+). Pitch: fingertips dip (+). Roll: about the fingers, the right
 * edge of the hand drops (+); for a right hand, thumb up is +90 and palm up is 180.
 * With the fingers within 20 degrees of straight up or down, roll and yaw are nearly the same turn and the
 * split between them swings wildly on a still hand, so there the whole turn is reported as yaw and roll as 0.
 */
export function handAngles(handToWorld) {
 const body = handToWorld.map(row => apply(transpose(BODY), row));
 const pitch = -Math.asin(Math.max(-1, Math.min(1, body[2][0])));
 const degrees = 180 / Math.PI;
 if (Math.abs(body[2][0]) > .94) return {roll: 0, pitch: pitch * degrees, yaw: Math.atan2(-body[0][1], body[1][1]) * degrees};
 return {roll: Math.atan2(body[2][1], body[2][2]) * degrees, pitch: pitch * degrees,
  yaw: Math.atan2(body[1][0], body[0][0]) * degrees};
}

/** The hand-to-world rotation matrix of a hand with the given roll, pitch and yaw in degrees (see handAngles). */
export function handFromAngles({roll, pitch, yaw}) {
 const [r, p, y] = [roll, pitch, yaw].map(value => value * Math.PI / 180);
 const [cr, sr, cp, sp, cy, sy] = [Math.cos(r), Math.sin(r), Math.cos(p), Math.sin(p), Math.cos(y), Math.sin(y)];
 const body = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
  [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]];
 return body.map(row => apply(transpose(BODY), row));
}
