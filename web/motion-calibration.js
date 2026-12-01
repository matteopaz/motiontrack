// Calibration by moving the hand: the operator holds it at rest, then reaches forward, up, down, left and
// right. The directions of those reaches give the workspace axes as the camera sees them, wherever the phone
// stands; their lengths give how far the operator reaches, which sets how much the arm moves per centimetre.
import {Matrix4, Quaternion, Vector3} from 'three';

export const CALIBRATION_STEPS = [
 {key: 'rest', prompt: 'Hold your hand still at rest, close to your body.'},
 {key: 'forward', prompt: 'Reach forward as far as is comfortable and hold still.'},
 {key: 'up', prompt: 'Raise your hand as high as is comfortable and hold still.'},
 {key: 'down', prompt: 'Lower your hand as far as is comfortable and hold still.'},
 {key: 'left', prompt: 'Move your hand to the left as far as is comfortable and hold still.'},
 {key: 'right', prompt: 'Move your hand to the right as far as is comfortable and hold still.'},
];
const STILL_MS = 600;       // how long the hand must stay put
const STILL_SPREAD = .02;   // within this many metres
const MIN_SAMPLES = 6;
const MIN_REACH = .08;      // a reach must end at least this far from rest ...
const MIN_MOVE = .06;       // ... and from the previous captured point
const READ_MS = 900;        // time to read a prompt before a capture can happen
const GAIN_RANGE = [.5, 6];

export class MotionCalibration {
 constructor() {
  this.index = 0;
  this.points = {};
  this.samples = [];
  this.stepStarted = null;
  this.last = null;
 }

 get step() { return CALIBRATION_STEPS[this.index] ?? null; }
 get done() { return this.index >= CALIBRATION_STEPS.length; }

 // position: the hand in the camera's frame, metres. Returns the key of a step captured by this sample.
 push(position, time) {
  if (this.done) return null;
  this.stepStarted ??= time;
  this.samples.push({position: position.clone(), time});
  while (time - this.samples[0].time > STILL_MS) this.samples.shift();
  if (time - this.stepStarted < READ_MS || this.samples.length < MIN_SAMPLES ||
      time - this.samples[0].time < .75 * STILL_MS) return null;
  const mean = this.samples.reduce((sum, sample) => sum.add(sample.position), new Vector3())
   .divideScalar(this.samples.length);
  if (this.samples.some(sample => sample.position.distanceTo(mean) > STILL_SPREAD)) return null;
  const {key} = this.step;
  if (key !== 'rest' && (mean.distanceTo(this.points.rest) < MIN_REACH || mean.distanceTo(this.last) < MIN_MOVE)) {
   return null;
  }
  this.points[key] = this.last = mean;
  this.index++;
  this.samples = [];
  this.stepStarted = time;
  return key;
 }

 // reach: how far the arm can go from its start, metres: {forward, up, down, left, right}.
 // Returns {rotation, axisGain, axisGainBack, originOffset, rest, hand} or {error}.
 result(reach) {
  const {rest, forward, up, down, left, right} = this.points;
  // Up is the up-minus-down reach, exactly; left is the left-minus-right reach made square to it; forward is
  // whatever is square to both. The forward reach does not set a direction. People reach toward the phone,
  // which is along the camera's line of sight, and with the phone leaning back that line slopes: taking it as
  // "forward" tilted the whole frame by the phone's lean, so a hand pointing straight down read as leaning.
  // Up-down and left-right are also the two reaches the camera measures best (across the picture, not in depth).
  const vertical = up.clone().sub(down);
  const sideways = left.clone().sub(right);
  const reachOut = forward.clone().sub(rest);
  const z = vertical.clone().normalize();
  const y = sideways.clone().addScaledVector(z, -sideways.dot(z)).normalize();
  const x = y.clone().cross(z);
  // The reaches should be roughly at right angles, with left on the operator's left and forward ahead.
  if (Math.abs(sideways.clone().normalize().dot(z)) > .6) return {error: 'Up-down and left-right were not at right angles.'};
  if (reachOut.dot(x) < .3 * reachOut.length()) {
   return {error: reachOut.dot(x) < 0 ? 'Left and right looked swapped.' : 'The forward reach was not forward.'};
  }
  // Columns x, y, z turn workspace axes into camera directions; the inverse is what the control needs.
  const rotation = new Quaternion().setFromRotationMatrix(new Matrix4().makeBasis(x, y, z)).invert();
  const along = (a, b, axis) => Math.abs(a.clone().sub(b).dot(axis));
  const hand = {
   forward: along(forward, rest, x), up: along(up, rest, z), down: along(rest, down, z),
   left: along(left, rest, y), right: along(rest, right, y),
  };
  const gain = (arm, operator) => Math.min(GAIN_RANGE[1], Math.max(GAIN_RANGE[0], arm / Math.max(operator, .02)));
  // One gain per axis: the arm's whole range along it over the operator's. Sideways and up-down are mapped
  // range onto range (the operator's right-to-left onto the arm's, lowest-to-highest onto the arm's), so both
  // ends land on the arm's ends without a change of gain at the rest point; `originOffset` is where the rest
  // point lands relative to the arm's start for that to hold. Forward runs from rest to the forward extreme.
  const span = (armA, armB, handA, handB) => {
   const g = gain(armA + armB, handA + handB);
   return [g, (armA - armB) / 2 - g * (handA - handB) / 2];
  };
  const [gy, oy] = span(reach.left, reach.right, hand.left, hand.right);
  const [gz, oz] = span(reach.up, reach.down, hand.up, hand.down);
  const axisGain = new Vector3(gain(reach.forward, hand.forward), gy, gz);
  return {rotation, axisGain, axisGainBack: axisGain.clone(), originOffset: new Vector3(0, oy, oz), rest: rest.clone(), hand};
 }
}
