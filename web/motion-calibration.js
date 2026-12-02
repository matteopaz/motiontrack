// Calibration by moving the hand: the operator holds it at rest, then reaches forward, up, down, left and
// right. The directions of those reaches give the workspace axes as the camera sees them, wherever the phone
// stands; their lengths give how far the operator reaches, which sets how much the arm moves per centimetre.
import {Matrix4, Quaternion, Vector3} from 'three';

export const ALL_CALIBRATION_STEPS = [
 {key: 'rest', prompt: 'Hold your hand still at rest, close to your body.'},
 {key: 'forward', prompt: 'Reach forward as far as is comfortable and hold still.'},
 {key: 'up', prompt: 'Raise your hand as high as is comfortable and hold still.'},
 {key: 'down', prompt: 'Lower your hand as far as is comfortable and hold still.'},
 {key: 'left', prompt: 'Move your hand to the left as far as is comfortable and hold still.'},
 {key: 'right', prompt: 'Move your hand to the right as far as is comfortable and hold still.'},
 // Three hand poses, for pitch. The tracker's reading of how far the fingers are tipped is biased (a level hand
 // and a hand pointing down can read only some tens of degrees apart), so its readings at three known poses
 // are recorded and the readings in between are stretched to fit them.
 {key: 'poseDown', pose: true, prompt: 'Point your fingers straight down at the table and hold still. (Gripper down.)'},
 {key: 'poseFlat', pose: true, prompt: 'Hold your hand flat, fingers pointing forward, and hold still. (Gripper forward.)'},
 {key: 'poseUp', pose: true, prompt: 'Show your palm to the camera, fingers pointing up, and hold still. (Gripper up.)'},
];
// The pose steps are not asked for at present (user, 2026-12-02: back to the iteration before them).
export const CALIBRATION_STEPS = ALL_CALIBRATION_STEPS.filter(step => !step.pose);
// What the page asks for by default (user, 2026-12-02: "ask for a flat hand to measure gripper forward and hand
// pointed down to measure gripper straight down"): the reaches, then those two poses. Nothing past level is asked
// for or commanded. CALIBRATION_STEPS above is what ?pitch=off asks for.
export const PITCH_CALIBRATION_STEPS = ALL_CALIBRATION_STEPS.filter(step => step.key !== 'poseUp');
// The default since 2026-12-02 (user: "fingers forward = down palm = gripper forward adjust the last 2
// calibration accordingly"): the hand is held a quarter turn higher. A flat hand, fingers forward, is the gripper
// straight down; palm to the camera, fingers up, is the gripper forward. The fingers-down pose is never needed.
export const HAND_UP_CALIBRATION_STEPS = [...ALL_CALIBRATION_STEPS.filter(step => !step.pose),
 {key: 'poseFlat', pose: true, prompt: 'Hold your hand flat, fingers pointing forward, and hold still. (Gripper down.)'},
 {key: 'poseUp', pose: true, prompt: 'Show your palm to the camera, fingers pointing up, and hold still. (Gripper forward.)'}];
const POSE_READ_MS = 1800;  // time to read a pose prompt and get the hand there
const POSE_SPREAD = Math.cos(12 * Math.PI / 180);  // fingers' direction steady within 12 degrees
const POSE_CHANGE = Math.cos(20 * Math.PI / 180);  // and at least 20 degrees from the pose before
const POSE_GAP = 12;        // degrees the tracker's readings of two neighbouring poses must differ by
const STILL_MS = 600;       // how long the hand must stay put
const STILL_SPREAD = .02;   // within this many metres
const MIN_SAMPLES = 6;
const MIN_REACH = .08;      // a reach must end at least this far from rest ...
const MIN_MOVE = .06;       // ... and from the previous captured point
const READ_MS = 900;        // time to read a prompt before a capture can happen
const GAIN_RANGE = [1, 4];

export class MotionCalibration {
 constructor(steps = CALIBRATION_STEPS) {
  this.steps = steps;
  this.index = 0;
  this.points = {};
  this.poses = {};
  this.lastPose = null;
  this.samples = [];
  this.stepStarted = null;
  this.last = null;
 }

 get step() { return this.steps[this.index] ?? null; }
 get done() { return this.index >= this.steps.length; }

 // position: the hand in the camera's frame, metres. Returns the key of a step captured by this sample.
 // fingers: unit vector along the fingers in the same frame (needed for the pose steps).
 push(position, time, fingers = null) {
  if (this.done) return null;
  this.stepStarted ??= time;
  if (this.step.pose && !fingers) return null;
  this.samples.push({position: position.clone(), fingers: fingers?.clone() ?? null, time});
  while (time - this.samples[0].time > STILL_MS) this.samples.shift();
  if (this.step.pose) {
   if (time - this.stepStarted < POSE_READ_MS || this.samples.length < MIN_SAMPLES ||
       time - this.samples[0].time < .75 * STILL_MS || this.samples.some(sample => !sample.fingers)) return null;
   const direction = this.samples.reduce((sum, sample) => sum.add(sample.fingers), new Vector3()).normalize();
   if (this.samples.some(sample => sample.fingers.dot(direction) < POSE_SPREAD)) return null;
   if (this.lastPose && direction.dot(this.lastPose) > POSE_CHANGE) return null;
   const {key} = this.step;
   this.poses[key] = this.lastPose = direction;
   this.index++;
   this.samples = [];
   this.stepStarted = time;
   return key;
  }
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
  // The hand at rest is the arm at its start, exactly, so nothing moves on Enable. Each axis has one gain, the
  // same both ways (no change of feel at the rest point), and it is the larger of what the two directions
  // need: the arm's reach that way over the operator's. So every edge of the arm's range can be reached, and
  // the nearer edge (typically the table, a few centimetres below the start) is reached early rather than
  // only at the very end of the operator's reach.
  const axisGain = new Vector3(
   gain(reach.forward, hand.forward),
   Math.max(gain(reach.left, hand.left), gain(reach.right, hand.right)),
   Math.max(gain(reach.up, hand.up), gain(reach.down, hand.down)));
  // The tracker's reading, in degrees from straight down, of the fingers at the three poses.
  const read = key => this.poses[key] ? Math.acos(Math.max(-1, Math.min(1,
   -this.poses[key].clone().applyQuaternion(rotation).z))) * 180 / Math.PI : null;
  // In the hand-up test the two poses asked for stand for 0 and 90 degrees.
  const handUp = !this.steps.some(step => step.key === 'poseDown') && this.steps.some(step => step.key === 'poseUp');
  const pitch = handUp ? {down: read('poseFlat'), flat: read('poseUp'), up: null}
   : {down: read('poseDown'), flat: read('poseFlat'), up: read('poseUp')};
  // The up pose is optional: without it nothing past level is mapped.
  const usable = pitch.down !== null && pitch.flat !== null && pitch.flat - pitch.down >= POSE_GAP &&
   (pitch.up === null || pitch.up - pitch.flat >= POSE_GAP);
  return {rotation, axisGain, axisGainBack: axisGain.clone(), originOffset: new Vector3(), rest: rest.clone(), hand,
   pitch: usable ? pitch : null, pitchRead: pitch};
 }
}

// The fingers' true angle from straight down (degrees) for a reading of `measured`, given the readings at the
// three calibration poses: down = 0, flat = 90, up = 180, straight lines between, held at the ends.
export function truePitch(measured, pitch) {
 if (!pitch) return measured;
 if (measured <= pitch.flat) return Math.max(0, 90 * (measured - pitch.down) / (pitch.flat - pitch.down));
 if (pitch.up === null || pitch.up === undefined) return 90;
 return Math.min(180, 90 + 90 * (measured - pitch.flat) / (pitch.up - pitch.flat));
}
