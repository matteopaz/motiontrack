// From the tracked hand to the pose asked of the gripper.
//
// Everything is relative to the moment control starts: the hand's pose at that moment stands for the gripper's
// pose at that moment, whatever the two are, and the gripper then moves as the hand moves.
//
// Position: the centre of the palm moves the grip point, scaled by the gain. Only where the palm is counts, not
// how the hand is turned, so a turn of the hand (or a wobble in its measured orientation) never throws the
// gripper sideways.
//
// Orientation: the hand's turns are replayed on the gripper as seen through one fixed re-aiming, the shortest
// turn that brings the direction of the hand's fingers at the start onto the direction of the gripper's fingers.
// So a roll of the forearm about the fingers is always a spin of the gripper about its own axis (the arm's last
// joint), bending the wrist pitches the gripper about the same sideways axis, and swinging the fingers to one
// side swings the gripper's tip to that side. With the fingers already along the gripper the re-aiming is
// nothing, and the gripper turns exactly as the hand does. The gripper is never asked to lean further from
// straight down than the arm can follow over the table: past that it keeps leaning the way the hand asks, at
// the limit, and comes back with the hand. `lean` scales how much of the asked lean is passed on at all: a hand
// reaching about tilts all the time without meaning to (a median 42 degrees from its starting pose in one live
// run), and a gripper that copies every bit of that spends its time at the edge of what the wrist can do. The hand's measured orientation is taken with a little slack: it has to
// turn 3 degrees before the gripper starts to follow, and the gripper then follows 3 degrees behind. A hand held
// still reads as turning about a degree every frame; without the slack the arm chases that all the time. (On a
// recorded hand holding poses, the slack leaves the asked orientation unchanged in over half the frames and adds
// about 2 degrees of lag while the hand turns.)
//
// Gripping: closing or opening the fingers disturbs the measured hand (the palm arches, the tracker shifts), so
// the pose asked for is held still from just before the gripper changes until a moment after, and control then
// carries on from that held pose: whatever the hand seemed to do meanwhile is dropped, not caught up with.
// (Grasp stabilisation as in Chen et al., "Pose Retargeting from a Single RGB Camera", ICRA 2026. Their hold
// starts when the fingers move fast; our thumb-to-index gap is too noisy for that, changing by over 12 mm in
// 100 ms in about one still frame in ten, so ours starts when the grip state changes and looks back 100 ms.)
import {angleBetween, cross, distance, length, matrixFromQuaternion, multiply, quaternionFromMatrix, scale, slerp, transpose} from './geometry.js';

const column = (matrix, i) => matrix.map(row => row[i]);
const smooth = t => t * t * (3 - 2 * t);
const blend = (from, to, t) => ({p: from.p.map((v, i) => v + t * (to.p[i] - v)), q: slerp(from.q, to.q, t)});
const DOWN = [0, 0, -1];

/** The rotation (matrix) by `angle` radians about the unit vector `axis`. */
function turnAbout([x, y, z], angle) {
 const c = Math.cos(angle), s = Math.sin(angle), k = 1 - c;
 return [[c + x * x * k, x * y * k - z * s, x * z * k + y * s],
  [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
  [z * x * k - y * s, z * y * k + x * s, c + z * z * k]];
}

/** The shortest rotation (matrix) that turns unit vector `from` onto unit vector `to`. When they point opposite
 * ways any half turn would do; it is then made about `side`, which must be square to `from`. */
export function turnBetween(from, to, side) {
 const product = cross(from, to), sine = length(product);
 const cosine = from[0] * to[0] + from[1] * to[1] + from[2] * to[2];
 if (sine < 1e-6) return cosine > 0 ? [[1, 0, 0], [0, 1, 0], [0, 0, 1]] : turnAbout(side, Math.PI);
 return turnAbout(scale(product, 1 / sine), Math.atan2(sine, cosine));
}

/** `rotation` (a gripper orientation) with its lean from straight down changed to `to(lean)` radians, by the
 * shortest turn: it keeps leaning the same way and keeps its spin. */
export function relean(rotation, to) {
 const approach = column(rotation, 2);
 const lean = Math.acos(Math.max(-1, Math.min(1, -approach[2]))), wanted = to(lean);
 if (Math.abs(wanted - lean) < 1e-12) return rotation;
 const hinge = cross(approach, DOWN), size = length(hinge);
 // Pointing straight up there is no side to come down on: come down over the gripper's own side axis.
 return multiply(turnAbout(size < 1e-6 ? column(rotation, 1) : scale(hinge, 1 / size), lean - wanted), rotation);
}

/** `rotation` brought back to within `most` radians of pointing straight down. */
export const capLean = (rotation, most) => relean(rotation, lean => Math.min(lean, most));

export const DEFAULTS = {
 gain: 2,            // gripper travel per unit of hand travel, until a range has been calibrated
 lean: 1,            // how much of the lean the hand asks for the gripper takes: 1 all of it, 0 none (it only spins)
 maxLean: 55 * Math.PI / 180,  // the furthest from straight down the gripper is asked to lean
 slack: 3 * Math.PI / 180,     // how far the hand's measured orientation may wobble without the gripper following
 easeMs: 400,        // catching up with a hand that was briefly lost takes at least this long...
 easeSpeed: .4,      // ...and longer, at this speed in m/s, when the gripper has far to go
 reanchorMs: 1000,   // a hand that was gone this long carries on from where the gripper is, not where it left off
 holdMs: 330,        // the pose asked for stands still this long after the gripper last started to close or open
 lookBackMs: 100,    // the pose that stands still is the one from this long before the change was seen...
 lookBackM: .015,    // ...unless the target had moved further than this in that time (a hand in motion)
};

/**
 * Turns hand poses into gripper targets. `engage` starts control, `update` is called once per tracked frame and
 * returns {p, q, opening, closed} (grip point in world metres, xyzw quaternion, jaw opening 0 or 1) or null
 * when the arm should hold still. The jaws are wide open unless the hand pinches or the latch is on: following
 * the thumb-to-index gap in between left the gripper nearly shut whenever the hand was relaxed, its thumb resting
 * by the index finger. A hand is {position, rotation, closed}: `rotation` is a matrix whose
 * columns are the hand's axes in the world (across the palm, along the fingers, out of the palm). A gripper is
 * {p, q}: its grip point and its orientation.
 */
export class Teleop {
 constructor(options = {}) {
  Object.assign(this, DEFAULTS, options, {engaged: false, latch: false, closed: false, range: null,
   centreHand: null, centreArm: null, aim: null, offset: null, ease: null, hold: null, lostAt: null, sent: [],
   steady: null});
 }

 /** Per-axis gain: from the calibrated range, or the same gain on every axis. */
 get gains() { return this.range ? this.range.gain : [this.gain, this.gain, this.gain]; }

 /**
  * Size the gains from a calibrated range, so that the hand's box (`hand`: {low, high} of the palm centre) is as
  * big for the hand as the arm's box (`arm`) is for the gripper. Null goes back to the plain gain.
  */
 setRange(hand, arm) {
  this.range = hand && {gain: hand.low.map((v, i) => (arm.high[i] - arm.low[i]) / Math.max(hand.high[i] - v, .05)), hand, arm};
 }

 /** Start following: the hand as it is now stands for the gripper as it is now. */
 engage(hand, gripper) {
  // gripper = aim x hand x offset, with `aim` bringing the fingers' direction onto the gripper's.
  this.aim = turnBetween(column(hand.rotation, 1), column(matrixFromQuaternion(gripper.q), 2), column(hand.rotation, 0));
  this.rebase(hand, gripper);
  Object.assign(this, {engaged: true, ease: null, hold: null, lostAt: null, sent: [], steady: quaternionFromMatrix(hand.rotation)});
 }

 // The hand's orientation with the slack taken out: it stays where it was until the hand has turned more than
 // the slack away, then follows that far behind.
 steadied(rotation) {
  const q = quaternionFromMatrix(rotation), away = angleBetween(this.steady, q);
  if (away > this.slack) this.steady = slerp(this.steady, q, 1 - this.slack / away);
  return matrixFromQuaternion(this.steady);
 }

 // From here on, the hand as it is now means the gripper pose `pose`, in position and in orientation.
 rebase(hand, pose) {
  this.anchor(hand, pose);
  this.offset = multiply(transpose(multiply(this.aim, hand.rotation)), matrixFromQuaternion(pose.q));
 }

 release() { this.engaged = false; }

 /** From here on, the palm where it is now means the grip point where `gripper.p` is. */
 anchor(hand, gripper) {
  this.centreHand = [...hand.position];
  this.centreArm = [...gripper.p];
 }

 /** The gripper orientation (matrix) a hand orientation asks for, and the hand orientation that asks for one. */
 gripperFor(hand) {
  return relean(multiply(this.aim, multiply(hand, this.offset)), lean => Math.min(this.lean * lean, this.maxLean));
 }
 handFor(gripper) { return multiply(transpose(this.aim), multiply(gripper, transpose(this.offset))); }

 /** The pose the hand asks for right now, with nothing held back. */
 live(hand) {
  const gains = this.gains;
  return {p: this.centreArm.map((v, i) => v + gains[i] * (hand.position[i] - this.centreHand[i])),
   q: quaternionFromMatrix(this.gripperFor(hand.rotation))};
 }

 // A gentle catch-up from where the gripper is: slow enough that it never has to rush to the hand's pose.
 easeFrom(hand, gripper, time) {
  const ms = Math.max(this.easeMs, this.easeMs && 1000 * distance(this.live(hand).p, gripper.p) / this.easeSpeed);
  return {from: {p: gripper.p, q: gripper.q}, start: time, ms};
 }

 /** `hand`: from the tracker, or null when the hand is not tracked. `gripper`: as it is now. `time` in ms. */
 update(hand, gripper, time) {
  if (!this.engaged) return null;
  if (!hand) { this.lostAt ??= time; return null; }
  if (this.lostAt !== null) {
   if (time - this.lostAt > this.reanchorMs) this.anchor(hand, gripper);
   Object.assign(this, {ease: this.easeFrom(hand, gripper, time), hold: null, lostAt: null, sent: [], steady: quaternionFromMatrix(hand.rotation)});
  }
  hand = {...hand, rotation: this.steadied(hand.rotation)};
  let live = this.live(hand);
  const closed = Boolean(hand.closed || this.latch);
  if (closed !== this.closed) {
   this.closed = closed;
   // The fingers were already moving before the change was seen: stand still at the pose from just before,
   // unless the hand was plainly on the move.
   const now = this.sent.at(-1)?.pose ?? live;
   const before = this.sent.find(entry => time - entry.time <= this.lookBackMs)?.pose ?? now;
   this.hold ??= {pose: distance(before.p, now.p) < this.lookBackM ? before : now};
   this.hold.until = time + this.holdMs;
  }
  if (this.hold && time >= this.hold.until) {
   this.rebase(hand, this.hold.pose);
   Object.assign(this, {hold: null, ease: null});
   live = this.live(hand);
  }
  let target = this.hold ? this.hold.pose : live;
  if (this.ease && !this.hold) {
   const t = this.ease.ms > 0 ? (time - this.ease.start) / this.ease.ms : 1;
   if (t >= 1) this.ease = null; else target = blend(this.ease.from, live, smooth(Math.max(0, t)));
  }
  this.sent.push({time, pose: target});
  while (time - this.sent[0].time > 400) this.sent.shift();
  return {...target, closed, opening: closed ? 0 : 1};
 }
}
