// The hand as the tracker models it: a rigid palm with jointed fingers, sized to the operator.
//
// Joints are numbered as the landmark detector numbers them: 0 wrist; 1-4 thumb (base to tip); 5-8 index,
// 9-12 middle, 13-16 ring, 17-20 little finger (knuckle to tip). Everything here is in the palm's own frame:
// origin at the centre of the six palm joints, y along the fingers, z out of the palm, x = y cross z.
import {cross, dot, length, median, normalize, scale, sub} from './geometry.js';

export const PALM = [0, 1, 5, 9, 13, 17];
export const FINGERS = [[5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]];
export const THUMB = [1, 2, 3, 4];
// How far under the skin each joint's centre sits (m): the depth camera sees skin, the detector marks centres.
export const JOINT_RADIUS = [
 .019, .016, .012, .010, .008, .014, .009, .0075, .0065, .014, .0095, .008, .007, .013, .009, .0075, .0065,
 .012, .008, .007, .006,
];

// Pairs of joints with flesh between them: the finger and thumb bones, and the palm as a web between its joints.
export const BONES = [...FINGERS, THUMB].flatMap(chain => [0, 1, 2].map(k => [chain[k], chain[k + 1]]))
 .concat([[0, 1], [0, 5], [0, 9], [0, 13], [0, 17], [5, 9], [9, 13], [13, 17], [1, 5]]);

// 22 joint angles in radians: four per finger (spread, knuckle bend, middle bend, end bend), then two per thumb
// bone (heading in the palm's plane, lift out of it).
export const ANGLES = 22;
const FINGER_LIMITS = [[-.5, .5], [-.4, 1.65], [-.05, 1.95], [-.05, 1.4]];
const THUMB_SWING = 1.3;  // how far each thumb bone may turn from where it sits in an open hand

/**
 * The operator's hand, from the joint centres of an open, flat hand in the palm's frame (21 points):
 * the palm's six joints, each finger's direction and bone lengths, and the thumb's bones.
 */
export function shapeFromOpenHand(open, spacing = .007) {
 const fingers = FINGERS.map(chain => {
  const reach = sub(open[chain[3]], open[chain[0]]);
  return {base: open[chain[0]], rest: normalize([reach[0], reach[1], 0]),
   lengths: [0, 1, 2].map(k => length(sub(open[chain[k + 1]], open[chain[k]])))};
 });
 const thumb = [0, 1, 2].map(k => {
  const bone = sub(open[THUMB[k + 1]], open[THUMB[k]]), size = length(bone);
  return {length: size, heading: Math.atan2(bone[1], bone[0]), lift: Math.asin(Math.max(-1, Math.min(1, bone[2] / size)))};
 });
 // The skin, as balls: one at every joint and a row of them along every bone, each [joint a, joint b, how far
 // from a to b, radius]. A ball's centre moves with its two joints.
 const skin = JOINT_RADIUS.map((radius, i) => [i, i, 0, radius]);
 for (const [a, b] of BONES) {
  const count = Math.ceil(length(sub(open[b], open[a])) / spacing);
  for (let k = 1; k < count; k++) skin.push([a, b, k / count, JOINT_RADIUS[a] + (JOINT_RADIUS[b] - JOINT_RADIUS[a]) * k / count]);
 }
 return {open, palm: PALM.map(i => open[i]), fingers, thumb, skin};
}

/** The joint angles of the open hand the shape was measured from. */
export function openAngles(shape) {
 return [...Array(16).fill(0), ...shape.thumb.flatMap(bone => [bone.heading, bone.lift])];
}

/** Lowest and highest value of each joint angle. */
export function angleLimits(shape) {
 return [...FINGERS.flatMap(() => FINGER_LIMITS),
  ...shape.thumb.flatMap(bone => [[bone.heading - THUMB_SWING, bone.heading + THUMB_SWING], [bone.lift - .9, bone.lift + 1.3]])];
}

/** All 21 joint centres in the palm's frame for the given joint angles. */
export function jointsInPalm(shape, angles) {
 const joints = new Array(21);
 PALM.forEach((index, k) => { joints[index] = shape.palm[k]; });
 shape.fingers.forEach((finger, f) => {
  const [spread, ...bends] = angles.slice(4 * f, 4 * f + 4);
  const c = Math.cos(spread), s = Math.sin(spread);
  const ahead = [c * finger.rest[0] - s * finger.rest[1], s * finger.rest[0] + c * finger.rest[1]];
  let point = finger.base, bend = 0;
  for (let k = 0; k < 3; k++) {
   bend += bends[k];
   const flat = Math.cos(bend) * finger.lengths[k];
   point = [point[0] + flat * ahead[0], point[1] + flat * ahead[1], point[2] + Math.sin(bend) * finger.lengths[k]];
   joints[FINGERS[f][k + 1]] = point;
  }
 });
 let point = joints[1];
 shape.thumb.forEach((bone, k) => {
  const heading = angles[16 + 2 * k], lift = angles[17 + 2 * k], flat = Math.cos(lift) * bone.length;
  point = [point[0] + flat * Math.cos(heading), point[1] + flat * Math.sin(heading), point[2] + Math.sin(lift) * bone.length];
  joints[THUMB[k + 1]] = point;
 });
 return joints;
}

/**
 * The palm's frame built straight from measured joint centres: y from the wrist to the knuckles, z out of the
 * palm, origin at the centre of the palm joints that were measured. Returns {rotation (matrix, palm to the
 * points' frame), origin} or null.
 */
export function palmFrame(points, side) {
 const [wrist, index, little] = [0, 5, 17].map(i => points[i]);
 const knuckles = [5, 9, 13, 17].map(i => points[i]).filter(Boolean);
 if (!wrist || !index || !little || knuckles.length < 3) return null;
 const centre = list => scale(list.reduce((sum, p) => [sum[0] + p[0], sum[1] + p[1], sum[2] + p[2]], [0, 0, 0]), 1 / list.length);
 const along = sub(centre(knuckles), wrist), across = sub(index, little);
 let palm = cross(across, along);
 if (length(along) < .02 || length(across) < .02 || length(palm) < 1e-5) return null;
 palm = scale(normalize(palm), side === 'Left' ? -1 : 1);
 const x = normalize(cross(along, palm)), y = cross(palm, x);
 return {rotation: [[x[0], y[0], palm[0]], [x[1], y[1], palm[1]], [x[2], y[2], palm[2]]],
  origin: centre(PALM.map(i => points[i]).filter(Boolean))};
}

/**
 * Collects open-hand frames and turns them into a shape. A frame counts when every joint is measured, the palm
 * or the back of the hand faces the camera, and the fingers are straight.
 */
export class ShapeLearner {
 constructor(needed = 20) {
  this.needed = needed;
  this.samples = [];
 }

 get remaining() { return this.needed - this.samples.length; }

 /** `centres`: 21 joint centres in the camera's frame (or null where not measured). Returns a shape when done. */
 add(centres, side) {
  if (centres.some(point => !point)) return null;
  const frame = palmFrame(centres, side);
  if (!frame) return null;
  const normal = frame.rotation.map(row => row[2]);
  const width = length(sub(centres[5], centres[17]));
  const straight = FINGERS.every(chain => {
   const bones = [0, 1, 2].map(k => sub(centres[chain[k + 1]], centres[chain[k]]));
   // Roughly straight is enough: bone lengths do not depend on the bend, and the directions are flattened below.
   return dot(normalize(bones[0]), normalize(bones[1])) > .6 && dot(normalize(bones[1]), normalize(bones[2])) > .6;
  });
  if (Math.abs(dot(normal, normalize(frame.origin))) < .8 || width < .045 || width > .11 || !straight) return null;
  const toPalm = point => { const d = sub(point, frame.origin); return [0, 1, 2].map(k => frame.rotation[0][k] * d[0] + frame.rotation[1][k] * d[1] + frame.rotation[2][k] * d[2]); };
  this.samples.push(centres.map(toPalm));
  if (this.samples.length < this.needed) return null;
  const middle = this.samples[0].map((_, joint) => [0, 1, 2].map(axis => median(this.samples.map(sample => sample[joint][axis]))));
  // Put the averaged hand exactly in its own palm frame.
  const own = palmFrame(middle, side);
  const open = middle.map(point => { const d = sub(point, own.origin); return [0, 1, 2].map(k => own.rotation[0][k] * d[0] + own.rotation[1][k] * d[1] + own.rotation[2][k] * d[2]); });
  this.samples = [];
  return shapeFromOpenHand(open);
 }
}
