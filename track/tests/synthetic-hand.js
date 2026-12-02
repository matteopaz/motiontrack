// A made-up hand for tests: its shape, and what a depth camera would report for it in any pose, including
// which joints are hidden behind other parts of the hand.
import {add, apply, length, matrixFromQuaternion, normalize, scale, sub} from '../web/geometry.js';
import {BONES, JOINT_RADIUS, jointsInPalm, palmFrame, shapeFromOpenHand} from '../web/hand-model.js';

// A right hand, open and flat: x toward the thumb, y along the fingers, z out of the palm (metres).
const DRAFT = [
 [0, -.05, 0], [.025, -.035, .006], [.045, -.012, .008], [.06, .012, .008], [.072, .034, .006],
 [.028, .035, 0], [.03, .07, 0], [.031, .093, 0], [.031, .113, 0],
 [.008, .04, 0], [.008, .08, 0], [.008, .105, 0], [.008, .127, 0],
 [-.012, .036, 0], [-.013, .072, 0], [-.013, .096, 0], [-.013, .116, 0],
 [-.03, .028, 0], [-.032, .055, 0], [-.033, .073, 0], [-.033, .09, 0],
];
const frame = palmFrame(DRAFT, 'Right');
export const OPEN = DRAFT.map(point => { const d = sub(point, frame.origin); return [0, 1, 2].map(k => frame.rotation[0][k] * d[0] + frame.rotation[1][k] * d[1] + frame.rotation[2][k] * d[2]); });
export const SHAPE = shapeFromOpenHand(OPEN);

let seed = 11;
export const random = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
const gauss = () => Math.sqrt(-2 * Math.log(random() + 1e-12)) * Math.cos(2 * Math.PI * random());

/**
 * What the camera reports for the hand at `state` ({q, t, angles}): per joint a line of sight and the distance
 * to the first skin along it. `noise` is the detector's error in metres at the hand (hidden joints get three
 * times as much) and `depthNoise` the depth camera's. Also returns the true joints and which are hidden.
 */
export function see(state, {noise = 0, depthNoise = 0, shape = SHAPE} = {}) {
 const rotation = matrixFromQuaternion(state.q);
 const joints = jointsInPalm(shape, state.angles).map(point => add(apply(rotation, point), state.t));
 const balls = joints.map((centre, i) => ({centre, radius: JOINT_RADIUS[i]}));
 for (const [a, b] of BONES) {
  const steps = Math.ceil(length(sub(joints[b], joints[a])) / .004);
  for (let k = 1; k < steps; k++) {
   const f = k / steps;
   balls.push({centre: add(scale(joints[a], 1 - f), scale(joints[b], f)), radius: (1 - f) * JOINT_RADIUS[a] + f * JOINT_RADIUS[b]});
  }
 }
 const first = ray => {
  let nearest = Infinity;
  for (const {centre, radius} of balls) {
   const along = ray[0] * centre[0] + ray[1] * centre[1] + ray[2] * centre[2];
   const inside = along * along - (centre[0] ** 2 + centre[1] ** 2 + centre[2] ** 2 - radius * radius);
   if (inside >= 0) nearest = Math.min(nearest, along - Math.sqrt(inside));
  }
  return nearest;
 };
 const hidden = joints.map((joint, i) => first(normalize(joint)) < length(joint) - JOINT_RADIUS[i] - .004);
 const observations = joints.map((joint, i) => {
  const wobble = noise * (hidden[i] ? 3 : 1);
  const ray = normalize(add(joint, [wobble * gauss(), wobble * gauss(), 0]));
  const range = first(ray);
  return {ray, range: Number.isFinite(range) ? range + depthNoise * gauss() : null};
 });
 return {observations, joints, hidden};
}

// Named finger poses: joint angles for an open hand, a fist and a thumb-to-index pinch.
export function fingers(kind, shape = SHAPE) {
 const thumb = shape.thumb.flatMap(bone => [bone.heading, bone.lift]);
 if (kind === 'fist') return [...Array(4).fill([0, 1.4, 1.6, 1.0]).flat(), thumb[0] + .5, .5, thumb[2] + .8, .6, thumb[4] + 1.0, .5];
 if (kind === 'pinch') return [0, .9, .9, .5, ...Array(3).fill([0, .3, .3, .2]).flat(), thumb[0] + .25, .75, thumb[2] + .35, .65, thumb[4] + .4, .5];
 return [...Array(16).fill(0), ...thumb];
}
