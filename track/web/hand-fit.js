// Fits the jointed hand (hand-model.js) to what the camera reports for one frame.
//
// Each landmark gives a line of sight and, usually, the distance to the first skin along it. The fit moves the
// palm and bends the fingers until two things hold. Every joint lies on its line of sight. And along every line
// of sight, the first skin the *model* has there is at the measured distance. That second rule is what makes
// hidden joints useful instead of harmful: the line of sight to a knuckle hidden behind a fingertip ends on the
// model's fingertip too, so the measurement places the fingertip, and nothing has to guess what is hidden.
// Finger joints only bend the way fingers bend, which ties what is visible to the palm.
import {add, apply, compose, cross, dot, length, matrixFromQuaternion, normalizeQuaternion, quaternionFromMatrix,
 scale} from './geometry.js';
import {ANGLES, JOINT_RADIUS, angleLimits, jointsInPalm, openAngles, palmFrame} from './hand-model.js';

const PICTURE = .005;      // m: how well a joint's place in the picture is trusted, as a sideways distance
const DISTANCE = .005;     // m: how well a measured distance is trusted
const AGREE = .012;        // m: distances within this of the fit agree with it; beyond, they count less
const FAR_OFF = 3;         // picture errors beyond this many PICTURE units count linearly, not squared
const COVERED = .008;      // m: a joint this far behind the model's own skin on its line of sight is hidden
const LIMIT = 30, COUPLE = 3, SPREAD = 1, CARRY = .6;  // strengths of the finger-angle rules, per radian
const POOR = 12;           // a fit costing more than this per observed joint is not believed
const SIZE = 6 + ANGLES;

const turned = (q, w) => {
 const angle = length(w);
 if (angle < 1e-12) return q;
 const s = Math.sin(angle / 2) / angle;
 return normalizeQuaternion(compose([w[0] * s, w[1] * s, w[2] * s, Math.cos(angle / 2)], q));
};
const moved = (state, step) => ({
 q: turned(state.q, step.slice(0, 3)), t: add(state.t, step.slice(3, 6)),
 angles: state.angles.map((angle, i) => angle + step[6 + i]),
});
const softened = (value, knee) => Math.abs(value) <= knee ? value * value : 2 * knee * Math.abs(value) - knee * knee;
const trust = (value, knee) => Math.abs(value) <= knee ? 1 : Math.sqrt(knee / Math.abs(value));

// Solve A x = b for a symmetric positive-definite A (Cholesky), in place.
function solve(A, b) {
 const n = b.length;
 for (let j = 0; j < n; j++) {
  for (let k = 0; k < j; k++) for (let i = j; i < n; i++) A[i][j] -= A[i][k] * A[j][k];
  if (!(A[j][j] > 1e-14)) return null;
  const root = Math.sqrt(A[j][j]);
  for (let i = j; i < n; i++) A[i][j] /= root;
 }
 const x = [...b];
 for (let i = 0; i < n; i++) { for (let k = 0; k < i; k++) x[i] -= A[i][k] * x[k]; x[i] /= A[i][i]; }
 for (let i = n - 1; i >= 0; i--) { for (let k = i + 1; k < n; k++) x[i] -= A[k][i] * x[k]; x[i] /= A[i][i]; }
 return x;
}

/**
 * `observations`: per joint, {ray, range} or null. `ray` is the unit direction from the camera through the
 * joint's place in the picture; `range` the measured distance to the skin along it in metres, or null.
 * `start`: {q, t, angles}, the palm's rotation (palm frame to camera) and position, and the joint angles.
 * `previous`: joint angles of the last frame, which the fit stays near where the camera says nothing.
 * Returns the fitted {q, t, angles, joints (camera frame), cost, seen, offPicture}.
 */
export function fitHand(shape, observations, start, {iterations = 8, previous = null} = {}) {
 const limits = shape.limits ??= angleLimits(shape);
 const sight = observations.map(seen => seen && [seen.ray[0] / seen.ray[2], seen.ray[1] / seen.ray[2]]);
 const everyBall = shape.skin.map((_, i) => i);
 const reach = AGREE / DISTANCE;

 const place = state => {
  const rotation = matrixFromQuaternion(state.q);
  return jointsInPalm(shape, state.angles).map(point => add(apply(rotation, point), state.t));
 };
 // The model's skin for these joints: ball centres, radii, and (centre squared - radius squared) for the ray test.
 const skin = joints => shape.skin.map(([a, b, f, radius]) => {
  const A = joints[a], B = joints[b];
  const x = A[0] + f * (B[0] - A[0]), y = A[1] + f * (B[1] - A[1]), z = A[2] + f * (B[2] - A[2]);
  return [x, y, z, x * x + y * y + z * z - radius * radius, radius];
 });
 // Distance along a line of sight to the first of the listed balls it meets.
 const firstSkin = (balls, ray, list) => {
  let first = Infinity;
  for (const index of list) {
   const ball = balls[index], along = ray[0] * ball[0] + ray[1] * ball[1] + ray[2] * ball[2];
   const inside = along * along - ball[3];
   if (inside >= 0) { const d = along - Math.sqrt(inside); if (d < first) first = d; }
  }
  return first;
 };
 // The balls close enough to each line of sight to matter while the fit moves only a hair (for the slopes).
 const nearby = joints => {
  const balls = skin(joints);
  return observations.map(seen => seen && seen.range !== null ? everyBall.filter(index => {
   const ball = balls[index], along = seen.ray[0] * ball[0] + seen.ray[1] * ball[1] + seen.ray[2] * ball[2];
   return ball[3] + ball[4] * ball[4] - along * along < (ball[4] + .012) ** 2;
  }) : null);
 };
 // Per joint: its sideways miss in the picture (m), how far the model's first skin on that line of sight is
 // beyond (+) or short of (-) the measured surface, and whether the joint is hidden behind the model's own skin.
 const misses = (joints, lists = null) => {
  const balls = skin(joints);
  return joints.map((joint, i) => {
   const seen = observations[i];
   if (!seen) return null;
   const side = [joint[0] - sight[i][0] * joint[2], joint[1] - sight[i][1] * joint[2]];
   const own = length(joint) - JOINT_RADIUS[i];
   let depth = null, hidden = false;
   if (seen.range !== null) {
    const first = firstSkin(balls, seen.ray, lists ? lists[i] : everyBall);
    const surface = Number.isFinite(first) ? first : own;
    depth = (surface - seen.range) / DISTANCE;
    hidden = own - surface > COVERED;
   }
   // A hidden joint's place in the picture is the detector's guess, so it counts half.
   return {side, depth, hidden, off: Math.hypot(side[0], side[1]) / PICTURE / (hidden ? 2 : 1)};
  });
 };
 const rules = state => {
  const list = [];
  state.angles.forEach((angle, i) => list.push(LIMIT * Math.max(0, limits[i][0] - angle, angle - limits[i][1])));
  for (let f = 0; f < 4; f++) {
   list.push(COUPLE * (state.angles[4 * f + 3] - .7 * state.angles[4 * f + 2]), SPREAD * state.angles[4 * f]);
  }
  if (previous) state.angles.forEach((angle, i) => list.push(CARRY * (angle - previous[i])));
  return list;
 };
 const cost = state => {
  let total = 0;
  for (const miss of misses(place(state))) {
   if (!miss) continue;
   total += softened(miss.off, FAR_OFF);
   if (miss.depth !== null) total += softened(miss.depth, reach);
  }
  for (const value of rules(state)) total += value * value;
  return total;
 };
 // The same cost as a list of weighted differences, with each term's weight frozen where the pass began.
 const differences = (state, weights, lists) => {
  const list = [];
  misses(place(state), lists).forEach((miss, i) => {
   if (!miss) return;
   list.push(weights[i].picture * miss.side[0], weights[i].picture * miss.side[1]);
   if (miss.depth !== null) list.push(weights[i].depth * miss.depth);
  });
  return list.concat(rules(state));
 };

 let state = {q: start.q, t: start.t, angles: [...start.angles]}, best = cost(state), damping = 1e-2;
 for (let pass = 0; pass < iterations; pass++) {
  const joints = place(state), lists = nearby(joints);
  const weights = misses(joints).map(miss => miss && {
   picture: trust(miss.off, FAR_OFF) / (miss.hidden ? 2 : 1) / PICTURE, depth: miss.depth === null ? 0 : trust(miss.depth, reach)});
  const base = differences(state, weights, lists);
  const slopes = [];
  for (let k = 0; k < SIZE; k++) {
   const step = new Array(SIZE).fill(0);
   step[k] = 1e-5;
   const nudged = differences(moved(state, step), weights, lists);
   slopes.push(nudged.map((value, i) => (value - base[i]) / 1e-5));
  }
  const normal = slopes.map(a => slopes.map(b => { let sum = 0; for (let i = 0; i < a.length; i++) sum += a[i] * b[i]; return sum; }));
  const gradient = slopes.map(a => { let sum = 0; for (let i = 0; i < a.length; i++) sum -= a[i] * base[i]; return sum; });
  let stepped = false;
  for (let attempt = 0; attempt < 5 && !stepped; attempt++) {
   const step = solve(normal.map((row, i) => row.map((value, j) => i === j ? value * (1 + damping) + 1e-9 : value)), gradient);
   const next = step && moved(state, step), value = next ? cost(next) : Infinity;
   if (value < best) {
    if (best - value < 1e-4 * best) pass = iterations;  // settled
    state = next; best = value; damping = Math.max(1e-5, damping * .3);
    stepped = true;
   } else {
    damping *= 6;
   }
  }
  if (!stepped) break;
 }
 const joints = place(state), found = misses(joints).filter(Boolean);
 return {...state, joints, cost: best,
  seen: found.filter(miss => miss.depth !== null && Math.abs(miss.depth) <= reach).length,
  offPicture: Math.sqrt(found.reduce((sum, miss) => sum + (miss.off * PICTURE * (miss.hidden ? 2 : 1)) ** 2, 0) / Math.max(1, found.length))};
}

// The 24 ways to turn a box onto itself: a coarse set of orientations to try when nothing is known.
const TURNS = (() => {
 const axes = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], list = [];
 for (const x of axes) for (const y of axes) {
  if (dot(x, y) !== 0) continue;
  const z = cross(x, y);
  list.push(quaternionFromMatrix([[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]]));
 }
 return list;
})();
const HALF_TURNS = [[1, 0, 0, 0], [0, 1, 0, 0]];  // about the palm's x (fingers reversed) and y (palm flipped)
const CONFIRM = 3;  // frames in a row a different explanation must win before the fit jumps to it

/**
 * Follows a hand from frame to frame. Each frame starts from the last fit. Every few frames, and whenever the
 * fit is poor or there is none, other starting orientations are tried too. A different explanation takes over
 * at once if the current one is poor; otherwise only after it has been clearly better several frames running,
 * so one odd frame cannot flip the hand over.
 */
export class HandFitter {
 constructor(shape) {
  Object.assign(this, {shape, state: null, time: -Infinity, frame: 0, rival: 0});
 }

 /** `centres`: joint centres lifted straight from the measurements (null where unmeasured), used as a starting guess. */
 update(observations, centres, side, time) {
  const measured = centres.filter(Boolean), count = observations.filter(Boolean).length;
  if (count < 8 || !measured.length) return null;
  const tracked = this.state && time - this.time < 400 ? this.state : null;
  const angles = tracked?.angles ?? openAngles(this.shape);
  const options = {previous: tracked?.angles ?? null};
  const followed = tracked && fitHand(this.shape, observations, tracked, options);
  const poor = !followed || followed.cost > POOR * count;
  let best = followed;
  if (poor || this.rival || this.frame++ % 6 === 0) {
   const starts = [];
   const direct = palmFrame(centres, side);
   if (direct) starts.push({q: quaternionFromMatrix(direct.rotation), t: direct.origin, angles});
   if (tracked) for (const turn of HALF_TURNS) starts.push({q: compose(tracked.q, turn), t: tracked.t, angles});
   if (poor) {
    // A quick look at every coarse orientation, then a proper fit from the two most promising.
    const middle = scale(measured.reduce(add), 1 / measured.length);
    const quick = TURNS.map(q => fitHand(this.shape, observations, {q, t: middle, angles: openAngles(this.shape)}, {iterations: 3}));
    quick.sort((a, b) => a.cost - b.cost);
    starts.push(...quick.slice(0, 2));
   }
   let other = null;
   for (const start of starts) {
    const fit = fitHand(this.shape, observations, start, {...options, iterations: poor ? 8 : 5});
    if (!other || fit.cost < other.cost) other = fit;
   }
   const better = other && (!followed || other.cost < .8 * followed.cost);
   this.rival = better && !poor ? this.rival + 1 : 0;
   if (better && (poor || this.rival >= CONFIRM)) { best = other; this.rival = 0; }
  }
  this.state = best;
  this.time = time;
  return best;
 }
}

/** Joint centres lifted straight from the measurements: the skin point pushed in by the joint's radius. */
export function liftedCentres(observations) {
 return observations.map((seen, i) => seen && seen.range !== null ? scale(seen.ray, seen.range + JOINT_RADIUS[i]) : null);
}
