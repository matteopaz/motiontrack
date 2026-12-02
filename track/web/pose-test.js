// The pose test: what the operator is asked to do, what each pose should read as, and how a run is scored.
// The wanted ranges are loose on purpose: a person holding "about 45 degrees" by feel is easily 15 degrees off.

const near = (centre, margin = 25) => ({min: centre - margin, max: centre + margin});

/**
 * The poses in order. `show` is the pose drawn as a guide (roll, pitch, yaw in degrees, and the fingers);
 * `want` gives the range each angle should read in (roll may be 'flipped': near +-180).
 */
export function POSES(side) {
 const thumbUp = side === 'Left' ? -1 : 1;  // rolling the thumb upward is positive roll for a right hand
 const level = {roll: near(0), pitch: near(0)};
 const pose = (say, roll, pitch, yaw, want, fingers = 'open') => ({say, show: {roll, pitch, yaw, fingers}, want});
 return [
  pose('Flat hand, palm facing the desk, fingers pointing straight away from you.', 0, 0, 0, {...level, yaw: near(0)}),
  pose('Same flat hand, palm down. Swing it so your fingers point 45° to your left.', 0, 0, 45, {...level, yaw: {min: 20, max: 80}}),
  pose('Palm down. Swing it so your fingers point 45° to your right.', 0, 0, -45, {...level, yaw: {min: -80, max: -20}}),
  pose('Fingers pointing away from you again. Tip your hand so the fingertips point 45° down, toward the desk.', 0, 45, 0, {roll: near(0), pitch: {min: 20, max: 70}}),
  pose('Fingers pointing straight down at the desk, back of your hand facing away from you.', 0, 90, 0, {pitch: {min: 60, max: 91}}),
  pose('Fingertips pointing 45° up, toward the ceiling in front of you. Palm still on the underside.', 0, -45, 0, {roll: near(0), pitch: {min: -70, max: -20}}),
  pose('Flat and level again, fingers away from you. Roll your hand 45° so the thumb side lifts.', 45 * thumbUp, 0, 0, {roll: near(45 * thumbUp), pitch: near(0)}),
  pose('Open hand on its edge: thumb on top, little finger at the bottom, fingers still pointing away from you.', 90 * thumbUp, 0, 0, {roll: near(90 * thumbUp), pitch: near(0, 30)}),
  pose('Palm facing the ceiling, fingers pointing away from you.', 180, 0, 0, {roll: 'flipped', pitch: near(0, 30)}),
  pose('Make a fist, back of the hand facing the ceiling, knuckles pointing away from you.', 0, 0, 0, {...level}, 'fist'),
  pose('Open hand, palm down. Touch your thumb tip and index fingertip together and hold them there.', 0, 0, 0, {...level, closed: true}, 'pinch'),
  pose('Palm down. Spread your thumb and index finger wide apart.', 0, 0, 0, {...level, closed: false}),
 ];
}

// Middle of a set of angles in degrees that may wrap around +-180.
function middle(values) {
 const radians = Math.PI / 180;
 const x = values.reduce((sum, v) => sum + Math.cos(v * radians), 0), y = values.reduce((sum, v) => sum + Math.sin(v * radians), 0);
 const centre = Math.atan2(y, x) / radians;
 const offsets = values.map(v => ((v - centre + 540) % 360) - 180).sort((a, b) => a - b);
 return centre + offsets[offsets.length >> 1];
}

/** Score one pose from the frames measured while it was held. */
export function scorePose(pose, held) {
 const tracked = held.filter(frame => frame.tracked);
 const result = {say: pose.say, frames: held.length, tracked: held.length ? Math.round(100 * tracked.length / held.length) : 0, ok: {}};
 for (const axis of ['roll', 'pitch', 'yaw']) {
  result[axis] = tracked.length ? Math.round(middle(tracked.map(frame => frame.raw[axis]))) : null;
  const want = pose.want[axis];
  result.ok[axis] = !want || (result[axis] !== null &&
   (want === 'flipped' ? Math.abs(result[axis]) > 145 : result[axis] >= want.min && result[axis] <= want.max));
 }
 const closedShare = held.length ? held.filter(frame => frame.closed).length / held.length : null;
 result.closed = pose.want.closed === undefined ? null : closedShare > .5;
 result.ok.closed = pose.want.closed === undefined || result.closed === pose.want.closed;
 // Steadiness while holding: the widest the unsmoothed readings strayed from their middle.
 const spread = axis => tracked.length > 2 ? +Math.max(...tracked.map(frame => Math.abs(((frame.raw[axis] - result[axis] + 540) % 360) - 180))).toFixed(1) : null;
 result.wobble = {roll: spread('roll'), pitch: spread('pitch'), yaw: spread('yaw')};
 result.pass = result.tracked >= 80 && Object.values(result.ok).every(Boolean);
 return result;
}

/** Score a run: every pose from its held frames, plus the middle camera-to-page delay. */
export function summarize(poses, frames, setup = {}) {
 const results = poses.map((pose, step) => scorePose(pose, frames.filter(frame => frame.step === step && frame.phase === 'hold')));
 const delays = frames.map(frame => frame.delay).filter(Number.isFinite).sort((a, b) => a - b);
 return {setup, frames: frames.length, passed: results.filter(result => result.pass).length,
  delayMs: delays.length ? delays[delays.length >> 1] : null, poses: results};
}
