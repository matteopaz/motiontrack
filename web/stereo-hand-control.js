import {Quaternion, Vector3} from 'three';
import {palmIndices} from './hand-position.js';
import {openness, pinchGap} from './hand-pose.js';
import {palmOrientation} from './hand-orientation.js';
import {palmCenter, rayAtLandmark} from './stereo-geometry.js';
import {StereoHandEstimator} from './stereo-hand-estimator.js';

export let FRAME_MAX_AGE_MS = 180;
// A slower hand source (the cam-teleop tracker test: a pose every 77 ms, 130 ms old on arrival) needs a longer limit.
export function setFrameMaxAge(ms) { FRAME_MAX_AGE_MS = ms; }
const DEPTH_BRIDGE_MS = 240;
const POSITION_RATE = 1.7;
const MAX_LEAD_MS = 10;
const FIST_OPENNESS = .15;
// Pose hold while the fingers move: finger speed that counts as moving (thumb-index gap, palm widths per second),
// frames of still fingers before the hold ends, and how much of the leftover offset survives each later frame.
const PINCH_HOLD = {rate: 1.5, still: 10, fade: .985};
const IDENTITY_TURN = Object.freeze(new Quaternion());
const CAMERA_AXIS = Object.freeze(new Vector3(-1, 0, 0));
// Hand gestures that close and open the gripper: the score to read, at or below which it closes, at or above
// which it opens again, and a score clear enough to open on a single frame.
const GRIP_GESTURES = {
 fist: {score: openness, close: FIST_OPENNESS, open: .70, clear: .92},
 // No hand gesture: the page sets gripOpen itself (a key). The hand cannot open or close the gripper.
 key: {score: () => null, close: -Infinity, open: Infinity, clear: Infinity},
 // A closed pinch is sticky, so it survives moving the hand: it opens only after the fingertips have read
 // clearly apart (open) for releaseMs without a break, and never while the hand moves faster than
 // releaseMaxSpeed (m/s), when blur spreads the fingertips.
 pinch: {score: pinchGap, close: .45, open: .76, clear: Infinity, releaseMs: 130, releaseMaxSpeed: .45},
};

// Hand local +Y points along the fingers and +Z points out of the palm.
// In the sim, fingers point forward (+X) and the palm faces down (-Z).
export const palmDownRotation = Object.freeze(new Quaternion(Math.SQRT1_2, Math.SQRT1_2, 0, 0));
// Calibration pose: hand upright with the palm square to the camera, which the
// tracker sees far better than a flat hand viewed edge-on. In the sim that is
// fingers up (+Z) with the palm facing forward (+X), toward a phone in front of the operator.
export const palmToCameraRotation = Object.freeze(new Quaternion(.5, .5, .5, .5));

const finiteVector = (values, size) => values?.length === size && values.every(Number.isFinite);

// Require a second observation for a discontinuity, without slowing ordinary motion.
class PoseChannel {
 constructor(distance, matches, delta) {
  this.distance = distance;
  this.matches = matches;
  this.delta = delta;
  this.latest = null;
  this.pending = null;
  this.velocity = null;
  this.coherent = false;
 }

 push(value, time, source) {
  const sample = {value, time, source};
  if (this.latest) {
   const dt = time - this.latest.time;
   if (dt <= 0) return false;
   if (dt < 300 && this.distance(value, this.latest.value) > this.matches(dt / 1000)) {
    const previous = this.pending;
    if (!previous || time - previous.time > 120 ||
        this.distance(value, previous.value) > this.matches((time - previous.time) / 1000)) {
     this.pending = sample;
     this.coherent = false;
     return false;
    }
   }
   // Extrapolate only after two consecutive movements agree. A lost depth
   // measurement, direction reversal, or confirmed jump clears the velocity.
   const velocity = this.delta && !this.pending && dt >= 8 && dt <= 55 &&
    source === this.latest.source && source !== 'bridge'
    ? this.delta(value, this.latest.value).multiplyScalar(1000 / dt) : null;
   const speed = velocity?.length() ?? 0;
   const lastSpeed = this.velocity?.length() ?? 0;
   this.coherent = speed > 0 && lastSpeed > 0 && speed > .45 * lastSpeed && speed < 2.2 * lastSpeed
    && velocity.dot(this.velocity) > .88 * speed * lastSpeed;
   this.velocity = velocity;
  }
  this.pending = null;
  this.latest = sample;
  return true;
 }

 recent(now, maxAge = FRAME_MAX_AGE_MS) {
  return this.latest && now - this.latest.time <= maxAge ? this.latest : null;
 }

 lead(now, minSpeed, maxStep, output) {
  output.set(0, 0, 0);
  if (this.coherent && this.recent(now, 60) && this.velocity.lengthSq() >= minSpeed ** 2) {
   const seconds = Math.max(0, Math.min(MAX_LEAD_MS, now - this.latest.time + 7)) / 1000;
   output.copy(this.velocity).multiplyScalar(seconds).clampLength(0, maxStep);
  }
  return output;
 }
}

function palmRay(image, camera, width, height) {
 const {focalPx, cx, cy, xAxis, yAxis, zAxis} = camera ?? {};
 if (!(focalPx > 0 && width > 0 && height > 0) || ![cx, cy].every(Number.isFinite) ||
     ![xAxis, yAxis, zAxis].every(axis => finiteVector(axis, 3))) return null;
 const [x, y, z] = rayAtLandmark({...camera, width, height}, palmCenter(image));
 return z > 0 ? new Vector3(-1, x / z, -y / z) : null;
}

class StereoDepth {
 value = null;
 acceptedAt = -Infinity;
 previous = null;
 recovering = true;

 update(measured, time) {
  if (measured === null) {
   this.previous = null;
   this.recovering = true;
   return false;
  }
  if (this.value === null) this.value = measured;
  const error = measured - this.value;
  const previous = this.previous;
  const dt = Math.min(.033, (time - this.acceptedAt) / 1000);
  this.recovering ||= time - this.acceptedAt > 55;
  this.previous = {measured, time, error};
  // A large, isolated disparity change is often a background match.
  const consistent = previous && time - previous.time <= 80
   && Math.sign(error) === Math.sign(previous.error) && Math.abs(measured - previous.measured) < .025;
  if (Math.abs(error) > .035 && !consistent) return false;
  const fast = consistent && Math.abs(error) > .012;
  const tau = this.recovering ? .085 : fast ? .022 : .090;
  const limit = (this.recovering ? .38 : 1.5) * dt;
  const step = error * -Math.expm1(-dt / tau);
  this.value += Math.max(-limit, Math.min(limit, step));
  this.acceptedAt = time;
  if (Math.abs(error) < .008 && previous && time - previous.time <= 55) this.recovering = false;
  return true;
 }
}

export class StereoHandControl {
 constructor(center, gain = 1) {
  this.center = center.clone();
  this.renderPosition = center.clone();
  this.renderRotation = new Quaternion();
  this.gain = gain;
  // Extra gain per workspace axis (forward, left, up) and the camera-to-workspace rotation, both from the
  // motion calibration (motion-calibration.js). The rotation survives a tracking reset.
  this.axisGain = new Vector3(1, 1, 1);
  this.axisGainBack = new Vector3(1, 1, 1);  // for motion toward -x, -y, -z
  // The hand's rest point in the camera frame. When set, the mapping is absolute: the hand at rest is the
  // arm at `center` (its start pose) and each calibrated extreme is the arm's extreme.
  this.restPoint = null;
  this.originOffset = new Vector3();  // where the rest point lands, relative to `center`
  // Filtering (all off or neutral by default; the pages turn them on):
  this.smoothing = 1;      // multiplies the time constants of the position and rotation filters
  this.rotationSmoothing = null;  // if set, used for the rotation filter instead of `smoothing`
  this.maxSpeed = null;    // m/s cap on how fast the output position may move ...
  this.easeSpeed = null;   // ... and for half a second after tracking returns from a gap
  this.maxTurn = null;     // rad/s, same for the output rotation
  this.easeTurn = null;
  this.lastTrackedAt = -Infinity;
  this.reacquiredAt = -Infinity;
  // The hand tracker reports the hand's orientation relative to the line of sight to it, not to the
  // camera's axis. true: turn it by the angle between the two, so a hand that moves toward the edge of the
  // picture without turning is not seen as turning.
  this.rayCompensation = false;
  // true: keep the reported pose still while the fingers open or close (see holdThroughPinch).
  this.pinchHold = false;
  this.poseBias = new Vector3();
  this.turnBias = new Quaternion();
  this.turnScratch = new Quaternion();
  this.holding = null;
  this.stillFrames = 0;
  this.lastGap = null;
  this.calibration = null;
  // Keep moving across the picture on the last measured depth for this long after stereo depth is lost
  // (null: the estimator's short default).
  this.depthHoldMs = null;
  this.gripOpen = true;
  this.enabled = false;
  this.started = false;
  this.targetPosition = new Vector3();
  this.targetRotation = new Quaternion();
  this.renderVelocity = new Vector3();
  this.springError = new Vector3();
  this.springStep = new Vector3();
  this.leadVector = new Vector3();
  this.scaleVector = new Vector3();
  this.beforePosition = new Vector3();
  this.beforeRotation = new Quaternion();
  this.cameraToWorkspace = new Quaternion();
  // The hand pose the operator holds for recenter().
  this.reference = palmToCameraRotation;
  // 'fist' (close the whole hand) or 'pinch' (thumb tip to index fingertip).
  this.gripGesture = 'fist';
  this.resetTracking();
 }

 resetTracking() {
  this.enabled = false;
  this.side = null;
  this.lastTime = -Infinity;
  this.renderVelocity.set(0, 0, 0);
  if (this.calibration) this.cameraToWorkspace.copy(this.calibration);
  else this.cameraToWorkspace.identity();
  this.position = new PoseChannel((a, b) => a.distanceTo(b), dt => .025 + POSITION_RATE * dt,
   (a, b) => a.clone().sub(b));
  this.rotation = new PoseChannel((a, b) => a.angleTo(b), dt => .115 + 3 * dt);
  this.depth = new StereoDepth();
  this.fusion = null;
  this.cameraRevision = null;
  this.gripCandidateAt = null;
  this.releaseSince = null;
  this.holding = null;
  this.lastGap = null;
  this.stillFrames = 0;
  this.poseBias?.set(0, 0, 0);
  this.turnBias?.identity();
 }

 ingest(frame, time) {
  if (!Number.isFinite(time) || time <= this.lastTime) return;
  const previousTime = this.lastTime;
  this.lastTime = time;
  this.position.coherent = this.rotation.coherent = false;
  const {trackingResult, camera, width, height} = frame;
  const image = trackingResult?.landmarks?.[0];
  const world = trackingResult?.world?.[0];
  const label = trackingResult?.handedness?.[0]?.[0];
  if (!image || !world || !['Left', 'Right'].includes(label?.categoryName) || label.score < .64 ||
      palmIndices.some(i => !image[i] || ![image[i].x, image[i].y].every(v =>
       Number.isFinite(v) && v >= -.025 && v <= 1.025))) {
   this.gripCandidateAt = null;
   return;
  }
  if (this.side && label.categoryName !== this.side) {
   this.gripCandidateAt = null;
   if (this.enabled || this.rotation.recent(time, 300)) return;
   this.resetTracking();
   this.lastTime = time;
  }
  this.side = label.categoryName;
  let orientation = palmOrientation(world, this.side, {averageKnuckles: true});
  if (orientation && this.rayCompensation && camera?.focalPx > 0) {
   // Pose frame: x toward the camera, y to the picture's right, z up. The camera's axis is -x.
   const [x, y, z] = rayAtLandmark({...camera, width, height}, palmCenter(image));
   if (z > 0) {
    orientation = orientation.clone().premultiply(
     new Quaternion().setFromUnitVectors(CAMERA_AXIS, new Vector3(-z, x, -y).normalize()));
   }
  }
  const openScore = openness(world);
  const hasPatches = Object.hasOwn(frame, 'patches') && camera?.focalPx > 0 &&
   camera.width > 0 && camera.height > 0 && ['xAxis', 'yAxis', 'zAxis'].every(key => finiteVector(camera[key], 3));
  if (hasPatches && (!this.fusion || camera.revision !== this.cameraRevision)) {
   this.fusion = new StereoHandEstimator();
   if (this.depthHoldMs) this.fusion.holdMs = Math.max(this.fusion.holdMs, this.depthHoldMs);
   this.cameraRevision = camera.revision;
  }
  const fused = hasPatches && this.fusion.update(frame, image, world, this.side, orientation, openScore,
   time, this.rotation.latest?.value);
  if (fused) orientation = fused.wrist;
  const gesture = GRIP_GESTURES[this.gripGesture];
  // A pinch is only read while the thumb tip and index fingertip are inside the picture and the tracker is
  // sure of the hand. Otherwise the tracker is guessing where they are, and the gripper keeps its last state.
  const tipsSeen = [4, 8].every(i => image[i] && [image[i].x, image[i].y].every(v => v >= .02 && v <= .98));
  const gripScore = this.gripGesture === 'fist' ? openScore
   : tipsSeen && label.score >= .8 ? gesture.score(world) : null;
  const gripWasOpen = this.gripOpen;
  const wantsToggle = gripScore !== null && (this.gripOpen ? gripScore <= gesture.close : gripScore >= gesture.open);
  const clearRelease = !this.gripOpen && label.score >= .90 && gripScore >= gesture.clear;
  if (!this.gripOpen && gesture.releaseMs) {
   const moving = (this.position.velocity?.length() ?? 0) > gesture.releaseMaxSpeed;
   if (!wantsToggle || moving) this.releaseSince = null;
   else if ((this.releaseSince ??= time) <= time - gesture.releaseMs) {
    this.gripOpen = true;
    this.releaseSince = null;
   }
   this.gripCandidateAt = null;
  } else if (!wantsToggle) {
   this.gripCandidateAt = null;
  } else if (clearRelease || (this.gripCandidateAt === previousTime && time - previousTime <= 120)) {
   this.gripOpen = !this.gripOpen;
   this.gripCandidateAt = null;
  } else {
   this.gripCandidateAt = time;
  }
  const fingersMoving = this.fingersMoving(gripScore, time, this.gripOpen !== gripWasOpen);
  if (orientation) {
   orientation = this.holdThroughPinch(null, orientation.clone(), fingersMoving, false).orientation;
   this.rotation.push(orientation, time);
  }

  if (fused) {
   if (fused.position) {
    this.position.push(this.holdThroughPinch(fused.position, null, fingersMoving, true).position, time, fused.source);
   }
   return;
  }
  const raw = finiteVector(frame.position, 3) && frame.position[0] < 0 ? frame.position : null;
  const fromStereo = this.depth.update(raw ? -raw[0] : null, time);
  if (time - this.depth.acceptedAt > DEPTH_BRIDGE_MS) return;
  // Keep lateral control during a short dropout. Hand size and wrist
  // rotation cannot change the held range or pull the sim forward/back.
  const ray = raw ? new Vector3(...raw).divideScalar(-raw[0]) : palmRay(image, camera, width, height);
  if (ray) {
   this.position.push(this.holdThroughPinch(ray.multiplyScalar(this.depth.value), null, fingersMoving, true).position,
    time, fromStereo ? 'stereo' : 'bridge');
  }
 }

 // Are the fingers opening or closing right now? True while the thumb-index gap changes faster than
 // PINCH_HOLD.rate (palm widths per second), and on the frame the grip state switches.
 fingersMoving(gap, time, toggled) {
  if (!this.pinchHold) return false;
  let moving = toggled;
  if (gap !== null) {
   const last = this.lastGap;
   if (last && time > last.time && time - last.time < 200) {
    moving ||= Math.abs(gap - last.value) / ((time - last.time) / 1000) > PINCH_HOLD.rate;
   }
   this.lastGap = {value: gap, time};
  }
  return moving;
 }

 // Hold the hand's pose still while the fingers open or close (after OAT, Chen et al., ICRA 2026: closing the
 // fingers shifts where a camera hand tracker puts the wrist and how it reads the palm's tilt, so without this
 // the arm lifts and turns exactly when it should stay put to grasp or release). When the fingers start moving,
 // the pose just before is remembered and an offset is kept so the reported pose stays there; the offset stops
 // being updated only after PINCH_HOLD.still frames without finger motion, and then fades out slowly so the
 // calibrated mapping is not shifted for good. `advance` is true once per frame (on the position call).
 holdThroughPinch(position, orientation, moving, advance) {
  if (!this.pinchHold) return {position, orientation};
  if (advance) {
   if (moving) {
    this.stillFrames = 0;
    this.holding ??= {p: this.position.latest?.value.clone() ?? null, q: this.rotation.latest?.value.clone() ?? null};
   } else if (this.holding && ++this.stillFrames >= PINCH_HOLD.still) {
    this.holding = null;
   }
   if (!this.holding) this.poseBias.multiplyScalar(PINCH_HOLD.fade);
  } else if (moving && !this.holding) {
   this.holding = {p: this.position.latest?.value.clone() ?? null, q: this.rotation.latest?.value.clone() ?? null};
   this.stillFrames = 0;
  }
  if (position) {
   if (this.holding?.p) this.poseBias.copy(this.holding.p).sub(position);
   position.add(this.poseBias);
  }
  if (orientation) {
   if (this.holding?.q) this.turnBias.copy(this.holding.q).multiply(this.turnScratch.copy(orientation).invert());
   else this.turnBias.slerp(IDENTITY_TURN, 1 - PINCH_HOLD.fade);
   orientation.premultiply(this.turnBias);
  }
  return {position, orientation};
 }

 positionAt(now) {
  const rangeAvailable = this.fusion ? this.fusion.available(now)
   : now - this.depth.acceptedAt <= DEPTH_BRIDGE_MS;
  if (!rangeAvailable) return null;
  return this.position.recent(now);
 }

 ready(now) {
  return Boolean(this.positionAt(now) && this.rotation.recent(now));
 }

 // The gain for each axis of a workspace displacement: one value going forward / left / up, another going back.
 axisScale(displacement) {
  return this.scaleVector.set(
   displacement.x < 0 ? this.axisGainBack.x : this.axisGain.x,
   displacement.y < 0 ? this.axisGainBack.y : this.axisGain.y,
   displacement.z < 0 ? this.axisGainBack.z : this.axisGain.z);
 }

 enable(now) {
  if (!this.ready(now)) return false;
  if (this.restPoint) {
   // Absolute: the calibrated rest point is the arm's start pose.
   this.anchor = this.restPoint.clone();
   this.origin = this.center.clone().add(this.originOffset);
  } else {
   this.anchor = this.position.latest.value.clone();
   this.origin = this.renderPosition.clone();
  }
  this.renderVelocity.set(0, 0, 0);
  this.position.coherent = false;
  if (!this.started) this.renderRotation.copy(this.rotation.latest.value).premultiply(this.cameraToWorkspace);
  this.enabled = this.started = true;
  return true;
 }

 // Use a camera-to-workspace rotation and per-axis gains measured by the motion calibration.
 calibrate(rotation, axisGain, axisGainBack = axisGain, rest = null, originOffset = null) {
  this.calibration = rotation.clone();
  this.cameraToWorkspace.copy(rotation);
  this.axisGain.copy(axisGain);
  this.axisGainBack.copy(axisGainBack);
  this.restPoint = rest?.clone() ?? null;
  this.originOffset.copy(originOffset ?? this.originOffset.set(0, 0, 0));
  this.enabled = false;
  this.anchor = null;
  this.position.coherent = this.rotation.coherent = false;
 }

 canRecenter(now) {
  const position = this.positionAt(now);
  return position?.source === 'stereo' && position.time === this.rotation.recent(now)?.time;
 }

 recenter(now) {
  if (!this.canRecenter(now)) return false;
  this.anchor = this.position.latest.value.clone();
  // The captured hand pose defines both the workspace origin and axes.
  this.cameraToWorkspace.copy(this.rotation.latest.value).invert().premultiply(this.reference).normalize();
  this.origin = this.center.clone();
  this.renderPosition.copy(this.center);
  this.renderVelocity.set(0, 0, 0);
  this.renderRotation.copy(this.reference);
  this.position.coherent = this.rotation.coherent = false;
  return true;
 }

 target(output = new Vector3()) {
  return output.copy(this.position.latest.value).sub(this.anchor)
   .applyQuaternion(this.cameraToWorkspace).multiply(this.axisScale(output)).multiplyScalar(this.gain).add(this.origin);
 }

 setGain(gain, now) {
  if (this.enabled && this.anchor) {
   this.origin = this.positionAt(now) ? this.target() : this.renderPosition.clone();
   this.anchor.copy(this.position.latest.value);
   this.position.coherent = false;
  }
  this.gain = gain;
 }

 render(now, dt) {
  if (!this.enabled) return;
  const tracked = Boolean(this.positionAt(now));
  if (tracked && now - this.lastTrackedAt > 150) this.reacquiredAt = now;
  if (tracked) this.lastTrackedAt = now;
  const easing = now - this.reacquiredAt < 500;
  this.beforePosition.copy(this.renderPosition);
  this.beforeRotation.copy(this.renderRotation);
  if (tracked) {
   const target = this.target(this.targetPosition)
    .add(this.position.lead(now, .14, .008 / this.gain, this.leadVector)
     .applyQuaternion(this.cameraToWorkspace).multiply(this.axisGain).multiplyScalar(this.gain));
   const error = this.springError.subVectors(this.renderPosition, target);
   // Critically damped position spring. Small movements get more filtering,
   // while a deliberate reach moves the hand promptly without a snap.
   const moving = this.position.coherent && this.position.recent(now, 60) &&
    this.position.velocity.lengthSq() > .065 ** 2;
   const change = Math.min(1, Math.max(moving ? .75 : 0, (error.length() - .008) / .028));
   const tau = this.smoothing * (this.position.latest.source === 'bridge' ? .038 : .029 - .019 * change);
   const decay = Math.exp(-dt / tau);
   const step = this.springStep.copy(this.renderVelocity).addScaledVector(error, 1 / tau).multiplyScalar(dt);
   this.renderPosition.copy(target).add(error.add(step).multiplyScalar(decay));
   this.renderVelocity.addScaledVector(step, -1 / tau).multiplyScalar(decay);
  } else {
   this.renderVelocity.set(0, 0, 0);
  }
  if (this.rotation.recent(now)) {
   const target = this.targetRotation.copy(this.rotation.latest.value).premultiply(this.cameraToWorkspace);
   const angle = target.angleTo(this.renderRotation);
   const tau = (this.rotationSmoothing ?? this.smoothing) * (.034 - .014 * Math.min(1, angle / .24));
   this.renderRotation.slerp(target, -Math.expm1(-dt / tau));
  }
  // Speed caps: a jump in the tracked pose (most often when the hand is found again after a gap) becomes a
  // quick glide instead.
  const speed = easing ? this.easeSpeed ?? this.maxSpeed : this.maxSpeed;
  if (speed) {
   const moved = this.springStep.subVectors(this.renderPosition, this.beforePosition);
   const length = moved.length(), limit = speed * dt;
   if (length > limit) {
    this.renderPosition.copy(this.beforePosition).addScaledVector(moved, limit / length);
    this.renderVelocity.multiplyScalar(limit / length);
   }
  }
  const turn = easing ? this.easeTurn ?? this.maxTurn : this.maxTurn;
  if (turn && this.beforeRotation.angleTo(this.renderRotation) > turn * dt) {
   this.targetRotation.copy(this.renderRotation);
   this.renderRotation.copy(this.beforeRotation).rotateTowards(this.targetRotation, turn * dt);
  }
 }
}
