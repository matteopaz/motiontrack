import {Quaternion, Vector3} from 'three';
import {palmIndices} from './hand-position.js';
import {openness} from './hand-pose.js';
import {palmOrientation} from './hand-orientation.js';
import {palmCenter, rayAtLandmark} from './stereo-geometry.js';
import {StereoHandEstimator} from './stereo-hand-estimator.js';

export const FRAME_MAX_AGE_MS = 180;
const DEPTH_BRIDGE_MS = 240;
const POSITION_RATE = 1.7;
const MAX_LEAD_MS = 10;
const FIST_OPENNESS = .15;

// Hand local +Y points along the fingers and +Z points out of the palm.
// In the sim, fingers point forward (+X) and the palm faces down (-Z).
export const palmDownRotation = Object.freeze(new Quaternion(Math.SQRT1_2, Math.SQRT1_2, 0, 0));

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
  this.gripOpen = true;
  this.enabled = false;
  this.started = false;
  this.targetPosition = new Vector3();
  this.targetRotation = new Quaternion();
  this.renderVelocity = new Vector3();
  this.springError = new Vector3();
  this.springStep = new Vector3();
  this.leadVector = new Vector3();
  this.cameraToWorkspace = new Quaternion();
  this.resetTracking();
 }

 resetTracking() {
  this.enabled = false;
  this.side = null;
  this.lastTime = -Infinity;
  this.renderVelocity.set(0, 0, 0);
  this.cameraToWorkspace.identity();
  this.position = new PoseChannel((a, b) => a.distanceTo(b), dt => .025 + POSITION_RATE * dt,
   (a, b) => a.clone().sub(b));
  this.rotation = new PoseChannel((a, b) => a.angleTo(b), dt => .115 + 3 * dt);
  this.depth = new StereoDepth();
  this.fusion = null;
  this.cameraRevision = null;
  this.gripCandidateAt = null;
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
  const openScore = openness(world);
  const hasPatches = Object.hasOwn(frame, 'patches') && camera?.focalPx > 0 &&
   camera.width > 0 && camera.height > 0 && ['xAxis', 'yAxis', 'zAxis'].every(key => finiteVector(camera[key], 3));
  if (hasPatches && (!this.fusion || camera.revision !== this.cameraRevision)) {
   this.fusion = new StereoHandEstimator();
   this.cameraRevision = camera.revision;
  }
  const fused = hasPatches && this.fusion.update(frame, image, world, this.side, orientation, openScore,
   time, this.rotation.latest?.value);
  if (fused) orientation = fused.wrist;
  if (orientation) this.rotation.push(orientation, time);
  const wantsToggle = openScore !== null && (this.gripOpen ? openScore <= FIST_OPENNESS : openScore >= .70);
  const clearRelease = !this.gripOpen && label.score >= .90 && openScore >= .92;
  if (!wantsToggle) {
   this.gripCandidateAt = null;
  } else if (clearRelease || (this.gripCandidateAt === previousTime && time - previousTime <= 120)) {
   this.gripOpen = !this.gripOpen;
   this.gripCandidateAt = null;
  } else {
   this.gripCandidateAt = time;
  }

  if (fused) {
   if (fused.position) this.position.push(fused.position, time, fused.source);
   return;
  }
  const raw = finiteVector(frame.position, 3) && frame.position[0] < 0 ? frame.position : null;
  const fromStereo = this.depth.update(raw ? -raw[0] : null, time);
  if (time - this.depth.acceptedAt > DEPTH_BRIDGE_MS) return;
  // Keep lateral control during a short dropout. Hand size and wrist
  // rotation cannot change the held range or pull the sim forward/back.
  const ray = raw ? new Vector3(...raw).divideScalar(-raw[0]) : palmRay(image, camera, width, height);
  if (ray) this.position.push(ray.multiplyScalar(this.depth.value), time, fromStereo ? 'stereo' : 'bridge');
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

 enable(now) {
  if (!this.ready(now)) return false;
  this.anchor = this.position.latest.value.clone();
  this.origin = this.renderPosition.clone();
  this.renderVelocity.set(0, 0, 0);
  this.position.coherent = false;
  if (!this.started) this.renderRotation.copy(this.rotation.latest.value).premultiply(this.cameraToWorkspace);
  this.enabled = this.started = true;
  return true;
 }

 canRecenter(now) {
  const position = this.positionAt(now);
  return position?.source === 'stereo' && position.time === this.rotation.recent(now)?.time;
 }

 recenter(now) {
  if (!this.canRecenter(now)) return false;
  this.anchor = this.position.latest.value.clone();
  // The captured hand pose defines both the workspace origin and axes.
  this.cameraToWorkspace.copy(this.rotation.latest.value).invert().premultiply(palmDownRotation).normalize();
  this.origin = this.center.clone();
  this.renderPosition.copy(this.center);
  this.renderVelocity.set(0, 0, 0);
  this.renderRotation.copy(palmDownRotation);
  this.position.coherent = this.rotation.coherent = false;
  return true;
 }

 target(output = new Vector3()) {
  return output.copy(this.position.latest.value).sub(this.anchor)
   .applyQuaternion(this.cameraToWorkspace).multiplyScalar(this.gain).add(this.origin);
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
  if (this.positionAt(now)) {
   const target = this.target(this.targetPosition)
    .add(this.position.lead(now, .14, .008 / this.gain, this.leadVector)
     .applyQuaternion(this.cameraToWorkspace).multiplyScalar(this.gain));
   const error = this.springError.subVectors(this.renderPosition, target);
   // Critically damped position spring. Small movements get more filtering,
   // while a deliberate reach moves the hand promptly without a snap.
   const moving = this.position.coherent && this.position.recent(now, 60) &&
    this.position.velocity.lengthSq() > .065 ** 2;
   const change = Math.min(1, Math.max(moving ? .75 : 0, (error.length() - .008) / .028));
   const tau = this.position.latest.source === 'bridge' ? .038 : .029 - .019 * change;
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
   const tau = .034 - .014 * Math.min(1, angle / .24);
   this.renderRotation.slerp(target, -Math.expm1(-dt / tau));
  }
 }
}
