import {Quaternion, Vector3} from 'three';
import {fitHandPosition} from './hand-position.js';
import {palmOrientation} from './hand-orientation.js';
import {PALM_JOINTS, palmCenter, rayAtLandmark} from './stereo-geometry.js';

const NOMINAL_PALM_RADIUS = .043;
const HOLD_MS = 240;
const MONO_MS = 420;
const MONO_TRAVEL = .10;
const PROXIMAL_JOINTS = [6, 10, 14, 18];
const IDENTITY = new Quaternion();
const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
const validDepth = depth => Number.isFinite(depth) && depth >= .1 && depth <= 1.5;

function consensus(samples, minimum) {
 const valid = samples.filter(sample => validDepth(sample.depth)).sort((a, b) => a.depth - b.depth);
 let best = [], bestCost = Infinity;
 for (const {depth} of valid) {
  const tolerance = .009 + .024 * depth;
  const inliers = valid.filter(sample => Math.abs(sample.depth - depth) <= tolerance);
  const cost = inliers.reduce((sum, sample) => sum + Math.abs(sample.depth - depth), 0);
  if (inliers.length > best.length || (inliers.length === best.length && cost < bestCost)) {
   best = inliers;
   bestCost = cost;
  }
 }
 if (best.length < minimum || best.length < valid.length * .6) return null;
 const middle = best[Math.floor(best.length / 2)].depth;
 const core = best.filter(sample => Math.abs(sample.depth - middle) <= .008 + .019 * middle);
 if (core.length < minimum) return null;
 const depth = core.reduce((sum, sample) => sum + sample.depth, 0) / core.length;
 return {depth, inliers: core, spread: core.at(-1).depth - core[0].depth};
}

function measuredSlant(samples) {
 const valid = samples.filter(sample => validDepth(sample.depth));
 const slopes = [];
 for (let i = 0; i < valid.length; i++) for (let j = i + 1; j < valid.length; j++) {
  const dz = valid[i].offset - valid[j].offset;
  if (Math.abs(dz) >= .012) slopes.push((valid[i].depth - valid[j].depth) / dz);
 }
 if (slopes.length < 3) return null;
 slopes.sort((a, b) => a - b);
 return clamp(slopes[Math.floor(slopes.length / 2)], 0, 1.2);
}

function stereoCenter(patches, world, fit, scale) {
 if (!patches) return null;
 // The patches span a slanted palm. Shift each depth to the wrist/knuckle
 // centroid before voting, so a change of supporting patch can't move it.
 const offset = index => fit && Number.isFinite(world[index]?.z)
  ? (world[index].z - fit.centerZ) * fit.scale * scale : 0;
 const palm = PALM_JOINTS.map((index, i) => ({depth: patches.palm?.[i], offset: offset(index)}));
 const interior = [0, .4 * offset(5), .4 * offset(17)]
  .map((offset, i) => ({depth: patches.interior?.[i], offset}));
 const samples = [...palm, ...interior];
 // Require the observed disparities to support the skeleton's slant.
 // A flat or poorly supported set keeps the depth correction small.
 const slant = measuredSlant(samples) ?? .35;
 const primary = consensus(samples.map(sample => ({depth: validDepth(sample.depth)
  ? sample.depth - slant * sample.offset : NaN})), 3);
 if (primary) return primary;
 const proximal = PROXIMAL_JOINTS.map((index, i) => ({
  depth: (patches.proximal?.[i] ?? NaN) - slant * offset(index),
 }));
 const fallback = consensus(proximal, 3);
 return fallback && {...fallback, fallback: true};
}

function stereoWrist(stereo, patches, camera, image, world, fit, scale, side) {
 if (!fit || !patches?.palm?.every(validDepth) || patches.palm.length !== PALM_JOINTS.length) return null;
 const center = patches.palm.reduce((sum, depth) => sum + depth, 0) / PALM_JOINTS.length;
 if (Math.abs(center - stereo.depth) > .022) return null;
 const points = [];
 for (const [i, index] of PALM_JOINTS.entries()) {
  const [x, y, z] = rayAtLandmark(camera, image[index]);
  if (!(z > 0)) return null;
  const depth = patches.palm[i];
  points[index] = new Vector3(depth * x / z, depth * y / z, depth);
 }
 // Stereo has poor angular leverage when finger spacing is small relative
 // to depth noise. Only use the rotation when the measured palm is rigid.
 let sumSquared = 0;
 let count = 0;
 for (const [i, a] of PALM_JOINTS.entries()) for (const b of PALM_JOINTS.slice(i + 1)) {
  const expected = fit.scale * scale * Math.hypot(
   world[a].x - world[b].x, world[a].y - world[b].y, world[a].z - world[b].z,
  );
  sumSquared += (points[a].distanceTo(points[b]) - expected) ** 2;
  count++;
 }
 const error = Math.sqrt(sumSquared / count);
 const disparity = camera.baselineMeters * camera.focalPx / stereo.depth;
 if (!(disparity > 5) || error > .012) return null;
 const rotation = palmOrientation(points, side, {averageKnuckles: true});
 return rotation && {rotation, weight: clamp((disparity - 5) / 14, 0, .55) * (1 - error / .012)};
}

export class StereoHandEstimator {
 scale = 1;
 ratios = [];
 calibrated = false;
 depth = null;
 lastStereoAt = -Infinity;
 lastStereoDepth = null;
 lastStereoSample = null;
 lastTime = -Infinity;
 previousMono = null;
 pending = null;
 source = 'bridge';
 // How long the last measured depth is kept (the hand still moves across the picture) after stereo is lost.
 holdMs = HOLD_MS;
 wristCorrection = new Quaternion();
 lastWristStereoAt = -Infinity;

 available(now, source = this.source) {
  return now - this.lastStereoAt <= (source === 'mono' ? MONO_MS : this.holdMs);
 }

 update({camera, patches}, image, world, side, wrist, openness, time, previousWrist) {
  const estimate = fitHandPosition(image, world, camera.width / camera.height, NOMINAL_PALM_RADIUS, camera);
  const fit = estimate?.alignment >= .93 && estimate.radius >= .015 ? estimate : null;
  const stereo = stereoCenter(patches, world, fit, this.scale);
  const strong = stereo && !stereo.fallback && stereo.inliers.length >= 4 && stereo.spread < .028;
  const dt = (time - this.lastTime) / 1000;
  const prediction = this.predictDepth(estimate, fit, wrist, openness, strong ? stereo.depth : null, dt);
  const residual = stereo && prediction !== null ? stereo.depth - prediction : 0;
  const continuous = Math.abs(residual) <= .025 + .025 * (stereo?.depth ?? 0);
  const confirmed = stereo && !stereo.fallback && this.pending && time - this.pending.time <= 90
   && Math.abs(stereo.depth - this.pending.depth) < .022;
  const trusted = stereo && (continuous || confirmed) && (this.depth !== null || !stereo.fallback);
  let source = 'bridge';
  if (trusted) {
   const previous = this.lastStereoSample;
   const moving = this.previousMono?.moving || (strong && previous && time - previous.time <= 65 &&
    Math.abs(residual) > .009 && Math.sign(residual) * (previous.depth - prediction) > .006);
   const quick = strong && (confirmed || moving) && Math.abs(residual) > .018;
   const tau = stereo.fallback ? .120 : quick ? .025 : moving ? .045 : .110;
   const alpha = -Math.expm1(-Math.min(.050, dt) / tau);
   const correction = moving || confirmed ? residual : Math.sign(residual) * Math.max(0, Math.abs(residual) - .0015);
   this.depth = prediction === null ? stereo.depth : prediction + clamp(correction * alpha, -.034, .034);
   this.lastStereoAt = time;
   this.lastStereoDepth = this.depth;
   this.lastStereoSample = {time, depth: stereo.depth};
   this.pending = null;
   source = 'stereo';
   if (strong && fit?.alignment >= .945 && continuous) this.calibrate(stereo.depth / -fit.p[0], dt);
  } else {
   this.pending = stereo && {depth: stereo.depth, time};
   if (prediction !== null && this.available(time, 'mono') && this.previousMono?.usable) {
    this.depth = clamp(prediction, this.lastStereoDepth - MONO_TRAVEL, this.lastStereoDepth + MONO_TRAVEL);
    source = 'mono';
   }
  }
  this.lastTime = time;
  this.source = source;

  const stereoPose = trusted && strong && this.calibrated
   ? stereoWrist(stereo, patches, camera, image, world, fit, this.scale, side) : null;
  if (wrist) this.correctWrist(wrist, stereoPose, previousWrist, time, dt);
  let position = null;
  if (this.depth !== null && this.available(time)) {
   if (fit) {
    const {meanRay, meanOffset} = fit;
    position = new Vector3(-this.depth, meanRay.x * this.depth - meanOffset.x * this.scale,
     -meanRay.y * this.depth + meanOffset.y * this.scale);
   } else {
    const [x, y, z] = rayAtLandmark(camera, palmCenter(image));
    if (z > 0) position = new Vector3(-this.depth, x * this.depth / z, -y * this.depth / z);
   }
  }
  return {position, source, wrist};
 }

 predictDepth(estimate, fit, wrist, openness, stereoDepth, dt) {
  const previous = this.previousMono;
  const range = fit && this.calibrated ? -fit.p[0] : null;
  const angularRadius = estimate?.alignment >= .90 ? estimate.angularRadius : null;
  const imageAspect = estimate?.imageAspect;
  const stableShape = imageAspect > 0 && Math.abs(imageAspect / previous?.imageAspect - 1) < .045;
  const turn = wrist && previous?.wrist ? wrist.angleTo(previous.wrist) : Infinity;
  const shapeDelta = range !== null && previous?.range != null && turn < .13
   ? (range - previous.range) * this.scale : null;
  const sizeDelta = stableShape && this.depth !== null && angularRadius !== null && previous?.angularRadius != null
   ? this.depth * (previous.angularRadius / angularRadius - 1) : null;
  // Allow image expansion/contraction to carry range while stereo drops.
  // Finger curl, fast wrist turns and skipped frames can all change shape.
  const agree = shapeDelta !== null && sizeDelta !== null && Math.abs(shapeDelta - sizeDelta) < .007;
  const delta = agree ? .55 * shapeDelta + .45 * sizeDelta : sizeDelta ?? shapeDelta;
  const usable = delta !== null && dt > 0 && dt <= .065 &&
   openness !== null && previous.openness !== null && Math.abs(openness - previous.openness) < .18 &&
   Math.abs(delta) < .006 + 1.2 * dt;
  const coherent = usable && previous.usable && delta * previous.delta > 0;
  const speed = Math.abs(delta / dt);
  const sustainedSpeed = coherent ? Math.min(speed, previous.speed) : 0;
  const stereoDelta = stereoDepth - this.depth;
  const supported = stereoDepth === null || (stereoDelta * delta > 0 && Math.abs(stereoDelta) > .007);
  const moving = sustainedSpeed > .055 && supported;
  this.previousMono = {range, angularRadius, imageAspect, wrist: wrist?.clone(), openness, usable, delta, speed, moving};
  if (!usable || this.depth === null) return this.depth;
  const weight = moving ? .30 + .65 * clamp((sustainedSpeed - .055) / .12, 0, 1) : .055;
  return this.depth + delta * weight;
 }

 correctWrist(wrist, stereo, previous, time, dt) {
  if (stereo?.weight > .12) {
   const angle = wrist.angleTo(stereo.rotation);
   if (angle > .28 && stereo.weight > .28 && previous?.angleTo(stereo.rotation) < .14) {
    wrist.copy(stereo.rotation);
    return;
   }
   if (angle < .46) {
    // Stereo depth differences can be noisy over a palm-width lever arm.
    // Learn a bounded correction while following the current image pose.
    const correction = stereo.rotation.clone().multiply(wrist.clone().invert());
    const target = IDENTITY.clone().slerp(correction, stereo.weight);
    this.wristCorrection.slerp(target, -Math.expm1(-Math.min(.05, dt) / .120));
    this.lastWristStereoAt = time;
   }
  }
  if (time - this.lastWristStereoAt > 240) {
   this.wristCorrection.rotateTowards(IDENTITY, Math.min(.05, dt) * .3);
  }
  wrist.premultiply(this.wristCorrection);
 }

 calibrate(ratio, dt) {
  if (!(ratio > .60 && ratio < 1.55)) return;
  this.ratios.push(ratio);
  if (this.ratios.length > 9) this.ratios.shift();
  if (this.ratios.length < 5) return;
  const sorted = [...this.ratios].sort((a, b) => a - b);
  if (sorted.at(-2) - sorted[1] > .09) return;
  const median = sorted[Math.floor(sorted.length / 2)];
  if (!this.calibrated) this.scale = median;
  else this.scale += (median - this.scale) * -Math.expm1(-Math.min(.05, dt) / 1.4);
  this.calibrated = true;
 }
}
