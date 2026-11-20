import {performance} from 'node:perf_hooks';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {Quaternion, Vector3} from 'three';
import {palmOrientation} from '../web/hand-orientation.js';
import {consensusPalmDepth, PALM_JOINTS, palmCenter} from '../web/stereo-geometry.js';
import {StereoHandControl} from '../web/stereo-hand-control.js';

const camera = {
 width:480, height:360, focalPx:324, cx:239.5, cy:179.5, baselineMeters:.0193, revision:1,
 xAxis:[1, 0, 0], yAxis:[0, 1, 0], zAxis:[0, 0, 1],
};
const pitchAxis = new Vector3(1, 0, 0);
const knuckle = [6, 10, 14, 18];
const ease = t => (1 - Math.cos(Math.PI * Math.max(0, Math.min(1, t)))) / 2;

function truth(t) {
 const reach = ease((t - 2) / .45) - ease((t - 3.55) / .45)
  + (ease((t - 4) / .4) - ease((t - 10.7) / .35)) * (.45 + .45 * Math.sin((t - 4) * 5));
 const pitch = .24 + .42 * (ease((t - 2.3) / .32) - ease((t - 3.6) / .4));
 return {p:new Vector3(-.49 - .105 * reach, .034 * reach, -.025 * reach), pitch};
}

function makeFrames(hz) {
 let seed = 9147;
 const uniform = () => {
  seed = (1664525 * seed + 1013904223) >>> 0;
  return seed / 2 ** 32;
 };
 const noise = () => Math.sqrt(-2 * Math.log(Math.max(1e-8, uniform()))) * Math.cos(2 * Math.PI * uniform());
 const hand = Array.from({length:21}, () => new Vector3(0, -.056, 0));
 for (const [finger, x] of [.045, .015, -.015, -.045].entries()) {
  for (let j = 0; j < 4; j++) hand[5 + 4 * finger + j].set(x, .024 + j * .018, 0);
 }
 const center = PALM_JOINTS.reduce((sum, i) => sum.add(hand[i]), new Vector3()).multiplyScalar(.2);
 hand.forEach(point => point.sub(center));
 return Array.from({length:12 * hz}, (_, i) => {
  const t = i / hz;
  const {p, pitch} = truth(t);
  const shape = hand.map(point => point.clone().applyAxisAngle(pitchAxis, pitch));
  const landmarks = shape.map(point => ({
   x: (camera.cx + .5 + camera.focalPx * (p.y + point.x) / (point.z - p.x) + .45 * noise()) / camera.width,
   y: (camera.cy + .5 + camera.focalPx * (point.y - p.z) / (point.z - p.x) + .45 * noise()) / camera.height,
  }));
  const world = shape.map(point => point.clone().applyAxisAngle(pitchAxis, .025 * Math.sin(t * 9))
   .multiplyScalar(.83 + .03 * noise()).add(new Vector3(.0007 * noise(), .0007 * noise(), .0011 * noise())));
  if (i % 37 === 0 && t > 1) world[9].z += .062;
  const gap = (t >= 2.1 && t < 2.37) || (t >= 5.3 && t < 5.61) || (t >= 9.0 && t < 9.31);
  const commonBias = .002 * noise() + (i % 53 === 0 && t > 1 ? .12 : 0);
  const patch = offset => gap || uniform() < .18 ? null
   : -p.x + offset + commonBias + .004 * noise() + (uniform() < .065 ? .07 : 0);
  const patches = {palm:PALM_JOINTS.map(j => patch(shape[j].z)),
   interior:[patch(0), patch(.4 * shape[5].z), patch(.4 * shape[17].z)],
   proximal:knuckle.map(j => patch(shape[j].z))};
  const measured = consensusPalmDepth(patches.palm, patches.interior, patches.proximal)?.meters;
  const ray = palmCenter(landmarks);
  return {
   time:t * 1000, gap, rotation:palmOrientation(shape, 'Right', {averageKnuckles:true}),
   frame:{camera, width:camera.width, height:camera.height, patches,
    position:measured ? [-measured, (ray.x - .5) * camera.width * measured / camera.focalPx,
     -(ray.y - .5) * camera.height * measured / camera.focalPx] : null,
    trackingResult:{world:[world], landmarks:[landmarks], handedness:[[{categoryName:'Right', score:.99}]]}},
  };
 });
}

function rms(values) {
 return Math.sqrt(values.reduce((sum, x) => sum + x ** 2, 0) / values.length);
}

function percentile(values, q) {
 return [...values].sort((a, b) => a - b)[Math.floor(q * (values.length - 1))];
}

function run(Control, frames) {
 const control = new Control(new Vector3());
 const pose = [], timings = [];
 let i = 0;
 for (let now = 0; now <= frames.at(-1).time; now += 1000 / 60) {
  while (i < frames.length && frames[i].time <= now + 1e-6) {
   const input = frames[i++];
   const start = performance.now();
   control.ingest(input.frame, input.time);
   timings.push(performance.now() - start);
  }
  if (!control.enabled && now >= 900) control.enable(now);
  control.render(now, 1 / 60);
  if (now < 1200) continue;
  const frame = frames[i - 1];
  pose.push({now, p:control.renderPosition.clone(), gap:frame.gap,
   angle:control.renderRotation.angleTo(frame.rotation) * 180 / Math.PI});
 }
 const errors = pose.map(row => row.p.distanceTo(truth(row.now / 1000).p.sub(truth(0).p)) * 1000);
 const quiet = pose.filter(row => row.now < 1950).map(row => row.p);
 const mean = quiet.reduce((sum, p) => sum.add(p), new Vector3()).divideScalar(quiet.length);
 const delays = Array.from({length:31}, (_, i) => 5 * i);
 const tracking = pose.filter(row => row.now > 4200 && row.now < 10200 && !row.gap);
 delays.sort((a, b) => {
  const error = (delay) => rms(tracking.map(row => row.p.x - truth((row.now - delay) / 1000).p.x + truth(0).p.x));
  return error(a) - error(b);
 });
 return {
  positionRmsMm:rms(errors),
  gapRmsMm:rms(errors.filter((_, i) => pose[i].gap)),
  quietJitterMm:1000 * rms(quiet.map(value => value.distanceTo(mean))),
  wristP95Deg:percentile(pose.map(value => value.angle), .95),
  rangeLagMs:delays[0],
  ingestP95Ms:percentile(timings.slice(30), .95),
 };
}

const baseline = process.argv[2] && (await import(pathToFileURL(resolve(process.argv[2])))).StereoHandControl;
for (const hz of [30, 60]) {
 const frames = makeFrames(hz);
 const rows = baseline ? {before:run(baseline, frames), fused:run(StereoHandControl, frames)}
  : {fused:run(StereoHandControl, frames)};
 for (const result of Object.values(rows)) for (const key of Object.keys(result)) {
  result[key] = +result[key].toFixed(3);
 }
 console.log(JSON.stringify({inputHz:hz, ...rows}));
}
