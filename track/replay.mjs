// Run the tracking again on a recorded pose test, without the phone or a browser, and score it the same way
// the page does. The landmarks come from the recording; everything after them is computed afresh, so a change
// to the tracking can be judged on the same frames.
//
//   node track/replay.mjs [NAME] [--frames] [--fits FILE.json]
//
// NAME is a folder in recordings/track (the newest by default). --frames prints one line per held frame;
// --fits saves every frame's fitted joints for drawing over the pictures. The hand's shape comes from the
// recording's summary if it has one, else it is learned from the recording's own open-hand frames first.
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {HandTracker} from './web/hand-tracker.js';
import {ShapeLearner, shapeFromOpenHand} from './web/hand-model.js';
import {liftedCentres} from './web/hand-fit.js';
import {observe} from './web/pose.js';
import {POSES, summarize} from './web/pose-test.js';

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'recordings', 'track');
const options = process.argv.slice(2);
const flag = name => { const at = options.indexOf(name); return at < 0 ? null : options.splice(at, name === '--frames' ? 1 : 2)[1] ?? true; };
const fitsFile = flag('--fits'), perFrame = flag('--frames');
const name = options[0] ?? fs.readdirSync(root).filter(entry => fs.statSync(path.join(root, entry)).isDirectory()).sort().at(-1);
const folder = path.join(root, name);

const rows = new Map();
for (const line of fs.readFileSync(path.join(folder, 'results.jsonl'), 'utf8').split('\n')) {
 if (line) { const row = JSON.parse(line); rows.set(row.t.toFixed(3), row); }
}
const saved = fs.existsSync(path.join(folder, 'summary.json')) ? JSON.parse(fs.readFileSync(path.join(folder, 'summary.json'), 'utf8')) : {setup: {}};
const side = saved.setup.side ?? 'Right';

// Each packet: time (f64) and size (u32), then metadata length, metadata, picture length, picture, depth.
function* recorded() {
 const file = fs.openSync(path.join(folder, 'packets.bin'), 'r');
 const header = Buffer.alloc(12), word = Buffer.alloc(4);
 let offset = 0;
 while (fs.readSync(file, header, 0, 12, offset) === 12) {
  const size = header.readUInt32LE(8), start = offset + 12;
  offset = start + size;
  fs.readSync(file, word, 0, 4, start);
  const metaSize = word.readUInt32BE(0), meta = Buffer.alloc(metaSize);
  fs.readSync(file, meta, 0, metaSize, start + 4);
  const info = JSON.parse(meta.toString());
  const row = rows.get(info.timestampMs.toFixed(3));
  if (!row || info.mode !== 'depth') continue;
  fs.readSync(file, word, 0, 4, start + 4 + metaSize);
  const count = info.depthWidth * info.depthHeight, bytes = Buffer.alloc(2 * count);
  fs.readSync(file, bytes, 0, 2 * count, start + 8 + metaSize + word.readUInt32BE(0));
  yield {info, row, landmarks: row.landmarks?.map(([x, y]) => ({x, y})) ?? null,
   depth: {data: new Float16Array(bytes.buffer, bytes.byteOffset, count), width: info.depthWidth, height: info.depthHeight}};
 }
 fs.closeSync(file);
}

let shape = saved.setup.open ? shapeFromOpenHand(saved.setup.open) : null;
if (!shape) {
 const learner = new ShapeLearner();
 for (const {info, landmarks, depth} of recorded()) {
  if (landmarks) shape = learner.add(liftedCentres(observe(landmarks, depth, info.color)), side);
  if (shape) break;
 }
 if (!shape) { console.log(`No open-hand frames to learn the hand's shape from (${ShapeLearner.name} still needs ${learner.remaining}).`); process.exit(1); }
 console.log('Hand shape learned from the recording: palm width', (100 * Math.hypot(...shape.open[5].map((v, i) => v - shape.open[17][i]))).toFixed(1), 'cm');
}
const tracker = new HandTracker({side, shape, forward: saved.setup.forward ?? null});
const frames = [], fits = [];
let spent = 0;
for (const {info, row, landmarks, depth} of recorded()) {
 const began = performance.now();
 const result = tracker.update({landmarks, label: row.label?.[0], depth, camera: info.color, gravity: info.gravity, time: info.timestampMs});
 spent += performance.now() - began;
 const frame = {t: info.timestampMs, step: row.step, phase: row.phase, tracked: result.status === 'tracked',
  raw: result.raw, closed: result.closed, delay: row.delay};
 frames.push(frame);
 if (fitsFile) fits.push({t: info.timestampMs, status: result.status, joints: result.fit?.joints.map(joint => joint.map(v => +v.toFixed(4))) ?? null,
  seen: result.fit?.seen, off: result.fit?.offPicture, cost: result.fit?.cost, raw: result.raw});
 if (perFrame && row.phase === 'hold') {
  const a = frame.raw, fit = result.fit;
  console.log(`${String(row.step).padStart(2)} ${result.status.padEnd(8)} ${a ? [a.roll, a.pitch, a.yaw].map(v => v.toFixed(0).padStart(5)).join('') : '    -    -    -'}` +
   (fit ? `  seen ${String(fit.seen).padStart(2)} off ${(1000 * fit.offPicture).toFixed(1).padStart(5)} mm cost ${fit.cost.toFixed(0)}` : '') +
   `  detector ${row.label?.join(' ') ?? '-'}`);
 }
}
if (fitsFile) fs.writeFileSync(fitsFile, JSON.stringify(fits));
console.log(`${(spent / frames.length).toFixed(1)} ms per frame`);
const poses = POSES(side), summary = summarize(poses, frames, saved.setup);
const show = value => value === null ? '   —' : String(value).padStart(4);
console.log(`\n${name}: ${frames.length} frames, ${summary.passed} of ${poses.length} poses read as asked`);
summary.poses.forEach((pose, index) => console.log(
 `${String(index + 1).padStart(2)}. ${pose.say.slice(0, 50).padEnd(50)} tracked ${String(pose.tracked).padStart(3)}%  roll ${show(pose.roll)} pitch ${show(pose.pitch)} yaw ${show(pose.yaw)}` +
 `  wobble ${pose.wobble.roll}/${pose.wobble.pitch}/${pose.wobble.yaw}  ${pose.pass ? 'ok' : 'OFF'}`));
const placed = frames.filter(frame => frame.tracked);
const jumps = [];
for (let i = 1; i < placed.length; i++) {
 if (placed[i].t - placed[i - 1].t < 80) jumps.push(Math.max(...['roll', 'pitch', 'yaw'].map(axis => Math.abs(((placed[i].raw[axis] - placed[i - 1].raw[axis] + 540) % 360) - 180))));
}
jumps.sort((a, b) => a - b);
console.log(`palm placed in ${placed.length} of ${frames.length} frames (${Math.round(100 * placed.length / frames.length)}%); ` +
 `frame-to-frame angle change: median ${jumps[jumps.length >> 1]?.toFixed(1)}, 95th percentile ${jumps[Math.floor(.95 * jumps.length)]?.toFixed(1)}, over 20 degrees ${jumps.filter(j => j > 20).length}`);
