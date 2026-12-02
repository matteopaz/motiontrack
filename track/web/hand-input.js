// The phone's frames turned into hand poses, for any page that wants them: the landmark detector, the tracker,
// the preview picture with the fitted hand drawn over it, and the status lines to show next to it.
import {distance} from './geometry.js';
import {shapeFromOpenHand} from './hand-model.js';
import {HandTracker} from './hand-tracker.js';

const SIDE_VOTES = 8;  // frames in a row the detector must agree on left or right before it is fixed
const BONES = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [5, 9, 10, 11, 12], [9, 13, 14, 15, 16], [13, 17, 18, 19, 20], [17, 0]];
const stored = (key, fallback = null) => { try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; } };
const shapeKey = side => `track-hand-${side}`;

function decode(buffer) {
 const data = new DataView(buffer);
 const metaSize = data.getUint32(8);
 const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 12, metaSize)));
 const jpegSize = data.getUint32(12 + metaSize), jpegStart = 16 + metaSize;
 const frame = {age: data.getFloat64(0, true), meta, jpeg: new Blob([new Uint8Array(buffer, jpegStart, jpegSize)], {type: 'image/jpeg'})};
 if (meta.mode === 'depth') {
  const start = jpegStart + jpegSize, count = meta.depthWidth * meta.depthHeight;
  frame.depth = {data: new Float16Array(buffer.slice(start, start + 2 * count)), width: meta.depthWidth, height: meta.depthHeight};
 }
 return frame;
}

export class HandInput {
 /**
  * `preview`: the canvas the phone's picture is drawn on. `onFrame({out, log, now})` is called for every camera
  * frame once it has been tracked (`out` is the tracker's result, null while it is not yet known which hand this
  * is); return true to have `log` kept by the bridge while it records. `onSide(side)` is called when the hand
  * being tracked changes. Read `status`, `ok`, `hint`, `numbers`, `thumbCurl` and `tracker` at any time.
  */
 constructor({preview, onFrame = () => false, onSide = () => {}}) {
  Object.assign(this, {preview, onFrame, onSide, picture: preview.getContext('2d'), tracker: null,
   votes: {label: null, count: 0}, status: 'Connecting to the phone…', ok: false, numbers: '', hint: '',
   flat: true, frameTimes: [], thumbCurl: 0, detectorReady: false, detecting: null});
  // Each camera picture waits here until its hand has been fitted, so the preview only ever shows a picture
  // together with what was found in it.
  this.waiting = document.createElement('canvas');
  this.held = this.waiting.getContext('2d');
  this.detector = new Worker('/detector.js');
  this.detector.onmessage = ({data}) => {
   if (data.type === 'ready') this.detectorReady = true;
   else if (this.detecting) { const done = this.detecting; this.detecting = null; done(data.type === 'result' ? data : null); }
  };
  this.detector.postMessage({type: 'init'});
  this.useSide(stored('track-side'));
 }

 get side() { return this.tracker?.side ?? null; }

 /** Track this hand ('Left' or 'Right'); null goes back to working it out from the picture. */
 useSide(side) {
  if (side) localStorage.setItem('track-side', JSON.stringify(side)); else localStorage.removeItem('track-side');
  const open = side && stored(shapeKey(side));
  this.tracker = side ? new HandTracker({side, shape: open && shapeFromOpenHand(open), forward: stored('track-forward')}) : null;
  this.votes = {label: null, count: 0};
  this.onSide(side);
 }

 /** Forget the measured size of the hand and measure it again. */
 relearn() {
  if (!this.tracker) return;
  localStorage.removeItem(shapeKey(this.tracker.side));
  this.useSide(this.tracker.side);
 }

 /** The way the fingers point now becomes the operator's forward. */
 setForward() {
  if (!this.tracker?.setForward()) return false;
  localStorage.setItem('track-forward', JSON.stringify(this.tracker.forward));
  return true;
 }

 detect(bitmap) {
  return new Promise(resolve => {
   this.detecting = resolve;
   this.detector.postMessage({type: 'frame', frame: bitmap, timestamp: performance.now()}, [bitmap]);
  });
 }

 // With the phone lying flat the picture is turned so that away from the operator is up and their right is right,
 // as if looking down through the hand. With the phone standing it is shown as a mirror.
 showPicture() {
  const {preview, picture, waiting} = this, {width, height} = waiting;
  const [w, h] = this.flat ? [height, width] : [width, height];
  if (preview.width !== w || preview.height !== h) { preview.width = w; preview.height = h; }
  if (this.flat) picture.setTransform(0, 1, 1, 0, 0, 0); else picture.setTransform(-1, 0, 0, 1, width, 0);
  picture.drawImage(waiting, 0, 0);
 }

 drawBones(points, colour, thickness) {
  const {picture} = this;
  picture.lineWidth = thickness;
  picture.strokeStyle = colour;
  for (const chain of BONES) {
   picture.beginPath();
   chain.forEach((i, n) => picture[n ? 'lineTo' : 'moveTo'](points[i][0], points[i][1]));
   picture.stroke();
  }
 }

 // `askForNext` is called as soon as the detector is free again, so the next frame's picture is being decoded
 // and searched in the worker while this frame's hand is fitted here.
 async frame(frame, received, askForNext) {
  const {meta} = frame;
  const bitmap = await createImageBitmap(frame.jpeg);
  const {width, height} = bitmap;
  const decoded = performance.now();
  const log = {t: meta.timestampMs, tracked: false};
  if (meta.gravity) this.flat = Math.abs(meta.gravity[2]) > .7 * Math.hypot(...meta.gravity);
  if (this.waiting.width !== width || this.waiting.height !== height) { this.waiting.width = width; this.waiting.height = height; }
  this.held.drawImage(bitmap, 0, 0);
  if (meta.mode !== 'depth') {
   bitmap.close();
   this.showPicture();
   Object.assign(this, {status: 'The phone is sending its rear cameras, not the depth camera', ok: false});
   askForNext();
   return {log, out: null};
  }
  const found = this.detectorReady ? await this.detect(bitmap) : (bitmap.close(), null);
  const detected = performance.now();
  this.showPicture();
  askForNext();
  const landmarks = found?.landmarks?.[0] ?? null, label = found?.handedness?.[0]?.[0] ?? null;
  if (landmarks) {
   log.label = [label.categoryName, +label.score.toFixed(2)];
   log.landmarks = landmarks.map(({x, y}) => [+x.toFixed(4), +y.toFixed(4)]);
   this.drawBones(landmarks.map(({x, y}) => [x * width, y * height]), '#ffffff90', 1.5);  // where the detector puts the joints
   if (!this.tracker && label.score > .8) {
    this.votes = {label: label.categoryName, count: this.votes.label === label.categoryName ? this.votes.count + 1 : 1};
    if (this.votes.count >= SIDE_VOTES) this.useSide(label.categoryName);
   }
  }
  const now = performance.now();
  this.frameTimes.push(now);
  this.frameTimes = this.frameTimes.filter(time => now - time < 1000);
  const delay = Math.round((meta.captureToUploadMs ?? 0) + frame.age + (now - received));
  log.delay = delay;
  this.numbers = `${this.frameTimes.length} frames/s · ${delay} ms behind the camera`;
  const {tracker} = this;
  if (!tracker) {
   Object.assign(this, {status: !this.detectorReady ? 'Loading the hand detector…' : landmarks ? 'Checking which hand this is…' : 'No hand in view', ok: false});
   return {log, out: null};
  }
  const learned = Boolean(tracker.shape), began = performance.now();
  const out = tracker.update({landmarks, label: label?.categoryName, depth: frame.depth, camera: meta.color, gravity: meta.gravity, time: meta.timestampMs});
  log.fitMs = Math.round(performance.now() - began);
  if (!learned && tracker.shape) localStorage.setItem(shapeKey(tracker.side), JSON.stringify(tracker.shape.open));
  if (out.fit) {
   // The fitted hand, drawn where it lands in the picture: green when believed, amber when not.
   const c = meta.color;
   this.drawBones(out.fit.joints.map(([x, y, z]) => [c.fx * x / z + c.cx + .5, c.fy * y / z + c.cy + .5]),
    out.status === 'tracked' ? '#38e1be' : '#f0b45a', 3);
   const open = distance(tracker.shape.open[4], tracker.shape.open[17]);
   this.thumbCurl = Math.max(0, Math.min(1, (open - distance(out.fit.joints[4], out.fit.joints[17])) / (.55 * open)));
   this.numbers += ` · picture ${Math.round(decoded - received)} ms, detector ${Math.round(detected - decoded)} ms, fit ${log.fitMs} ms` +
    ` · ${out.fit.seen}/21 distances agree, ${(1000 * out.fit.offPicture).toFixed(0)} mm off`;
   Object.assign(log, {seen: out.fit.seen, off: +out.fit.offPicture.toFixed(4), cost: Math.round(out.fit.cost)});
  }
  if (out.status === 'tracked') {
   this.numbers += ` · ${Math.round(100 * out.pose.distance)} cm away`;
   Object.assign(log, {tracked: true, raw: out.raw, angles: out.pose.angles, fingers: out.pose.fingers.map(v => +v.toFixed(3))});
  }
  Object.assign(this, {ok: out.status === 'tracked',
   status: out.status === 'tracked' ? 'Tracking'
    : out.status === 'learning' ? `Measuring your hand: hold it open and flat, palm toward the phone (${out.learning} more)`
    : out.status === 'held' ? 'Hand seen, pose unclear (holding the last one)'
    : out.status === 'lost' ? 'Hand seen, pose lost'
    : 'No hand in view',
   hint: out.status === 'learning' ? 'Fingers straight and together-ish, the whole hand in the picture, 25 to 45 cm from the phone.'
    : out.status === 'tracked' && out.pose.distance > .55 ? `Your hand is ${Math.round(100 * out.pose.distance)} cm from the phone. It is steadier at 25 to 45 cm.`
    : ''});
  Object.assign(log, {status: out.status, side: tracker.side, gap: out.gap && +out.gap.toFixed(4), closed: out.closed, gravity: meta.gravity});
  return {log, out};
 }

 /** Start taking frames from the bridge, one at a time. */
 start() {
  const connect = () => {
   const socket = new WebSocket(`ws://${location.host}/frames`);
   socket.binaryType = 'arraybuffer';
   socket.onopen = () => socket.send('next');
   socket.onmessage = async ({data}) => {
    const received = performance.now();
    let asked = false;
    const askForNext = () => { if (!asked && socket.readyState === WebSocket.OPEN) socket.send('next'); asked = true; };
    try {
     const {log, out} = await this.frame(decode(data), received, askForNext);
     if (this.onFrame({out, log, now: performance.now()}) && socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify(log));
    } catch (error) {
     Object.assign(this, {status: `Frame failed: ${error.message}`, ok: false});
    }
    askForNext();
   };
   socket.onclose = () => { Object.assign(this, {status: 'Lost the bridge; retrying…', ok: false}); setTimeout(connect, 1000); };
  };
  connect();
  setInterval(async () => {
   if (performance.now() - (this.frameTimes.at(-1) ?? -Infinity) < 1500) return;
   try {
    const {status} = await (await fetch('/api/status')).json();
    Object.assign(this, {status: `No frames from the phone. ${status}`, ok: false});
   } catch { /* the socket handler reports a missing bridge */ }
  }, 1000);
 }
}
