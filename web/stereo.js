import {
  canReuseStereoGeometry, createStereoGeometry, rectifyRgba,
} from './stereo-geometry.js';

import {skeleton, networkInput, depthSampler, patchDepthSampler, fuseHand, stereoRanges, currentWrist} from './binocular-hand.js';

const view = document.querySelector('#view');
const display = view.getContext('2d');
const status = document.querySelector('#status');
const details = document.querySelector('#details');
const empty = document.querySelector('#empty');
const toggle = document.querySelector('#overlay');
const embedded = new URLSearchParams(location.search).has('embed');
if (embedded) empty.textContent = 'No camera feed';
if (window.parent !== window) view.style.transform = 'scaleX(-1)';
const inputs = Array.from({ length: 2 }, () =>
  document.createElement('canvas').getContext('2d', { willReadFrequently: true }));
function handTracker() {
  const worker = new Worker('/tracker.js');
  let ready = false, pending;
  worker.onmessage = ({data}) => {
    if (data.type === 'ready') ready = true;
    if (pending && (data.type === 'error' || data.type === 'result')) {
      pending(data.type === 'result' ? data : null);
      pending = null;
    }
  };
  worker.onerror = () => { ready = false; pending?.(null); pending = null; };
  worker.postMessage({type:'init', stereo:true});
  return async color => {
    if (!ready) return null;
    const bitmap = await createImageBitmap(color);
    return new Promise(resolve => {
      pending = resolve;
      worker.postMessage({type:'frame', frame:bitmap, timestamp:performance.now()}, [bitmap]);
    });
  };
}
const trackers = [handTracker(), handTracker()];

let lastFrame = '';
let geometryCalibration;
let geometry;
let current;
let anchor = null, modelJob = null;
let lastPublished = -Infinity;
const parentOrigin = location.pathname === '/stereo.html' ? location.origin : 'http://127.0.0.1:8000';
let lastConnectionReport = -Infinity;
function publish(frame) {
  if (window.parent === window || document.hidden || frame.receivedAt <= lastPublished) return;
  lastPublished = frame.receivedAt;
  window.parent.postMessage(frame, parentOrigin);
}

let scheduledPaint = false;

function decodePacket(bytes) {
  const header = new DataView(bytes);
  const metadataSize = header.getUint32(0);
  const leftStart = 8 + metadataSize;
  const rightStart = leftStart + header.getUint32(leftStart - 4);
  if (rightStart <= leftStart || rightStart >= bytes.byteLength) {
    throw new Error('The stereo frame packet is incomplete.');
  }
  const metadata = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 4, metadataSize)));
  const images = [
    new Blob([new Uint8Array(bytes, leftStart, rightStart - leftStart)], { type: 'image/jpeg' }),
    new Blob([new Uint8Array(bytes, rightStart)], { type: 'image/jpeg' }),
  ];
  return { metadata, images };
}

async function getPixels(blob, map, context) {
  const image = await createImageBitmap(blob);
  try {
    const { sourceWidth: width, sourceHeight: height } = map;
    if (image.width !== width || image.height !== height) {
      throw new Error('Camera image size differs from its calibration.');
    }
    if (context.canvas.width !== width || context.canvas.height !== height) {
      context.canvas.width = width;
      context.canvas.height = height;
    }
    context.drawImage(image, 0, 0);
    return context.getImageData(0, 0, width, height).data;
  } finally {
    image.close();
  }
}

const palette = [
  [255, 150, 61], [232, 212, 85], [56, 225, 190], [75, 143, 247],
];

function schedulePaint() {
  if (scheduledPaint) return;
  scheduledPaint = true;
  requestAnimationFrame(() => {
    scheduledPaint = false;
    paint();
  });
}

function paint() {
  if (!current) return;
  const { color, depth, landmarks } = current;
  if (view.width !== color.width || view.height !== color.height) {
    view.width = color.width;
    view.height = color.height;
  }
  if (!toggle.checked) {
    display.putImageData(color, 0, 0);
    return;
  }
  if (embedded) {
    display.putImageData(color, 0, 0);
  } else {
    const blended = new ImageData(new Uint8ClampedArray(color.data), color.width, color.height);
    for (let i = 0; i < depth.length; i++) {
      if (!(depth[i] > 0)) continue;
      const index = Math.min(1, depth[i]) * (palette.length - 1);
      const a = Math.floor(index);
      const fraction = index - a;
      for (let c = 0; c < 3; c++) {
        const tint = palette[a][c] * (1 - fraction) + palette[Math.min(a + 1, palette.length - 1)][c] * fraction;
        blended.data[i * 4 + c] = 0.42 * blended.data[i * 4 + c] + 0.58 * tint;
      }
    }
    display.putImageData(blended, 0, 0);
  }
  if (landmarks) {
    display.strokeStyle = '#ffffff'; display.fillStyle = '#38e1be'; display.lineWidth = 2;
    for (const chain of [[0,1,2,3,4],[0,5,6,7,8],[5,9,10,11,12],[9,13,14,15,16],[13,17,18,19,20],[17,0]]) {
      display.beginPath(); chain.forEach((i, n) => { const p = landmarks[i]; if (n) display.lineTo(p.x * view.width, p.y * view.height); else display.moveTo(p.x * view.width, p.y * view.height); }); display.stroke();
    }
    for (const p of landmarks) { display.beginPath(); display.arc(p.x * view.width, p.y * view.height, 2, 0, 2 * Math.PI); display.fill(); }
  }
}

const isDark = gray => {
  let bright = 0;
  for (let i = 0; i < gray.length; i += 29) if (gray[i] > 20) bright++;
  return bright < gray.length / 29 * .02;
};


// Why a lens's hand would be refused by skeleton() in binocular-hand.js (same thresholds), for diagnostics.
function lensReport(result) {
  const image = result?.landmarks?.[0], world = result?.world?.[0], label = result?.handedness?.[0]?.[0];
  if (!image || !world) return {found:false};
  const palm = [0,5,9,13,17];
  const width = Math.hypot(world[5].x-world[17].x, world[5].y-world[17].y, world[5].z-world[17].z);
  return {found:true, side:label?.categoryName, score:label ? +label.score.toFixed(2) : null,
    palmInView:palm.every(i => [image[i].x,image[i].y].every(v => v >= .015 && v <= .985)),
    lowest:+Math.max(...palm.map(i => image[i].y)).toFixed(2), width:+width.toFixed(3),
    // Wrist to middle knuckle in the picture (x right, y down, in picture heights), and thumb tip to index tip.
    dir:[+((image[9].x-image[0].x)*16/9).toFixed(3), +(image[9].y-image[0].y).toFixed(3)],
    pinchGap:+Math.hypot(world[4].x-world[8].x, world[4].y-world[8].y, world[4].z-world[8].z).toFixed(3)};
}

async function processFrame(response) {
  const startedAt = performance.now();
  const frameId = response.headers.get('X-Stereo-Frame');
  const receiverAgeMs = Number(response.headers.get('X-Stereo-Age-Ms') ?? Infinity);
  const receivedAt = Date.now() - receiverAgeMs;
  const { metadata, images } = decodePacket(await response.arrayBuffer());
  if (!canReuseStereoGeometry(geometryCalibration, metadata)) {
    geometry = createStereoGeometry(metadata);
    geometryCalibration = metadata;
    anchor = null;
  }
  const { width, height, leftMap, rightMap } = geometry;
  const views = await Promise.allSettled(images.map(async (blob, i) => {
    const pixels = await getPixels(blob, i === 0 ? leftMap : rightMap, inputs[i]);
    const color = new ImageData(width,height);
    const gray = new Uint8Array(width*height);
    rectifyRgba(pixels, i === 0 ? leftMap : rightMap, color.data, gray);
    const dark = isDark(gray);
    const result = dark ? null : await trackers[i](color);
    return {color, gray, dark, result, hand:skeleton(result)};
  }));
  for (const v of views) if (v.status === 'rejected') throw v.reason;
  const [left,right] = views.map(v => v.value);
  const {color} = left;
  const darkCamera = left.dark ? 'wide' : right.dark ? 'secondary' : null;
  const landmarks = left.result?.landmarks?.[0];
  const refRight = !left.hand && Boolean(right.hand);
  const [ref,mate] = refRight ? [right,left] : [left,right];
  const ranges = stereoRanges(left.hand,right.hand,geometry);
  const depth = embedded ? null : new Float32Array(width*height);
  const message = (pose, trackingStatus) => ({
    type:'stereo-pose', binocular:true, pose, trackingResult:pose ? {...ref.result,world:[pose.world]} : null,
    position:pose?.position ?? null, receivedAt, width, height, darkCamera, receiverAgeMs,
    processingMs:performance.now()-startedAt, trackingStatus,
    // Diagnostics only: what each lens's detector reported, so a rejected hand can be explained.
    lenses:[left,right].map(view => lensReport(view.result)),
  });
  const rig = geometry;
  let pose = null;
  const between = currentWrist(anchor,ranges,receivedAt,ref.hand?.label.categoryName);
  if (between !== null) {
    pose = fuseHand(ref.hand,mate.hand,refRight,rig,({i,part}) =>
      between + part*(ref.hand.world[i].z-ref.hand.world[0].z));
  }
  if (embedded && !pose && ref.hand && !darkCamera) {
    pose = fuseHand(ref.hand,mate.hand,refRight,rig,patchDepthSampler(ref.hand,ref.gray,mate.gray,rig,refRight));
  }
  const measured = async () => {
    const crop = networkInput(ref.gray,mate.gray,ref.hand,rig,rig.direction*(refRight ? -1 : 1));
    const reply = await fetch('/api/stereo/disparity',{method:'POST',body:crop.bytes,
      signal:AbortSignal.timeout(3000)});
    if (reply.status === 204) return;
    if (!reply.ok) throw new Error('Stereo model unavailable');
    const d = new Float32Array(await reply.arrayBuffer());
    if (rig !== geometry || document.hidden) return;
    const fit = fuseHand(ref.hand,mate.hand,refRight,rig,depthSampler(d,crop,rig));
    if (fit && ranges) anchor = {z:fit.wristDepth, ranges, at:receivedAt, side:fit.side};
    if (fit) {
      pose = fit;
      publish(message(fit,'tracked'));
    } else if (!pose) publish(message(null,'pose-rejected'));
    if (depth && !refRight) {
      for (let v=0;v<height;v++) for (let u=0;u<width;u++) {
        const ix=Math.floor((u+.5-crop.x0)/crop.scale), iy=Math.floor((v+.5-crop.y0)/crop.scale);
        if (ix<0 || ix>=160 || iy<0 || iy>=120) continue;
        const disp=d[iy*160+(crop.direction>0 ? ix : 159-ix)]*crop.scale;
        if (disp>1) depth[v*width+u]=rig.focalPx*rig.baselineMeters*rig.depthScale[v*width+u]/disp;
      }
    }
  };
  let modelError = false;
  if (darkCamera || !ref.hand) {
    publish(message(null,'no-hand'));
  } else {
    if (pose) publish(message(pose,'tracked'));
    if (!modelJob) {
      modelJob = measured().catch(() => {
        modelError = true;
        publish(message(null,'depth-model-error'));
      }).finally(() => { modelJob = null; });
      // The tabletop keeps reading fresh camera pairs during inference,
      // including startup and reacquisition. The standalone viewer needs the
      // completed disparity output for this frame's depth overlay.
      if (!embedded) await modelJob;
    }
  }
  const handDepth = pose && -pose.position[0];
  current = { color, depth, landmarks };
  lastFrame = frameId;
  view.hidden = false;
  empty.hidden = true;
  schedulePaint();
  if (embedded) return;
  status.textContent = darkCamera ? `${darkCamera} camera image is too dark` : modelError ? 'Stereo model unavailable' : !ref.hand ? 'Show a hand to the cameras' : handDepth == null ? 'Hand tracked · depth unavailable' : `Hand depth: ${handDepth.toFixed(2)} m`;
  const id = metadata.hardwareIdentifier;
  const model = [metadata.model || 'Stereo pair', id && id !== metadata.model ? `(${id})` : null].filter(Boolean).join(' ');
  const cameras = [metadata.left.camera, metadata.right.camera].filter(Boolean).join(' + ');
  const baseline = (geometry.baselineMeters * 1000).toFixed(1) + ' mm baseline';
  details.textContent = [model, cameras, baseline,
    pose && `${pose.views} skeleton fit(s) · HITNet`, metadata.calibrationSource].filter(Boolean).join(' · ');
}

function showWaiting() {
  lastFrame = '';
  if (current) {
    current = undefined;
    display.clearRect(0, 0, view.width, view.height);
  }
  view.hidden = true;
  empty.hidden = false;
  details.textContent = '';
  status.textContent = 'Waiting for stereo frames';
}

async function poll() {
  for (;;) {
    if (document.hidden) {
      await new Promise(resolve => document.addEventListener('visibilitychange',resolve,{once:true}));
      continue;
    }
    let delay;
    try {
      const startedAt = performance.now();
      const query = lastFrame ? '?after=' + encodeURIComponent(lastFrame) + '&wait=240' : '?after=';
      const response = await fetch('/api/stereo/frame' + query, {
        cache: 'no-store', signal: AbortSignal.timeout(2500),
      });
      if (response.status === 200) {
        if (embedded && window.parent !== window && response.headers.has('X-Stereo-Age-Ms') &&
            performance.now() - lastConnectionReport > 400) {
          lastConnectionReport = performance.now();
          const ageMs = Number(response.headers.get('X-Stereo-Age-Ms'));
          window.parent.postMessage({type:'stereo-connected', receivedAt:Date.now() - ageMs}, parentOrigin);
        }
        await processFrame(response);
        continue;
      }
      if (response.status !== 204) throw new Error('Stereo receiver returned HTTP ' + response.status + '.');
      if (!response.headers.has('X-Stereo-Frame')) {
        showWaiting();
        delay = 80;
      } else if (performance.now() - startedAt < 5) {
        // Older receivers ignore wait and return immediately. Avoid busy polling.
        delay = 8;
      }
    } catch (error) {
      showWaiting();
      status.textContent = error.message;
      delay = 600;
    }
    if (delay) await new Promise(resolve => setTimeout(resolve, delay));
  }
}

toggle.addEventListener('input', paint);
poll();
