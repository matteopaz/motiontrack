import {
  canReuseStereoGeometry, consensusPalmDepth, createStereoGeometry, palmCenter, PALM_JOINTS, rayAtLandmark,
  rectifiedToCamera, rectifyRgba,
} from './stereo-geometry.js';

const view = document.querySelector('#view');
const display = view.getContext('2d');
const status = document.querySelector('#status');
const details = document.querySelector('#details');
const empty = document.querySelector('#empty');
const toggle = document.querySelector('#overlay');
const embedded = new URLSearchParams(location.search).has('embed');
if (window.parent !== window) view.style.transform = 'scaleX(-1)';
const inputs = Array.from({ length: 2 }, () =>
  document.createElement('canvas').getContext('2d', { willReadFrequently: true }));
const tracker = new Worker('/tracker.js');
let trackerReady = false;
let tracking;
tracker.onmessage = ({data}) => {
  if (data.type === 'ready') trackerReady = true;
  if ((data.type === 'result' || data.type === 'error') && tracking) {
    const done = tracking; tracking = null; done(data.type === 'result' ? data : null);
  }
};
tracker.onerror = () => { trackerReady = false; if (tracking) { tracking(null); tracking = null; } };
tracker.postMessage({type: 'init'});
// Tracking also needs a worker. Two sparse match jobs leave room for it and
// reduce frame copies and match-time spikes on the interactive path.
const workers = Array.from({length: embedded ? 2 : 4}, () =>
  new Worker(new URL('./stereo-worker.js', import.meta.url), { type: 'module' }));

let lastFrame = '';
let geometryCalibration;
let geometry;
let cameraRevision = 0;
let current;
let inFlight;
let workerFailed = false;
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

function configureMatcher({width, height, focalPx, baselineMeters, leftMap, rightMap, direction}) {
  const geometry = {
    width, height, focalPx, baselineMeters, direction, verticalTolerance: 2,
    leftValid: leftMap.valid, rightValid: rightMap.valid,
  };
  for (const worker of workers) worker.postMessage({type: 'geometry', geometry});
}

function match(id, left, right, regions) {
  return new Promise((resolve, reject) => {
    if (workerFailed) { reject(new Error('The stereo matcher could not start.')); return; }
    inFlight = { id, resolve, reject, joints: new Array(regions.length).fill(null), remaining: workers.length };
    workers.forEach((worker, i) => {
      const indices = regions.map((_, n) => n).filter(n => n % workers.length === i);
      worker.postMessage({ id, left, right, regions: indices.map(n => regions[n]),
        indices, jointPatches: true });
    });
  });
}

workers.forEach(worker => {
  worker.addEventListener('message', ({data}) => {
    if (!inFlight || data.id !== inFlight.id) return;
    if (data.error) { const {reject} = inFlight; inFlight = undefined; reject(new Error(data.error)); return; }
    const job = inFlight;
    data.indices.forEach((index, i) => { job.joints[index] = data.joints[i]; });
    if (--job.remaining === 0) { inFlight = undefined; job.resolve(job.joints); }
  });
  worker.addEventListener('error', () => {
    workerFailed = true;
    inFlight?.reject(new Error('The stereo matcher could not start.'));
    inFlight = undefined;
  });
});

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

const PROXIMAL_JOINTS = [6, 10, 14, 18];
const CONTROL_PATCHES = [...PALM_JOINTS, ...PROXIMAL_JOINTS];

function handPatches(landmarks, geometry) {
  const {width, height} = geometry;
  const center = palmCenter(landmarks);
  const centerRadius = Math.round(Math.max(4, Math.min(8, .13 * Math.hypot(
    (landmarks[5].x - landmarks[17].x) * width,
    (landmarks[5].y - landmarks[17].y) * height,
  ))));
  const patch = (point, radius) => {
    const x = Math.floor(point.x * width), y = Math.floor(point.y * height);
    return {x0: x - radius, x1: x + radius + 1, y0: y - radius, y1: y + radius + 1,
      depthScale: rayAtLandmark(geometry, point)[2]};
  };
  const interior = [center, ...[5, 17].map(i => ({
    x: .6 * center.x + .4 * landmarks[i].x,
    y: .6 * center.y + .4 * landmarks[i].y,
  }))];
  const indices = embedded ? CONTROL_PATCHES : landmarks.map((_, i) => i);
  return [...indices.map(i => patch(landmarks[i], 8)), ...interior.map(point => patch(point, centerRadius))];
}

const isDark = gray => {
  let bright = 0;
  for (let i = 0; i < gray.length; i += 29) if (gray[i] > 20) bright++;
  return bright < gray.length / 29 * .02;
};

async function track(color) {
  const bitmap = await createImageBitmap(color);
  return new Promise(resolve => {
    tracking = resolve;
    tracker.postMessage({type: 'frame', frame: bitmap, timestamp: performance.now()}, [bitmap]);
  });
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
    configureMatcher(geometry);
    cameraRevision++;
  }
  const { width, height, leftMap, rightMap } = geometry;
  // Start inference as soon as the wide image is ready. The right JPEG
  // decode, readback and rectification run concurrently with that work.
  const leftTask = (async () => {
    const pixels = await getPixels(images[0], leftMap, inputs[0]);
    const color = new ImageData(width, height);
    const left = new Uint8Array(width * height);
    rectifyRgba(pixels, leftMap, color.data, left);
    const dark = isDark(left);
    const wideFrameMs = performance.now() - startedAt;
    const trackingResult = trackerReady && !dark ? await track(color) : null;
    return { color, left, dark, trackingResult, wideFrameMs };
  })();
  const rightTask = (async () => {
    const pixels = await getPixels(images[1], rightMap, inputs[1]);
    const right = new Uint8Array(width * height);
    rectifyRgba(pixels, rightMap, null, right);
    return right;
  })();
  // A failed image must not allow the next poll to overwrite an outstanding
  // tracker callback from this pair.
  const [wideResult, rightResult] = await Promise.allSettled([leftTask, rightTask]);
  if (wideResult.status === 'rejected') throw wideResult.reason;
  if (rightResult.status === 'rejected') throw rightResult.reason;
  const {color, left, dark, trackingResult, wideFrameMs} = wideResult.value;
  const right = rightResult.value;
  const darkCamera = dark ? (metadata.left.camera || 'Left') : isDark(right) ? (metadata.right.camera || 'Right') : null;
  const landmarks = trackingResult?.landmarks?.[0] ?? null;
  const depth = embedded ? null : new Float32Array(width * height);
  let depthQuality = null;
  let stereoMs = null;
  let patches = null;
  if (!darkCamera && landmarks?.length === 21) {
    const regions = handPatches(landmarks, geometry);
    const stereoStart = performance.now();
    const jointDepths = await match(frameId, left, right, regions);
    stereoMs = performance.now() - stereoStart;
    if (depth) regions.forEach((region, i) => {
      if (jointDepths[i] == null) return;
      for (let y = Math.max(0, region.y0); y < Math.min(height, region.y1); y++)
        for (let x = Math.max(0, region.x0); x < Math.min(width, region.x1); x++) depth[y * width + x] = jointDepths[i];
    });
    const palmDepths = embedded ? jointDepths.slice(0, PALM_JOINTS.length) : PALM_JOINTS.map(i => jointDepths[i]);
    const proximalDepths = embedded ? jointDepths.slice(PALM_JOINTS.length, CONTROL_PATCHES.length)
      : PROXIMAL_JOINTS.map(i => jointDepths[i]);
    const interiorDepths = jointDepths.slice(embedded ? CONTROL_PATCHES.length : 21);
    patches = {palm: palmDepths, interior: interiorDepths, proximal: proximalDepths};
    depthQuality = consensusPalmDepth(palmDepths, interiorDepths, proximalDepths);
  }
  const handDepth = depthQuality?.meters ?? null;
  let position = null;
  if (handDepth != null && landmarks) {
    const [x, y, z] = rayAtLandmark(geometry, palmCenter(landmarks));
    if (z > 0) position = [-handDepth, x * handDepth / z, -y * handDepth / z];
  }
  if (window.parent !== window) {
    // The detector saw the rectified image. Rotate its predicted 3D wrist
    // and finger coordinates back to the same camera frame as translation.
    const physicalTracking = trackingResult && {
      ...trackingResult,
      world: trackingResult.world?.map(hand => hand.map(({x, y, z}) => {
        const [px, py, pz] = rectifiedToCamera(geometry, [x, y, z]);
        return {x: px, y: py, z: pz};
      })),
    };
    const {focalPx, baselineMeters, cx, cy, xAxis, yAxis, zAxis} = geometry;
    window.parent.postMessage({
      type: 'stereo-pose', trackingResult: physicalTracking, position, receivedAt, width, height,
      camera: {width, height, focalPx, baselineMeters, cx, cy, xAxis, yAxis, zAxis, revision: cameraRevision},
      patches,
      palmDepth: handDepth, depthQuality, stereoMs, darkCamera,
      receiverAgeMs, wideFrameMs, inferenceMs: trackingResult?.ms ?? null,
      processingMs: performance.now() - startedAt,
      captureToUploadMs: Number.isFinite(metadata.captureToUploadMs) ? metadata.captureToUploadMs : null,
      trackingStatus: !trackerReady ? 'tracker-starting' : !landmarks ? 'no-hand' : position ? 'tracked' : 'no-depth',
    }, 'http://127.0.0.1:8000');
  }
  current = { color, depth, landmarks };
  lastFrame = frameId;
  view.hidden = false;
  empty.hidden = true;
  schedulePaint();
  if (embedded) return;
  status.textContent = darkCamera ? `${darkCamera} camera image is too dark` : !trackerReady ? 'Loading hand tracker…' : !landmarks ? 'Show a hand to the cameras' : handDepth == null ? 'Hand tracked · depth unavailable' : `Hand depth: ${handDepth.toFixed(2)} m`;
  const id = metadata.hardwareIdentifier;
  const model = [metadata.model || 'Stereo pair', id && id !== metadata.model ? `(${id})` : null].filter(Boolean).join(' ');
  const cameras = [metadata.left.camera, metadata.right.camera].filter(Boolean).join(' + ');
  const baseline = (geometry.baselineMeters * 1000).toFixed(1) + ' mm baseline';
  details.textContent = [model, cameras, baseline, stereoMs == null ? null : `Stereo ${stereoMs.toFixed(1)} ms`,
    depthQuality && `${depthQuality.support}/${depthQuality.total} palm patches agree`, metadata.calibrationSource].filter(Boolean).join(' · ');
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
    let delay;
    try {
      const startedAt = performance.now();
      const query = lastFrame ? '?after=' + encodeURIComponent(lastFrame) + '&wait=240' : '?after=';
      const response = await fetch('/api/stereo/frame' + query, {
        cache: 'no-store', signal: AbortSignal.timeout(2500),
      });
      if (response.status === 200) {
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
