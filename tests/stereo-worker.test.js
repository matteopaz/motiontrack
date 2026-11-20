import test from 'node:test';
import assert from 'node:assert/strict';
import { computeStereoDepth, computeJointDepths } from '../web/stereo-worker.js';

function shiftedPair(axis, direction, disparity) {
  const width = 48;
  const height = 42;
  const left = new Uint8Array(width * height);
  const right = new Uint8Array(left.length);
  let random = 17;
  for (let index = 0; index < left.length; index++) {
    random = (Math.imul(1664525, random) + 1013904223) >>> 0;
    left[index] = (random >>> 25) + 16;
  }
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const sourceX = x + (axis === 'x' ? direction * disparity : 0);
      const sourceY = y + (axis === 'y' ? direction * disparity : 0);
      if (sourceX >= 0 && sourceX < width && sourceY >= 0 && sourceY < height) {
        right[y * width + x] = left[sourceY * width + sourceX] + 24;
      }
    }
  }
  return { width, height, left, right, axis, direction };
}

test('recovers metric depth with either epipolar axis and direction', () => {
  for (const axis of ['x', 'y']) {
    for (const direction of [-1, 1]) {
      const frames = shiftedPair(axis, direction, 6);
      const depth = computeStereoDepth({ ...frames, focalPx: 120, baselineMeters: 0.025 });
      const interior = [];
      for (let y = 10; y < frames.height - 10; y++) {
        for (let x = 10; x < frames.width - 10; x++) interior.push(depth[y * frames.width + x]);
      }
      assert.ok(interior.filter(value => value === 0.5).length / interior.length > 0.98);
    }
  }
});

test('rejects exact one meter, farther, textureless, and masked matches', () => {
  const frames = shiftedPair('x', 1, 6);
  const center = 22 * frames.width + 24;
  const geometry = { focalPx: 120, baselineMeters: 0.05 };
  assert.equal(computeStereoDepth({ ...frames, ...geometry })[center], 0);
  assert.equal(computeStereoDepth({ ...frames, ...geometry, baselineMeters: 0.06 })[center], 0);
  const depthScale = new Float32Array(frames.left.length).fill(0.75);
  assert.equal(computeStereoDepth({ ...frames, ...geometry, depthScale })[center], 0.75);
  const leftValid = new Uint8Array(frames.left.length).fill(1);
  leftValid[center - 3] = 0;
  assert.equal(computeStereoDepth({ ...frames, ...geometry, depthScale, leftValid })[center], 0);
  frames.left.fill(80);
  frames.right.fill(80);
  assert.ok(computeStereoDepth({ ...frames, ...geometry }).every(value => value === 0));
});

test('refines a fractional correspondence with classical subpixel fitting', () => {
  const width = 64;
  const height = 48;
  const disparity = 6.4;
  const left = new Uint8Array(width * height);
  const right = new Uint8Array(left.length);
  const pattern = (x, y) => 128 + 26 * Math.sin(0.74 * x + 0.24 * y)
    + 23 * Math.sin(0.43 * x - 1.39 * y) + 24 * Math.cos(0.97 * x + 0.36 * y)
    + 18 * Math.sin(0.36 * x - 0.68 * y) + 15 * Math.cos(2.22 * x + 0.59 * y);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      left[y * width + x] = Math.round(pattern(x, y));
      right[y * width + x] = Math.round(pattern(x + disparity, y));
    }
  }
  const depth = computeStereoDepth({
    width, height, left, right, focalPx: 128, baselineMeters: 0.025, maxDisparity: 12,
  });
  const interior = [];
  for (let y = 10; y < height - 10; y++) {
    for (let x = 15; x < width - 10; x++) interior.push(depth[y * width + x]);
  }
  interior.sort((a, b) => a - b);
  assert.ok(Math.abs(interior[Math.floor(interior.length / 2)] - 0.5) < 0.02);
});

test('joint patches constrain output while preserving a known correspondence', () => {
  const frames = shiftedPair('x', 1, 6);
  const regions = [{x0: 20, x1: 29, y0: 17, y1: 26}, {x0: 33, x1: 38, y0: 28, y1: 33}];
  const depth = computeStereoDepth({ ...frames, focalPx: 120, baselineMeters: 0.025, regions });
  assert.equal(depth[21 * frames.width + 24], 0.5);
  assert.equal(depth[30 * frames.width + 35], 0.5);
  assert.equal(depth[15 * frames.width + 24], 0);
  assert.equal(depth[21 * frames.width + 30], 0);
});

test('horizontal row partitions reproduce a single joint-patch match', () => {
  const frames = shiftedPair('x', 1, 6);
  const regions = [{x0: 15, x1: 32, y0: 12, y1: 32}];
  const args = {...frames, focalPx: 120, baselineMeters: 0.025, regions};
  const whole = computeStereoDepth(args);
  const merged = new Float32Array(whole.length);
  for (const [y0, y1] of [[0, 21], [21, frames.height]]) {
    const part = computeStereoDepth({...args, regions: regions.map(r => ({...r, y0: Math.max(y0, r.y0), y1: Math.min(y1, r.y1)}))});
    for (let i = 0; i < part.length; i++) if (part[i]) merged[i] = part[i];
  }
  assert.deepEqual(merged, whole);
});


test('joint patches return one disparity-based depth and reject textureless patches', () => {
  const frames = shiftedPair('x', 1, 6);
  const regions = [{x0: 16, x1: 33, y0: 12, y1: 29}];
  const options = {...frames, focalPx: 120, baselineMeters: 0.025, regions};
  const [depth] = computeJointDepths(options);
  assert.ok(Math.abs(depth - 0.5) < 0.02);
  frames.left.fill(80);
  assert.equal(computeJointDepths(options)[0], null);
});

test('joint matching handles reverse disparity and residual vertical misalignment', () => {
  const frames = shiftedPair('x', -1, 6);
  const shiftedRight = new Uint8Array(frames.right.length);
  shiftedRight.set(frames.right.subarray(0, -frames.width), frames.width);
  const regions = [{x0: 16, x1: 33, y0: 12, y1: 29}];
  const options = {...frames, right: shiftedRight, focalPx: 120, baselineMeters: .025,
    verticalTolerance: 2, regions};
  assert.ok(Math.abs(computeJointDepths(options)[0] - .5) < .02);
  assert.equal(computeJointDepths({...options, right: frames.left})[0], null);
});
