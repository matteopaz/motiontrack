import test from 'node:test';
import assert from 'node:assert/strict';
import { canReuseStereoGeometry, consensusPalmDepth, createStereoGeometry, rayAtLandmark, rectifyRgba, sameStereoRig } from '../web/stereo-geometry.js';

const camera = { width: 9, height: 7, fx: 8, fy: 8, cx: 4, cy: 3 };

test('geometry reuse ignores calibration jitter without accumulating drift', () => {
  const reference = {left: camera, right: camera, translationMeters: [.0193, 0, 0], source: 'live'};
  const next = fx => ({...reference, left: {...camera, fx}});
  assert.equal(canReuseStereoGeometry(reference, next(camera.fx + .07)), true);
  assert.equal(canReuseStereoGeometry(reference, next(camera.fx + .14)), false);
  assert.equal(sameStereoRig(reference, next(camera.fx + .14)), true);
  assert.equal(canReuseStereoGeometry(reference, {...reference, source: 'spatial-video'}), false);
  assert.equal(canReuseStereoGeometry(reference, {...reference, translationMeters: [.02, 0, 0]}), false);
  assert.equal(canReuseStereoGeometry(reference, {...reference, right: {...camera, width: 10}}), false);
});

test('factory rotation rectifies the right camera and invalidates maps when it changes', () => {
  const intrinsics = { width: 320, height: 240, fx: 250, fy: 250, cx: 159.5, cy: 119.5 };
  const angle = .04, cos = Math.cos(angle), sin = Math.sin(angle);
  const rightRotation = [1, 0, 0, 0, cos, -sin, 0, sin, cos];
  const metadata = { left: intrinsics, right: intrinsics, translationMeters: [.0193, 0, 0] };
  const rotated = { ...metadata, rightRotation };
  const geometry = createStereoGeometry(rotated);
  const { width, height, focalPx, cx, cy, leftMap, rightMap } = geometry;
  const x = Math.floor(width / 2), y = Math.floor(height / 2);
  const disparity = 10;
  assert.equal(leftMap.valid[y * width + x], 1);
  assert.equal(rightMap.valid[y * width + x - disparity], 1);
  const [leftU, leftV] = sourcePoint(leftMap, y * width + x);
  const [rightU, rightV] = sourcePoint(rightMap, y * width + x - disparity);
  const rayY = (y - cy) / focalPx;
  const rayZ = sin * rayY + cos;
  const rightRayX = (x - cx - disparity) / focalPx;
  assert.ok(Math.abs(rightU - (intrinsics.cx + intrinsics.fx * rightRayX / rayZ)) < 1e-6);
  assert.ok(Math.abs(rightV - (intrinsics.cy + intrinsics.fy * (cos * rayY - sin) / rayZ)) < 1e-6);
  assert.ok(Math.abs(rightV - leftV) > 8);
  assert.ok(Math.abs(leftU - (intrinsics.cx + intrinsics.fx * (x - cx) / focalPx)) < 1e-6);
  assert.equal(sameStereoRig(metadata, rotated), false);
  assert.equal(canReuseStereoGeometry(rotated, {...rotated, rightRotation: [...rightRotation]}), true);
  assert.throws(() => createStereoGeometry({...rotated, rightRotation: rightRotation.map(v => -v)}), /rigid/);
});

function sourcePoint(map, index) {
  const pixel = map.offset[index] / 4;
  return [
    pixel % map.sourceWidth + map.mixX[index],
    Math.floor(pixel / map.sourceWidth) + map.mixY[index],
  ];
}

test('a horizontal baseline and identical intrinsics preserve RGB and depth axes', () => {
  const geometry = createStereoGeometry({ left: camera, right: camera, translationMeters: [0.02, 0, 0] });
  assert.equal(geometry.width, camera.width);
  assert.equal(geometry.height, camera.height);
  assert.equal(geometry.focalPx, camera.fx);
  assert.ok(geometry.leftMap.valid.every(value => value === 1));
  assert.ok(geometry.depthScale.every(value => value === 1));

  const source = new Uint8ClampedArray(camera.width * camera.height * 4);
  for (let i = 0; i < source.length; i += 4) source.set([i % 255, 50, 120, 255], i);
  const target = new Uint8ClampedArray(source.length);
  const gray = new Uint8Array(source.length / 4);
  rectifyRgba(source, geometry.leftMap, target, gray);
  assert.deepEqual(target, source);
  assert.equal(gray[0], Math.round(0.587 * 50 + 0.114 * 120));
});

test('a tilted baseline and different focal lengths map to one epipolar scanline', () => {
  const left = { width: 151, height: 113, fx: 102, fy: 106, cx: 76, cy: 55 };
  const right = { width: 170, height: 119, fx: 132, fy: 127, cx: 83, cy: 63 };
  const translationMeters = [0.018, 0.012, -0.002];
  const { width, height, leftMap, rightMap, focalPx, baselineMeters, depthScale } =
    createStereoGeometry({ left, right, translationMeters });
  const leftIndex = Math.floor(height / 2) * width + Math.floor(width / 2);
  const disparity = 7;
  const rightIndex = leftIndex - disparity;
  assert.equal(leftMap.valid[leftIndex], 1);
  assert.equal(rightMap.valid[rightIndex], 1);
  assert.ok(leftMap.valid.some(value => value === 0));
  assert.ok(rightMap.valid.some(value => value === 0));
  const [u, v] = sourcePoint(leftMap, leftIndex);
  const rectifiedZ = focalPx * baselineMeters / disparity;
  const leftZ = rectifiedZ * depthScale[leftIndex];
  assert.ok(Math.abs(leftZ - rectifiedZ) > 1e-5);
  const rightX = (u - left.cx) * leftZ / left.fx - translationMeters[0];
  const rightY = (v - left.cy) * leftZ / left.fy - translationMeters[1];
  const rightZ = leftZ - translationMeters[2];
  const [rightU, rightV] = sourcePoint(rightMap, rightIndex);
  assert.ok(Math.abs(rightU - (right.cx + right.fx * rightX / rightZ)) < 1e-5);
  assert.ok(Math.abs(rightV - (right.cy + right.fy * rightY / rightZ)) < 1e-5);
});

test('degenerate intrinsics and baselines fail before mapping images', () => {
  assert.throws(() => createStereoGeometry({ left: { ...camera, fx: 0 }, right: camera }), /intrinsics/);
  assert.throws(() => createStereoGeometry({ left: camera, right: camera, translationMeters: [0, 0, 0] }), /nonzero/);
  assert.throws(() => createStereoGeometry({ left: camera, right: camera, translationMeters: [0, 0, 0.02] }), /viewing direction/);
});

test('a second lens on the image-left side keeps the operator upright', () => {
  const geometry = createStereoGeometry({left: camera, right: camera, translationMeters: [-.02, 0, 0]});
  assert.equal(geometry.direction, -1);
  assert.ok(geometry.xAxis[0] > 0 && geometry.yAxis[1] > 0);
  assert.deepEqual(sourcePoint(geometry.leftMap, 0), [0, 0]);
  assert.deepEqual(rayAtLandmark(geometry, {x: .5, y: .5}), [0, 0, 1]);
});

test('the palm estimate prefers supported interior patches and rejects conflicting depth groups', () => {
  const agreeing = consensusPalmDepth([.90, .42, null, .43, .83], [.41, .42, null]);
  assert.equal(agreeing.meters, .42);
  assert.equal(agreeing.support, 4);
  assert.equal(consensusPalmDepth([.90, .91, .43, .44, null], [.45, .92, null]), null);
  assert.equal(consensusPalmDepth([null, null, .35, null, null], [null, null, null]), null);
  assert.equal(consensusPalmDepth([null, .6], [], [.59, .61, .60, null]).meters, .60);
  assert.equal(consensusPalmDepth([null, .6], [], [.59, .61, null, null]), null);
  assert.equal(consensusPalmDepth([.90, .91, .43, .44, null], [.45, .92, null], [.59, .61, .60]), null);
});
