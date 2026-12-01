const EPSILON = 1e-8;
const INTRINSICS_REUSE_TOLERANCE = .125; // Source pixels, never relative to a previous frame.

const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];

function validateCamera(camera) {
  const { width, height, fx, fy, cx, cy } = camera ?? {};
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 2 || height < 2 ||
      ![fx, fy, cx, cy].every(Number.isFinite) || fx <= 0 || fy <= 0) {
    throw new Error('Camera intrinsics are missing or invalid.');
  }
}

const sameVector = (a, b) => a === b ||
  (Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every((v, i) => v === b[i]));

export function sameStereoRig(calibrated, observed) {
  return Boolean(calibrated && calibrated.source === observed.source &&
    calibrated.hardwareIdentifier === observed.hardwareIdentifier &&
    calibrated.left.camera === observed.left.camera && calibrated.right.camera === observed.right.camera &&
    sameVector(calibrated.translationMeters, observed.translationMeters) &&
    sameVector(calibrated.rightRotation, observed.rightRotation));
}

export function canReuseStereoGeometry(calibrated, observed) {
  if (!sameStereoRig(calibrated, observed)) return false;
  return ['left', 'right'].every(side => {
    const prior = calibrated[side], current = observed[side];
    return prior.width === current.width && prior.height === current.height &&
      ['fx', 'fy', 'cx', 'cy'].every(key => Math.abs(prior[key] - current[key]) < INTRINSICS_REUSE_TOLERANCE);
  });
}

function rotateAxes(axes, rotation) {
  if (rotation === undefined) return axes;
  if (!Array.isArray(rotation) || rotation.length !== 9 || !rotation.every(Number.isFinite)) {
    throw new Error('The right camera rotation is invalid.');
  }
  const rows = [rotation.slice(0, 3), rotation.slice(3, 6), rotation.slice(6, 9)];
  const rotationError = Math.max(...rows.map(row => Math.abs(dot(row, row) - 1)),
    Math.abs(dot(rows[0], rows[1])), Math.abs(dot(rows[0], rows[2])), Math.abs(dot(rows[1], rows[2])),
    Math.abs(dot(cross(rows[0], rows[1]), rows[2]) - 1));
  if (rotationError > .002) throw new Error('The right camera rotation must be rigid.');
  return axes.map(axis => rows.map(row => dot(row, axis)));
}

function projectedCorners(camera, xAxis, yAxis, zAxis) {
  const { width, height, fx, fy, cx, cy } = camera;
  return [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]].map(([u, v]) => {
    const ray = [(u - cx) / fx, (v - cy) / fy, 1];
    const z = dot(ray, zAxis);
    if (z <= EPSILON) throw new Error('Camera baseline is too close to the viewing direction.');
    return [dot(ray, xAxis) / z, dot(ray, yAxis) / z];
  });
}

function intersectViews(subject, clip) {
  let polygon = subject;
  for (let edge = 0; edge < clip.length && polygon.length; edge++) {
    const [ax, ay] = clip[edge];
    const [bx, by] = clip[(edge + 1) % clip.length];
    const distance = ([x, y]) => (bx - ax) * (y - ay) - (by - ay) * (x - ax);
    const next = [];
    let previous = polygon.at(-1);
    let previousDistance = distance(previous);
    for (const current of polygon) {
      const currentDistance = distance(current);
      if ((previousDistance >= 0) !== (currentDistance >= 0)) {
        const fraction = previousDistance / (previousDistance - currentDistance);
        next.push(previous.map((value, index) => value + fraction * (current[index] - value)));
      }
      if (currentDistance >= 0) next.push(current);
      previous = current;
      previousDistance = currentDistance;
    }
    polygon = next;
  }
  return polygon;
}

function createMap(camera, pixels) {
  return {
    sourceWidth: camera.width,
    sourceHeight: camera.height,
    offset: new Int32Array(pixels),
    mixX: new Float32Array(pixels),
    mixY: new Float32Array(pixels),
    valid: new Uint8Array(pixels),
  };
}

function mapSample(camera, map, i, rayX, rayY, rayZ) {
  if (rayZ <= EPSILON) return;
  const { width, height, fx, fy, cx, cy } = camera;
  const sourceX = cx + fx * rayX / rayZ;
  const sourceY = cy + fy * rayY / rayZ;
  if (sourceX < -EPSILON || sourceY < -EPSILON ||
      sourceX > width - 1 + EPSILON || sourceY > height - 1 + EPSILON) return;

  const x = Math.max(0, Math.min(width - 1, sourceX));
  const y = Math.max(0, Math.min(height - 1, sourceY));
  const x0 = Math.min(width - 2, Math.floor(x));
  const y0 = Math.min(height - 2, Math.floor(y));
  map.offset[i] = 4 * (y0 * width + x0);
  map.mixX[i] = x - x0;
  map.mixY[i] = y - y0;
  map.valid[i] = 1;
}

export function createStereoGeometry(metadata, { maxWidth = 480, maxHeight = 360 } = {}) {
  const { left, right, translationMeters, rightRotation } = metadata ?? {};
  validateCamera(left);
  validateCamera(right);
  if (!Array.isArray(translationMeters) || translationMeters.length !== 3 ||
      !translationMeters.every(Number.isFinite)) {
    throw new Error('The stereo baseline vector is missing or invalid.');
  }
  if (!Number.isInteger(maxWidth) || !Number.isInteger(maxHeight) || maxWidth < 2 || maxHeight < 2) {
    throw new Error('Rectified image limits must be integers of at least two pixels.');
  }

  const baselineMeters = Math.hypot(...translationMeters);
  if (baselineMeters <= EPSILON) throw new Error('The stereo baseline must be nonzero.');
  // Keep image-right pointing toward the left camera's image-right. A camera
  // on the other side of the wide lens reverses disparity, not the image.
  const direction = translationMeters[0] < 0 ? -1 : 1;
  const xAxis = translationMeters.map(value => direction * value / baselineMeters);
  const forward = [0, 0, 1];
  // A shared rotation puts the full baseline on the virtual x axis. The
  // virtual forward axis stays as close as possible to the physical forward axis.
  const yAxis = cross(forward, xAxis);
  const yLength = Math.hypot(...yAxis);
  if (yLength <= EPSILON) throw new Error('Camera baseline is too close to the viewing direction.');
  for (let i = 0; i < 3; i++) yAxis[i] /= yLength;
  const zAxis = cross(xAxis, yAxis);
  // Project the shared virtual camera axes in each camera's own coordinates.
  const [rightX, rightY, rightZ] = rotateAxes([xAxis, yAxis, zAxis], rightRotation);

  const overlap = intersectViews(
    projectedCorners(left, xAxis, yAxis, zAxis),
    projectedCorners(right, rightX, rightY, rightZ),
  );
  if (!overlap.length) throw new Error('The camera fields of view have no common forward area.');
  const xs = overlap.map(point => point[0]);
  const ys = overlap.map(point => point[1]);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const spanX = maxX - minX;
  const spanY = maxY - minY;
  if (spanX <= EPSILON || spanY <= EPSILON) throw new Error('The camera fields of view do not overlap.');

  const focalPx = Math.min((maxWidth - 1) / spanX, (maxHeight - 1) / spanY,
    Math.max(left.fx, left.fy, right.fx, right.fy));
  const width = 1 + Math.floor(spanX * focalPx + EPSILON);
  const height = 1 + Math.floor(spanY * focalPx + EPSILON);
  if (width < 2 || height < 2) throw new Error('The common camera field of view is too small.');
  const cx = (width - 1 - (minX + maxX) * focalPx) / 2;
  const cy = (height - 1 - (minY + maxY) * focalPx) / 2;

  const pixels = width * height;
  const leftMap = createMap(left, pixels);
  const rightMap = createMap(right, pixels);
  const depthScale = new Float32Array(pixels);
  for (let v = 0; v < height; v++) {
    const y = (v - cy) / focalPx;
    for (let u = 0; u < width; u++) {
      const x = (u - cx) / focalPx;
      const i = v * width + u;
      const rayZ = x * xAxis[2] + y * yAxis[2] + zAxis[2];
      if (rayZ <= EPSILON) continue;
      const rayX = x * xAxis[0] + y * yAxis[0] + zAxis[0];
      const rayY = x * xAxis[1] + y * yAxis[1] + zAxis[1];
      mapSample(left, leftMap, i, rayX, rayY, rayZ);
      mapSample(right, rightMap, i, x * rightX[0] + y * rightY[0] + rightZ[0],
        x * rightX[1] + y * rightY[1] + rightZ[1], x * rightX[2] + y * rightY[2] + rightZ[2]);
      // Convert fB/d on the virtual optical axis to physical left-camera Z.
      if (leftMap.valid[i]) depthScale[i] = rayZ;
    }
  }
  return { width, height, cx, cy, focalPx, baselineMeters, leftMap, rightMap, depthScale,
    xAxis, yAxis, zAxis, direction };
}

export function rectifiedToCamera({xAxis, yAxis, zAxis}, [x, y, z]) {
  return xAxis.map((value, i) => x * value + y * yAxis[i] + z * zAxis[i]);
}

export function rayAtLandmark(geometry, landmark) {
  const {width, height, cx, cy, focalPx} = geometry;
  return rectifiedToCamera(geometry, [
    (landmark.x * width - .5 - cx) / focalPx,
    (landmark.y * height - .5 - cy) / focalPx,
    1,
  ]);
}

export const PALM_JOINTS = [0, 5, 9, 13, 17];

export function palmCenter(landmarks) {
  return Object.fromEntries(['x', 'y'].map(axis => [axis,
    PALM_JOINTS.reduce((sum, i) => sum + landmarks[i][axis], 0) / PALM_JOINTS.length,
  ]));
}

export function consensusPalmDepth(joints, interior, proximalJoints = []) {
  const palm = depthConsensus(joints, interior, 4);
  if (palm !== undefined || !proximalJoints.length) return palm ?? null;
  // At close range the palm can be almost textureless while the nearby
  // finger joints still have distinct folds. Require three separate fingers.
  return depthConsensus(proximalJoints, [], 3) ?? null;
}

function depthConsensus(joints, interior, minimumScore) {
  const values = [
    ...joints.map(depth => ({depth, weight: 1})),
    ...interior.map(depth => ({depth, weight: 2})),
  ].filter(({depth}) => Number.isFinite(depth) && depth > 0).sort((a, b) => a.depth - b.depth);
  const clusters = values.map(({depth}) => {
    const tolerance = Math.max(.025, .13 * depth);
    const matches = values.filter(value => Math.abs(value.depth - depth) <= tolerance);
    return {depth, matches, score: matches.reduce((sum, value) => sum + value.weight, 0)};
  }).sort((a, b) => b.score - a.score);
  const best = clusters[0];
  // Insufficient support can use another set of patches. A conflicting
  // result must hold instead.
  if (!best || best.matches.length < 2 || best.score < minimumScore) return;
  // A second, similarly supported distance is typically background or an
  // occluded part of the hand. In this case there is no trusted depth.
  const competitor = clusters.find(cluster => cluster.matches.every(value => !best.matches.includes(value)));
  if (competitor && competitor.score >= best.score - 1) return null;
  let count = 0;
  const median = best.matches.find(value => (count += value.weight) >= best.score / 2).depth;
  return {
    meters: median,
    support: best.matches.length,
    total: joints.length + interior.length,
    spreadMeters: best.matches.at(-1).depth - best.matches[0].depth,
  };
}

export function rectifyRgba(sourceRgba, map, targetRgba, targetGray) {
  const { sourceWidth, sourceHeight, offset, mixX, mixY, valid } = map;
  const pixels = valid.length;
  if (sourceRgba.length !== sourceWidth * sourceHeight * 4 ||
      (targetRgba && targetRgba.length !== pixels * 4) ||
      (targetGray && targetGray.length !== pixels)) {
    throw new Error('Image buffers do not match the stereo geometry.');
  }
  const stride = sourceWidth * 4;
  for (let i = 0; i < pixels; i++) {
    if (!valid[i]) {
      if (targetRgba) targetRgba.fill(0, i * 4, i * 4 + 4);
      if (targetGray) targetGray[i] = 0;
      continue;
    }
    const x = mixX[i];
    const y = mixY[i];
    const w00 = (1 - x) * (1 - y);
    const w10 = x * (1 - y);
    const w01 = (1 - x) * y;
    const w11 = x * y;
    const start = offset[i];
    const below = start + stride;
    const r = w00 * sourceRgba[start] + w10 * sourceRgba[start + 4] +
      w01 * sourceRgba[below] + w11 * sourceRgba[below + 4];
    const g = w00 * sourceRgba[start + 1] + w10 * sourceRgba[start + 5] +
      w01 * sourceRgba[below + 1] + w11 * sourceRgba[below + 5];
    const b = w00 * sourceRgba[start + 2] + w10 * sourceRgba[start + 6] +
      w01 * sourceRgba[below + 2] + w11 * sourceRgba[below + 6];
    if (targetRgba) {
      targetRgba[i * 4] = r;
      targetRgba[i * 4 + 1] = g;
      targetRgba[i * 4 + 2] = b;
      targetRgba[i * 4 + 3] = 255;
    }
    if (targetGray) targetGray[i] = Math.round(.299 * r + .587 * g + .114 * b);
  }
}
