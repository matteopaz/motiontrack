const CENSUS_RADIUS = 2;
const AGGREGATE_RADIUS = 1;
const AGGREGATE_WIDTH = 2 * AGGREGATE_RADIUS + 1;
const BORDER = CENSUS_RADIUS + AGGREGATE_RADIUS;
const NO_COST = 0xffff;
const INVALID_PIXEL_COST = 256;
const MIN_TEXTURE_RANGE = 10;
const MAX_AGGREGATE_COST = AGGREGATE_WIDTH ** 2 * 8;

function census(image, valid, width, height, regions) {
  const descriptors = new Int32Array(image.length).fill(-1);
  const texture = new Uint8Array(image.length);
  const start = new Int32Array(height).fill(regions ? width : CENSUS_RADIUS);
  const end = new Int32Array(height).fill(regions ? 0 : width - CENSUS_RADIUS);
  if (regions) for (const {x0, x1, y0, y1} of regions) {
    for (let y = Math.max(CENSUS_RADIUS, y0); y < Math.min(height - CENSUS_RADIUS, y1); y++) {
      start[y] = Math.min(start[y], Math.max(CENSUS_RADIUS, x0));
      end[y] = Math.max(end[y], Math.min(width - CENSUS_RADIUS, x1));
    }
  }
  for (let y = CENSUS_RADIUS; y < height - CENSUS_RADIUS; y++) {
    for (let x = start[y]; x < end[y]; x++) {
      const index = y * width + x;
      const center = image[index];
      let descriptor = 0;
      let minimum = center;
      let maximum = center;
      let neighborhoodValid = true;
      for (let dy = -CENSUS_RADIUS; dy <= CENSUS_RADIUS; dy++) {
        for (let dx = -CENSUS_RADIUS; dx <= CENSUS_RADIUS; dx++) {
          const neighbor = index + dy * width + dx;
          const value = image[neighbor];
          if (valid && !valid[neighbor]) neighborhoodValid = false;
          // The center contributes a zero bit in both descriptors.
          descriptor = (descriptor << 1) | (value < center ? 1 : 0);
          if (value < minimum) minimum = value;
          if (value > maximum) maximum = value;
        }
      }
      if (neighborhoodValid) {
        descriptors[index] = descriptor;
        texture[index] = maximum - minimum;
      }
    }
  }
  return { descriptors, texture };
}

function hamming(a, b) {
  let bits = a ^ b;
  bits -= (bits >>> 1) & 0x55555555;
  bits = (bits & 0x33333333) + ((bits >>> 2) & 0x33333333);
  bits = (bits + (bits >>> 4)) & 0x0f0f0f0f;
  return (bits * 0x01010101) >>> 24;
}

function isGrayImage(image, size) {
  return (image instanceof Uint8Array || image instanceof Uint8ClampedArray)
    && image.length === size;
}

export function computeStereoDepth({
  width, height, left, right, focalPx, baselineMeters,
  axis = 'x', direction = 1, maxDisparity, depthScale,
  leftValid, rightValid, leftMask, rightMask, roi, regions,
}) {
  const size = width * height;
  leftValid ??= leftMask;
  rightValid ??= rightMask;
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1
    || !isGrayImage(left, size) || !isGrayImage(right, size)
    || (leftValid != null && !isGrayImage(leftValid, size))
    || (rightValid != null && !isGrayImage(rightValid, size))
    || (depthScale != null && (!(depthScale instanceof Float32Array) || depthScale.length !== size))) {
    throw new TypeError('Stereo frames and optional validity/depth maps must match their dimensions.');
  }
  if (!Number.isFinite(focalPx) || focalPx <= 0 || !Number.isFinite(baselineMeters)
    || baselineMeters <= 0 || (axis !== 'x' && axis !== 'y')
    || (direction !== 1 && direction !== -1)
    || (maxDisparity != null && (!Number.isInteger(maxDisparity) || maxDisparity < 0))) {
    throw new RangeError('Invalid stereo camera geometry or disparity range.');
  }

  const depth = new Float32Array(size);
  let regionMask;
  if (regions) {
    regionMask = new Uint8Array(size);
    for (const region of regions) {
      if (![region.x0, region.x1, region.y0, region.y1].every(Number.isFinite)) throw new TypeError('Invalid stereo patch.');
      for (let y = Math.max(0, Math.floor(region.y0)); y < Math.min(height, Math.ceil(region.y1)); y++)
        regionMask.fill(1, y * width + Math.max(0, Math.floor(region.x0)), y * width + Math.min(width, Math.max(0, Math.ceil(region.x1))));
    }
  }
  const availableDisparity = (axis === 'x' ? width : height) - 2 * BORDER - 1;
  const limit = Math.min(maxDisparity ?? Infinity, availableDisparity);
  if (width <= 2 * BORDER || height <= 2 * BORDER || limit < 0) return depth;

  const rowMin = new Int32Array(height).fill(width);
  const rowMax = new Int32Array(height).fill(-1);
  if (regionMask) {
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
      if (regionMask[y * width + x]) { rowMin[y] = Math.min(rowMin[y], x); rowMax[y] = x; }
    }
  }
  const leftCensus = census(left, leftValid, width, height);
  const rightCensus = census(right, rightValid, width, height);
  const leftDescriptors = leftCensus.descriptors;
  const rightDescriptors = rightCensus.descriptors;
  const disparityStride = direction * (axis === 'x' ? 1 : width);
  const focalTimesBaseline = focalPx * baselineMeters;
  const bestCost = new Uint16Array(size).fill(NO_COST);
  const secondCost = new Uint16Array(size).fill(NO_COST);
  const bestDisparity = new Int32Array(size).fill(-1);
  const minimumBeforeBest = new Uint16Array(size).fill(NO_COST);
  const lowerCost = new Uint16Array(size).fill(NO_COST);
  const upperCost = new Uint16Array(size).fill(NO_COST);
  const previousCost = new Uint16Array(size).fill(NO_COST);
  const reverseCost = new Uint16Array(size).fill(NO_COST);
  const reverseDisparity = new Int32Array(size).fill(-1);
  const rowCost = new Uint16Array(width);
  const horizontalCost = new Uint16Array(size);
  const firstDisparity = -1;
  const lastDisparity = Math.min(limit + 1, availableDisparity);

  // Keep one extra hypothesis on either side of the output range. A
  // half-pixel match can be positive even when its integer minimum is zero.
  for (let disparity = firstDisparity; disparity <= lastDisparity; disparity++) {
    const displacement = direction * disparity;
    const shiftX = axis === 'x' ? displacement : 0;
    const shiftY = axis === 'y' ? displacement : 0;
    const shift = shiftX + shiftY * width;
    const minX = CENSUS_RADIUS + Math.max(shiftX, 0);
    const maxX = width - CENSUS_RADIUS + Math.min(shiftX, 0);
    const minY = CENSUS_RADIUS + Math.max(shiftY, 0);
    const maxY = height - CENSUS_RADIUS + Math.min(shiftY, 0);

    for (let y = minY; y < maxY; y++) {
      const row = y * width;
      let startX = minX, endX = maxX;
      if (regionMask) {
        let lo = width, hi = -1;
        for (let yy = Math.max(0, y - 1); yy <= Math.min(height - 1, y + 1); yy++) {
          lo = Math.min(lo, rowMin[yy]); hi = Math.max(hi, rowMax[yy]);
        }
        if (hi < 0) continue;
        startX = Math.max(minX, lo - 2); endX = Math.min(maxX, hi + 3);
      }
      let sum = 0;
      for (let x = startX; x < endX; x++) {
        const index = row + x;
        const a = leftDescriptors[index];
        const b = rightDescriptors[index - shift];
        const cost = a < 0 || b < 0 ? INVALID_PIXEL_COST : hamming(a, b);
        rowCost[x] = cost;
        sum += cost;
        if (x >= startX + AGGREGATE_WIDTH) sum -= rowCost[x - AGGREGATE_WIDTH];
        if (x >= startX + AGGREGATE_WIDTH - 1) horizontalCost[index - AGGREGATE_RADIUS] = sum;
      }
    }

    for (let y = minY + 1; y < maxY - 1; y++) {
      if (roi && (y < roi.y0 || y >= roi.y1)) continue;
      if (regionMask && rowMax[y] < 0) continue;
      const startX = Math.max(minX + 1, roi ? Math.floor(roi.x0) : 0, regionMask ? rowMin[y] : 0);
      const endX = Math.min(maxX - 1, roi ? Math.ceil(roi.x1) : width, regionMask ? rowMax[y] + 1 : width);
      for (let index = y * width + startX; index < y * width + endX; index++) {
        if (regionMask && !regionMask[index]) continue;
        const cost = horizontalCost[index - width] + horizontalCost[index]
          + horizontalCost[index + width];
        const currentBest = bestDisparity[index];
        if (cost >= INVALID_PIXEL_COST) {
          previousCost[index] = NO_COST;
          continue;
        }
        if (bestCost[index] < NO_COST && currentBest === disparity - 1) upperCost[index] = cost;
        if (disparity >= 0 && disparity <= limit && cost < bestCost[index]) {
          // Ignore the immediate neighbors for uniqueness. They describe the
          // same minimum and are used by the subpixel fit.
          secondCost[index] = bestCost[index] < NO_COST && currentBest === disparity - 1
            ? minimumBeforeBest[index] : bestCost[index];
          minimumBeforeBest[index] = bestCost[index];
          bestCost[index] = cost;
          bestDisparity[index] = disparity;
          lowerCost[index] = previousCost[index];
          upperCost[index] = NO_COST;
        } else if (bestCost[index] < NO_COST && disparity >= currentBest + 2 && cost < secondCost[index]) {
          secondCost[index] = cost;
        }
        previousCost[index] = cost;

        // The aggregated cost is symmetric, so one cost volume serves both views.
        const rightIndex = index - shift;
        if (disparity >= 0 && disparity <= limit && cost < reverseCost[rightIndex]) {
          reverseCost[rightIndex] = cost;
          reverseDisparity[rightIndex] = disparity;
        }
      }
    }
  }

  for (let index = 0; index < size; index++) {
    const disparity = bestDisparity[index];
    const cost = bestCost[index];
    if (disparity < 0 || cost > MAX_AGGREGATE_COST
      || secondCost[index] - cost <= 2 + 0.1 * cost
      || leftCensus.texture[index] < MIN_TEXTURE_RANGE) continue;

    const rightIndex = index - disparityStride * disparity;
    if (rightCensus.texture[rightIndex] < MIN_TEXTURE_RANGE
      || Math.abs(reverseDisparity[rightIndex] - disparity) > 1) continue;

    const before = lowerCost[index];
    const after = upperCost[index];
    const curvature = before + after - 2 * cost;
    const adjustment = cost > 0 && before >= cost && after >= cost
      && before < NO_COST && after < NO_COST && curvature > 0
      ? (before - after) / (2 * curvature) : 0;
    const refinedDisparity = disparity + adjustment;
    if (refinedDisparity <= 0) continue;
    const scale = depthScale ? depthScale[index] : 1;
    const meters = Math.fround(focalTimesBaseline * scale / refinedDisparity);
    if (meters > 0 && meters < 1) depth[index] = meters;
  }
  return depth;
}

// Fit one disparity per textured patch. Search a small vertical band for
// residual alignment error between the wide and ultrawide images.
export function computeJointDepths({width, height, left, right, leftValid, rightValid,
  focalPx, baselineMeters, depthScale, regions, direction = 1, verticalTolerance = 0,
  minDepth = .10, maxDepth = 1.5}) {
  const patches = regions.map(region => {
    const x0 = Math.max(CENSUS_RADIUS, Math.floor(region.x0));
    const x1 = Math.min(width - CENSUS_RADIUS, Math.ceil(region.x1));
    const y0 = Math.max(CENSUS_RADIUS, Math.floor(region.y0));
    const y1 = Math.min(height - CENSUS_RADIUS, Math.ceil(region.y1));
    if (x1 <= x0 || y1 <= y0) return null;
    const x = Math.floor((x0 + x1) / 2), y = Math.floor((y0 + y1) / 2);
    const scale = region.depthScale ?? depthScale?.[y * width + x] ?? 1;
    const depthProduct = focalPx * baselineMeters * scale;
    if (!Number.isFinite(depthProduct) || depthProduct <= 0) return null;
    const edge = direction > 0 ? x0 - CENSUS_RADIUS : width - CENSUS_RADIUS - x1;
    const limit = Math.min(edge, Math.ceil(depthProduct / minDepth) + 1);
    return {x0, x1, y0, y1, limit, depthProduct};
  });
  const validPatches = patches.filter(Boolean);
  const a = census(left, leftValid, width, height, validPatches);
  const b = census(right, rightValid, width, height, validPatches.map(patch => ({
    x0: patch.x0 - (direction > 0 ? patch.limit : 0),
    x1: patch.x1 + (direction < 0 ? patch.limit : 0),
    y0: patch.y0 - verticalTolerance, y1: patch.y1 + verticalTolerance,
  })));
  return patches.map(patch => {
    if (!patch || patch.limit < 2) return null;
    const {x0, x1, y0, y1, limit, depthProduct} = patch;
    const points = [];
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
      const i = y * width + x;
      if (a.descriptors[i] >= 0 && a.texture[i] >= MIN_TEXTURE_RANGE) points.push(i);
    }
    if (points.length < 25) return null;
    const minSupport = Math.ceil(points.length * .85);
    const rows = [];
    const minima = new Float64Array(limit + 1).fill(Infinity);
    let bestDisparity = 0;
    let bestRow = 0;
    let bestCost = Infinity;
    for (let dy = -verticalTolerance; dy <= verticalTolerance; dy++) {
      const costs = new Float64Array(limit + 1).fill(Infinity);
      rows.push(costs);
      for (let d = 0; d <= limit; d++) {
        let sum = 0, support = 0;
        const shift = dy * width - direction * d;
        for (const i of points) {
          const j = i + shift;
          const descriptor = b.descriptors[j] ?? -1;
          if (descriptor >= 0 && b.texture[j] >= MIN_TEXTURE_RANGE) {
            sum += hamming(a.descriptors[i], descriptor);
            support++;
          } else {
            sum += 12;
          }
        }
        if (support < minSupport) continue;
        const cost = sum / points.length + .20 * Math.abs(dy);
        costs[d] = cost;
        minima[d] = Math.min(minima[d], cost);
        if (cost < bestCost) {
          bestCost = cost;
          bestDisparity = d;
          bestRow = rows.length - 1;
        }
      }
    }
    // A zero-disparity background must win and be rejected as out of range,
    // rather than forcing another candidate to masquerade as the hand.
    if (bestDisparity === 0 || bestDisparity === limit || bestCost > 7.5) return null;
    let second = Infinity;
    for (let d = 0; d <= limit; d++)
      if (Math.abs(d - bestDisparity) > 1) second = Math.min(second, minima[d]);
    if (!Number.isFinite(second) || second - bestCost <= Math.max(.30, bestCost * .08)) return null;
    const lo = rows[bestRow][bestDisparity - 1], hi = rows[bestRow][bestDisparity + 1];
    const curvature = lo + hi - 2 * bestCost;
    const adjustment = bestCost > 0 && Number.isFinite(curvature) && curvature > 0
      ? (lo - hi) / (2 * curvature) : 0;
    const meters = depthProduct / (bestDisparity + adjustment);
    return meters >= minDepth && meters < maxDepth ? meters : null;
  });
}

if (typeof WorkerGlobalScope !== 'undefined' && self instanceof WorkerGlobalScope) {
  let jointGeometry;
  self.onmessage = ({ data }) => {
    const request = data ?? {};
    const { id, width, height } = request;
    try {
      if (request.type === 'geometry') {
        jointGeometry = request.geometry;
      } else if (request.jointPatches) {
        self.postMessage({ id, joints: computeJointDepths({ ...jointGeometry, ...request }), indices: request.indices });
      } else {
        const depth = computeStereoDepth(request);
        self.postMessage({ id, width, height, depth }, [depth.buffer]);
      }
    } catch (error) {
      self.postMessage({ id, error: error.message });
    }
  };
}
