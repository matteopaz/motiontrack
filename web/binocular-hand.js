// All fits enter in the same rectified camera axes. Positions remain in meters.
import {PALM_JOINTS, rectifiedToCamera} from './stereo-geometry.js';
import {computeJointDepths} from './stereo-worker.js';

const keys = ['x', 'y', 'z'];
const finitePoint = p => p && keys.every(k => Number.isFinite(p[k]));
const visible = p => p && [p.x, p.y].every(v => v >= .015 && v <= .985);
const median = values => values.toSorted((a, b) => a - b)[Math.floor(values.length / 2)];
const distance = (a, b) => Math.hypot(...keys.map(k => a[k] - b[k]));

function palmNormal(world) {
  const across = keys.map(k => world[5][k] - world[17][k]);
  const along = keys.map(k => [5,9,13,17].reduce((sum,i) => sum + world[i][k],0)/4 - world[0][k]);
  const [x,y,z] = across, [u,v,w] = along;
  const normal = [y*w-z*v,z*u-x*w,x*v-y*u];
  const area = Math.hypot(...normal);
  if (Math.hypot(...along) < .035 || area < .55*Math.hypot(...across)*Math.hypot(...along)) return null;
  return normal.map(n => n/area);
}

export function skeleton(result) {
  const image = result?.landmarks?.[0], world = result?.world?.[0];
  const label = result?.handedness?.[0]?.[0];
  if (!['Left','Right'].includes(label?.categoryName) || !(label.score >= .74) ||
      image?.length !== 21 || world?.length !== 21 || !world.every(finitePoint) ||
      !PALM_JOINTS.every(i => visible(image[i]))) return null;
  const width = distance(world[5], world[17]);
  if (!(width > .035 && width < .125)) return null;
  return {image, world, label, width};
}

const relative = (view, i, k) => view.world[i][k] - view.world[0][k];

// A crop shared by the cameras preserves epipolar lines. Mirror BOTH input images for
// negative disparity so the network always expects its match to the left.
export function networkInput(reference, other, view, g, direction) {
  const {width, height} = g;
  const xs = PALM_JOINTS.map(i => view.image[i].x * width);
  const ys = PALM_JOINTS.map(i => view.image[i].y * height);
  const span = Math.min(width, Math.max(96, 2.5 * (Math.max(...xs) - Math.min(...xs)),
    3 * (Math.max(...ys) - Math.min(...ys)), 2.5 * g.focalPx * g.baselineMeters / .16));
  const scale = span / 160;
  const x0 = Math.max(0, Math.min(width - span, median(xs) - span * .5));
  const y0 = Math.max(0, Math.min(height - scale * 120, median(ys) - scale * 60));
  const bytes = new Uint8Array(2 * 160 * 120);
  for (let y = 0; y < 120; y++) {
    const row = Math.min(height - 1, Math.floor(y0 + (y + .5) * scale)) * width;
    for (let x = 0; x < 160; x++) {
      const u = direction === 1 ? x : 159 - x;
      const index = row + Math.min(width - 1, Math.floor(x0 + (u + .5) * scale));
      bytes[y * 160 + x] = reference[index];
      bytes[(120 + y) * 160 + x] = other[index];
    }
  }
  return {bytes, scale, x0, y0, direction};
}

export function depthSampler(disparity, crop, g) {
  return p => {
    const u = Math.floor((p.x * g.width - crop.x0) / crop.scale);
    const v = Math.floor((p.y * g.height - crop.y0) / crop.scale);
    if (u < 2 || u >= 158 || v < 2 || v >= 118) return null;
    const col = crop.direction === 1 ? u : 159 - u;
    const values = [];
    for (let y = v - 1; y <= v + 1; y++) for (let x = col - 1; x <= col + 1; x++) {
      const d = disparity[y * 160 + x] * crop.scale;
      if (Number.isFinite(d) && d > 1) values.push(d);
    }
    if (values.length < 7) return null;
    const d = median(values);
    if (median(values.map(v => Math.abs(v - d))) > .08 * d) return null;
    // A valid pixel in one image may map into the black rectification border in the other.
    const x = Math.floor(p.x * g.width), y = Math.floor(p.y * g.height);
    const mate = Math.round(x - crop.direction * d);
    const refMap = crop.direction === g.direction ? g.leftMap : g.rightMap;
    const matchMap = crop.direction === g.direction ? g.rightMap : g.leftMap;
    if (mate < 0 || mate >= g.width || !refMap.valid[y*g.width+x] || !matchMap.valid[y*g.width+mate]) return null;
    return g.focalPx * g.baselineMeters / d;
  };
}

function palmDepthSites(view) {
  const wrist = view.image[0];
  return [5,9,13,17].flatMap(i => [.38,.72].map(part => ({
    x:wrist.x + part*(view.image[i].x-wrist.x),
    y:wrist.y + part*(view.image[i].y-wrist.y), i, part,
  })));
}

// When the dense model is busy, measure the same palm sites directly in the current pair.
export function patchDepthSampler(view, reference, other, g, rightReference) {
  const regions = palmDepthSites(view).map(site => {
    const x = Math.floor(site.x * g.width), y = Math.floor(site.y * g.height);
    return {x0:x-4, x1:x+5, y0:y-4, y1:y+5};
  });
  const depths = computeJointDepths({
    width:g.width, height:g.height, focalPx:g.focalPx, baselineMeters:g.baselineMeters,
    left:reference, right:other, leftValid:(rightReference ? g.rightMap : g.leftMap).valid,
    rightValid:(rightReference ? g.leftMap : g.rightMap).valid, regions,
    direction:g.direction * (rightReference ? -1 : 1), verticalTolerance:1, minDepth:.13, maxDepth:1.35,
  });
  return (_site, index) => depths[index];
}

// Estimate wrist depth at multiple locations INSIDE the palm. Each site votes for the
// wrist using the fitted skeleton's relative Z; curling or rotating does not move the pivot.
export function fuseHand(ref, mate, rightReference, g, depthAt) {
  if (!ref || (mate && ref.label.categoryName !== mate.label.categoryName)) return null;
  const direction = g.direction * (rightReference ? -1 : 1);
  const normal = palmNormal(ref.world);
  if (!normal) return null;
  if (mate) {
    const other = palmNormal(mate.world);
    if (!other || normal.reduce((dot,n,i) => dot + n*other[i],0) < .80) return null;
  } else if (Math.abs(normal[2]) < .22) {
    // A lone edge-on detection has too little palm area to resolve front from back.
    return null;
  }
  const blend = mate ? mate.label.score / (mate.label.score + ref.label.score) : 0;
  const offsets = ref.world.map((_, i) => Object.fromEntries(keys.map(k => [k,
    relative(ref, i, k) * (1-blend) + (mate ? blend * relative(mate,i,k) : 0)])));
  if (mate && PALM_JOINTS.some(i => Math.hypot(...keys.map(k =>
    relative(ref,i,k) - relative(mate,i,k))) > .022)) return null;
  const depths = [];
  for (const [index, site] of palmDepthSites(ref).entries()) {
    const measured = depthAt(site,index);
    if (measured > .13 && measured < 1.35) depths.push(measured - site.part * offsets[site.i].z);
  }
  if (depths.length < 5) return null;
  const z = median(depths);
  if (depths.filter(d => Math.abs(d-z) < Math.max(.016,.045*z)).length < 5) return null;
  const f = g.focalPx, base = g.direction * g.baselineMeters;
  // Fit the common wrist translation against the palm joints in each image.
  const xs = [], ys = [];
  for (const [view, right] of [[ref,rightReference],[mate,!rightReference]]) {
    if (!view) continue;
    for (const i of PALM_JOINTS) {
      const p = view.image[i], o = offsets[i];
      xs.push((p.x*g.width-.5-g.cx)*(z+o.z)/f - o.x + (right ? base : 0));
      ys.push((p.y*g.height-.5-g.cy)*(z+o.z)/f - o.y);
    }
  }
  if (mate) {
    const residuals = PALM_JOINTS.map(i => {
      const dx = (ref.image[i].x-mate.image[i].x)*g.width - direction*f*g.baselineMeters/(z+offsets[i].z);
      return Math.hypot(dx,(ref.image[i].y-mate.image[i].y)*g.height);
    });
    if (median(residuals) > 4 || residuals.filter(error => error <= 7).length < 4) return null;
  }
  const x = median(xs), y = median(ys);
  if (median(xs.map(v=>Math.abs(v-x))) > .009 || median(ys.map(v=>Math.abs(v-y))) > .009) return null;
  const [px,py,pz] = rectifiedToCamera(g,[x,y,z]);
  const world = offsets.map(p => {
    const [x,y,z] = rectifiedToCamera(g,[p.x,p.y,p.z]);
    return {x,y,z};
  });
  // Close on any visible thumb/fingertip pair. Only release when every possible
  // contact is visible in at least one accepted fit.
  const tips = [8,12,16,20].map(i => {
    const views = [ref,mate].filter(v => v && visible(v.image[4]) && visible(v.image[i]));
    return views.length ? median(views.map(v => distance(v.world[4],v.world[i])/v.width)) : null;
  });
  const seen = tips.filter(v => v !== null);
  const pinch = seen.some(v => v <= .40) ? true : seen.length === 4 && seen.every(v=>v >= .58) ? false : null;
  return {wristDepth:z,position:[-pz,px,-py],world,side:ref.label.categoryName,pinch,views:mate ? 2 : 1};
}

// Independent, same-frame stereo measurements used BETWEEN dense network inferences.
// In addition to disparity, fit wrist Z from changes in apparent metric palm size.
// This second cue suppresses large depth jumps from a subpixel landmark mismatch.
export function stereoRanges(left, right, g) {
  if (!left || !right || left.label.categoryName !== right.label.categoryName) return null;
  const ranges = [], scales = [];
  for (const i of PALM_JOINTS) {
    const a = left.image[i], b = right.image[i];
    const d = (a.x-b.x)*g.width*g.direction;
    if (d <= 1 || Math.abs(a.y-b.y)*g.height > 3) continue;
    ranges.push(g.focalPx*g.baselineMeters/d - relative(left,i,'z'));
    for (const j of PALM_JOINTS.filter(j=>j<i)) {
      const c = left.image[j];
      const u = (a.x*g.width-.5-g.cx)/g.focalPx, v = (a.y*g.height-.5-g.cy)/g.focalPx;
      const du = (a.x-c.x)*g.width/g.focalPx, dv = (a.y-c.y)*g.height/g.focalPx;
      const length = du*du + dv*dv;
      if (length < .002) continue;
      const dz = left.world[i].z-left.world[j].z;
      const dx = left.world[i].x-left.world[j].x-u*dz;
      const dy = left.world[i].y-left.world[j].y-v*dz;
      scales.push((dx*du+dy*dv)/length - relative(left,j,'z'));
    }
  }
  if (ranges.length < 4 || scales.length < 3) return null;
  const stereo = median(ranges), size = median(scales);
  if (!(stereo>.13 && stereo<1.35 && size>.10 && size<1.6) ||
      median(ranges.map(z=>Math.abs(z-stereo))) > Math.max(.018,.06*stereo)) return null;
  return {stereo,size};
}

export function currentWrist(anchor, ranges, now, side) {
  if (!ranges) return null;
  if (!anchor || side!==anchor.side || now<anchor.at || now-anchor.at>300) {
    // During model startup or a missed inference, triangulate the current pair
    // only if its independently fitted metric palm size confirms the range.
    return Math.abs(ranges.stereo-ranges.size) <= Math.max(.018,.08*ranges.stereo)
      ? ranges.stereo : null;
  }
  const stereo = anchor.z + ranges.stereo - anchor.ranges.stereo;
  const size = anchor.z * ranges.size / anchor.ranges.size;
  if (Math.abs(stereo-size) > Math.max(.025, .08*anchor.z)) return null;
  return .45*stereo + .55*size;
}
