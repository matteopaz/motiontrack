import {Vector3} from 'three';
import {cameraToRobot} from './frames.js';
import {rayAtLandmark} from './stereo-geometry.js';

export const palmIndices = [0, 5, 9, 13, 17];

/**
 * Fit palm depth from its perspective projection. The optional fixed palm size
 * removes MediaPipe's frame-to-frame metric scale drift. The ratio of centered
 * lengths keeps image/world shape disagreement from shrinking estimated depth.
 */
export function fitHandPosition(image, world, aspect, palmSize = null, projection = null) {
 if (!Number.isFinite(aspect) || aspect <= 0) return null;
 const center = new Vector3();
 const points = [];
 const rays = [];
 for (const i of palmIndices) {
  const p = image?.[i], w = world?.[i];
  if (!p || !w || ![p.x, p.y, w.x, w.y, w.z].every(Number.isFinite)) return null;
  const point = new Vector3(w.x, w.y, w.z);
  center.add(point);
  points.push(point);
  if (projection?.xAxis) {
   const [x, y, z] = rayAtLandmark(projection, p);
   if (!(z > 0)) return null;
   rays.push(new Vector3(x / z, y / z, 0));
  } else {
   rays.push(projection
    ? new Vector3((p.x * projection.width - .5 - projection.cx) / projection.focalPx,
      (p.y * projection.height - .5 - projection.cy) / projection.focalPx, 0)
    : new Vector3((p.x - .5) / .9, (p.y - .5) / (.9 * aspect), 0));
  }
 }
 center.divideScalar(points.length);
 const radius = Math.sqrt(points.reduce((sum, p) => sum + p.distanceToSquared(center), 0) / points.length);
 if (radius < 1e-5) return null;
 const scale = palmSize === null ? 1 : palmSize / radius;
 const meanRay = new Vector3();
 const meanOffset = new Vector3();
 const offsets = points.map((point, i) => {
  const p = point.sub(center).multiplyScalar(scale);
  const ray = rays[i];
  const offset = new Vector3(p.x - ray.x * p.z, p.y - ray.y * p.z, 0);
  meanRay.add(ray);
  meanOffset.add(offset);
  return offset;
 });
 meanRay.divideScalar(points.length);
 meanOffset.divideScalar(points.length);
 let rayPower = 0, offsetPower = 0, dot = 0;
 for (let i = 0; i < points.length; i++) {
  const ray = rays[i].sub(meanRay), offset = offsets[i].sub(meanOffset);
  rayPower += ray.lengthSq();
  offsetPower += offset.lengthSq();
  dot += ray.dot(offset);
 }
 if (rayPower < 1e-7 || dot <= 0) return null;
 const depth = Math.sqrt(offsetPower / rayPower);
 const alignment = Math.min(1, dot / Math.sqrt(offsetPower * rayPower));
 if (!Number.isFinite(depth) || depth < .1 || depth > 2.5) return null;
 const position = meanRay.clone().multiplyScalar(depth).sub(meanOffset);
 position.z = depth;
 const knuckleRay = rays[1].clone().add(rays[2]).add(rays[3]).add(rays[4]).multiplyScalar(.25);
 const imageAspect = rays[1].distanceTo(rays[4]) / knuckleRay.distanceTo(rays[0]);
 return {p: cameraToRobot(position).toArray(), alignment, radius, meanRay, meanOffset,
  angularRadius: Math.sqrt(rayPower / points.length), imageAspect, centerZ: center.z, scale};
}

export function handPosition(image, world, aspect) {
 return fitHandPosition(image, world, aspect)?.p ?? null;
}
