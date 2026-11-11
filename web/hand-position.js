// Monocular hand translation estimate (camera frame -> robot frame).
// Used by app.js for the live pose command (before calibration/workspace
// mapping on the server) and by scripts/reprocess-tracking.mjs offline.
import {Matrix3,Vector3} from 'three';
import {cameraToRobot} from './frames.js';

/** Fit camera translation from MediaPipe's metric, camera-oriented palm landmarks
 * and their image projections. Unlike a fixed apparent-palm-width estimate, this
 * accounts for palm foreshortening. Focal length remains approximate (0.9 W).
 *
 * @param image  21 normalized image landmarks {x,y} in [0,1] (unmirrored)
 * @param world  21 world landmarks {x,y,z} in m, hand-relative but camera-oriented
 * @param aspect  image width / height
 * @returns palm-center position [x,y,z] in robot axes (m), or null if invalid
 *          or outside 0.1-2.5 m from the camera.
 */
export function handPosition(image,world,aspect){
 if(!Number.isFinite(aspect)||aspect<=0)return null;
 // Wrist and the four finger MCPs: a rigid-ish palm set.
 const indices=[0,5,9,13,17],n=indices.length;
 // Accumulators for the 3x3 normal equations (A^T A) t = A^T r.
 let su=0,sv=0,suv2=0,bx=0,by=0,bz=0;
 const center=new Vector3();
 for(const i of indices){
  const p=image?.[i],w=world?.[i];
  if(!p||!w||![p.x,p.y,w.x,w.y,w.z].every(Number.isFinite))return null;
  // Normalized pinhole coordinates: principal point at image center, focal
  // length 0.9 image widths (so 0.9*aspect image heights for v).
  const u=(p.x-.5)/.9,v=(p.y-.5)/(.9*aspect);
  // Unknown camera translation t=(tx,ty,tz) places landmark W at W+t, whose
  // projection is u=(X+tx)/(Z+tz), v=(Y+ty)/(Z+tz). Multiplying out gives two
  // equations that are LINEAR in t, one row pair per landmark:
  // tx - u*tz = u*Z-X; ty - v*tz = v*Z-Y.
  const a=u*w.z-w.x,b=v*w.z-w.y;
  // Rows are [1,0,-u] and [0,1,-v]; sum their outer products and A^T r terms.
  su+=u;sv+=v;suv2+=u*u+v*v;bx+=a;by+=b;bz-=u*a+v*b;
  center.add(new Vector3(w.x,w.y,w.z));
 }
 // A^T A = [[n,0,-Σu],[0,n,-Σv],[-Σu,-Σv,Σ(u²+v²)]]; singular if the points
 // project to (nearly) one image location.
 const normal=new Matrix3().set(n,0,-su,0,n,-sv,-su,-sv,suv2);
 if(normal.determinant()<1e-7)return null;
 const translation=new Vector3(bx,by,bz).applyMatrix3(normal.invert());
 // Palm centroid in camera coordinates = mean hand-relative landmark + t.
 center.divideScalar(n).add(translation);
 if(![center.x,center.y,center.z].every(Number.isFinite)||center.z<.1||center.z>2.5)return null;
 return cameraToRobot(center).toArray();
}
