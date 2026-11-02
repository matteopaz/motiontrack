import {Matrix3,Vector3} from 'three';
import {cameraToRobot} from './frames.js';

/** Fit camera translation from MediaPipe's metric, camera-oriented palm landmarks
 * and their image projections. Unlike a fixed apparent-palm-width estimate, this
 * accounts for palm foreshortening. Focal length remains approximate (0.9 W).
 */
export function handPosition(image,world,aspect){
 if(!Number.isFinite(aspect)||aspect<=0)return null;
 const indices=[0,5,9,13,17],n=indices.length;
 let su=0,sv=0,suv2=0,bx=0,by=0,bz=0;
 const center=new Vector3();
 for(const i of indices){
  const p=image?.[i],w=world?.[i];
  if(!p||!w||![p.x,p.y,w.x,w.y,w.z].every(Number.isFinite))return null;
  const u=(p.x-.5)/.9,v=(p.y-.5)/(.9*aspect);
  // tx - u*tz = u*Z-X; ty - v*tz = v*Z-Y.
  const a=u*w.z-w.x,b=v*w.z-w.y;
  su+=u;sv+=v;suv2+=u*u+v*v;bx+=a;by+=b;bz-=u*a+v*b;
  center.add(new Vector3(w.x,w.y,w.z));
 }
 const normal=new Matrix3().set(n,0,-su,0,n,-sv,-su,-sv,suv2);
 if(normal.determinant()<1e-7)return null;
 const translation=new Vector3(bx,by,bz).applyMatrix3(normal.invert());
 center.divideScalar(n).add(translation);
 if(![center.x,center.y,center.z].every(Number.isFinite)||center.z<.1||center.z>2.5)return null;
 return cameraToRobot(center).toArray();
}
