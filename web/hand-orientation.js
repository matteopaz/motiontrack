import {Vector3,Matrix4,Quaternion} from 'three';
import {cameraToRobot} from './frames.js';

// Camera +Z points toward the operator, opposite robot forward (+X).

/** Tool +Z (base → fingertips) follows the outward palmar normal.
 * Tool +Y follows wrist → middle MCP; +X is the jaw opening axis.
 * Tasks HandLandmarker labels refer to anatomical hands for unmirrored input.
 * Only the displayed video is CSS-mirrored; inference pixels are unmirrored.
 */
export function palmOrientation(world,handedness){
 if(!['Left','Right'].includes(handedness))return null;
 const points=[0,5,9,17].map(i=>world?.[i]);
 if(points.some(p=>!p||![p.x,p.y,p.z].every(Number.isFinite)))return null;
 const [wrist,index,middle,pinky]=points.map(cameraToRobot);
 const along=middle.sub(wrist),across=index.sub(pinky);
 if(along.lengthSq()<1e-10||across.lengthSq()<1e-10)return null;
 along.normalize();across.normalize();
 const palm=new Vector3().crossVectors(across,along);
 if(palm.lengthSq()<1e-4)return null;
 palm.normalize().multiplyScalar(handedness==='Right'?1:-1);
 const opening=new Vector3().crossVectors(along,palm).normalize();
 const fingers=new Vector3().crossVectors(palm,opening).normalize();
 return new Quaternion().setFromRotationMatrix(new Matrix4().makeBasis(opening,fingers,palm));
}
