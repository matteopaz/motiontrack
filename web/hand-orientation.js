// Palm orientation from MediaPipe world landmarks -> desired gripper rotation
// (robot frame). Used by app.js for the live pose command and by
// scripts/reprocess-tracking.mjs for offline re-estimation.
import {Vector3,Matrix4,Quaternion} from 'three';
import {cameraToRobot} from './frames.js';

// Camera +Z points toward the operator, opposite robot forward (+X).

/** Tool +Z (base → fingertips) follows the outward palmar normal.
 * Tool +Y follows wrist → middle MCP; +X is the jaw opening axis.
 * Tasks HandLandmarker labels refer to anatomical hands for unmirrored input.
 * Only the displayed video is CSS-mirrored; inference pixels are unmirrored.
 *
 * @param world  21 MediaPipe world landmarks {x,y,z} (m, hand-relative, camera axes)
 * @param handedness  'Left' | 'Right' (anything else -> null)
 * @returns three.js Quaternion of the tool frame in robot coordinates, or null
 *          when landmarks are missing/degenerate.
 */
export function palmOrientation(world,handedness){
 if(!['Left','Right'].includes(handedness))return null;
 // Landmarks: 0 wrist, 5 index MCP, 9 middle MCP, 17 pinky MCP.
 const points=[0,5,9,17].map(i=>world?.[i]);
 if(points.some(p=>!p||![p.x,p.y,p.z].every(Number.isFinite)))return null;
 const [wrist,index,middle,pinky]=points.map(cameraToRobot);
 const along=middle.sub(wrist),across=index.sub(pinky);
 if(along.lengthSq()<1e-10||across.lengthSq()<1e-10)return null;
 along.normalize();across.normalize();
 const palm=new Vector3().crossVectors(across,along);
 // Near-parallel along/across (edge-on or collapsed palm) gives no reliable normal.
 if(palm.lengthSq()<1e-4)return null;
 // index-pinky points the opposite way on a left hand, which flips the cross
 // product; negate so both hands give the outward palmar normal.
 palm.normalize().multiplyScalar(handedness==='Right'?1:-1);
 // Gram-Schmidt via cross products: right-handed orthonormal basis (X,Y,Z) =
 // (opening, fingers, palm) with fingers re-orthogonalized against palm.
 const opening=new Vector3().crossVectors(along,palm).normalize();
 const fingers=new Vector3().crossVectors(palm,opening).normalize();
 return new Quaternion().setFromRotationMatrix(new Matrix4().makeBasis(opening,fingers,palm));
}
