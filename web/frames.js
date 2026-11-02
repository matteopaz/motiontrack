import {Vector3} from 'three';

// The laptop faces the operator: toward the lens is forward, and image-left
// is the operator's right. Use one proper rotation for position AND orientation.
export const cameraToRobot=p=>new Vector3(-p.z,p.x,-p.y);
