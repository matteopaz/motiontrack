// Shared camera -> robot coordinate transform for hand position and orientation.
import {Vector3} from 'three';

// The laptop faces the operator: toward the lens is forward, and image-left
// is the operator's right. Use one proper rotation for position AND orientation.
// MediaPipe camera axes: +x image right, +y image down, +z away from the lens
// (toward the operator). Robot: +X forward (toward the laptop), +Y left, +Z up.
// So robot X = -cam z, Y = cam x, Z = -cam y (det = +1, a proper rotation).
export const cameraToRobot=p=>new Vector3(-p.z,p.x,-p.y);
