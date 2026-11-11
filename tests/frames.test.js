// Camera -> robot axis convention (web/frames.js).
import test from 'node:test';
import assert from 'node:assert/strict';
import {Vector3,Quaternion} from 'three';
import {cameraToRobot} from '../web/frames.js';

// Guards the axis mapping: lens direction -> +X, operator right -> -Y, image up -> +Z.
test('toward laptop = robot forward; operator right = robot right; up = up',()=>{
 assert.ok(cameraToRobot(new Vector3(0,0,-1)).distanceTo(new Vector3(1,0,0))<1e-10);
 assert.equal(cameraToRobot(new Vector3(-1,0,0)).y,-1);
 assert.equal(cameraToRobot(new Vector3(0,-1,0)).z,1);
});
// Guards that cameraToRobot is a proper rotation that maps rotations consistently (not a reflection).
test('forearm roll about camera-toward direction follows robot-forward roll',()=>{
 const palm=new Vector3(0,1,0),cameraForearm=new Vector3(0,0,-1);
 for(const angle of [-.8,.8]){
  const actual=cameraToRobot(palm.clone().applyQuaternion(new Quaternion().setFromAxisAngle(cameraForearm,angle)));
  const expected=cameraToRobot(palm).applyQuaternion(new Quaternion().setFromAxisAngle(new Vector3(1,0,0),angle));
  assert.ok(actual.distanceTo(expected)<1e-10);
 }
});
