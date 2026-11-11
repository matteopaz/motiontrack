// Palm landmark -> gripper orientation (web/hand-orientation.js).
import test from 'node:test';
import assert from 'node:assert/strict';
import {Vector3,Quaternion,Matrix4} from 'three';
import {palmOrientation} from '../web/hand-orientation.js';
const robot=v=>new Vector3(-v.z,v.x,-v.y);
/** Synthetic world landmarks for an anatomical `side` hand, rotated by `rotation` (camera frame). */
function hand(side,rotation=new Quaternion()){
 const s=side==='Right'?1:-1;
 const points=Array.from({length:21},()=>new Vector3());
 // Palm outward = camera +Y = robot -Z. Wrist→fingers = camera -Z.
 points[5].set(s*.04,0,-.06);points[17].set(-s*.04,0,-.06);points[9].set(0,0,-.09);
 return points.map(p=>{p.applyQuaternion(rotation);return {x:p.x,y:p.y,z:p.z};});
}
function near(a,b){assert.ok(a.distanceTo(b)<1e-9,`${a.toArray()} != ${b.toArray()}`);}
for(const side of ['Left','Right']){
 // Guards tool +Z = palm normal and +Y = wrist->fingers under arbitrary rotations, with det = +1.
 test(`${side}: palm down, up, and arbitrary wrist rotations follow tool +Z`,()=>{
  for(const rotation of [new Quaternion(),new Quaternion().setFromAxisAngle(new Vector3(1,0,0),Math.PI),new Quaternion().setFromAxisAngle(new Vector3(1,2,3).normalize(),1.2)]){
   const q=palmOrientation(hand(side,rotation),side);assert.ok(q);
   near(new Vector3(0,0,1).applyQuaternion(q),robot(new Vector3(0,1,0).applyQuaternion(rotation)));
   near(new Vector3(0,1,0).applyQuaternion(q),robot(new Vector3(0,0,-1).applyQuaternion(rotation)));
   assert.ok(Math.abs(new Matrix4().makeRotationFromQuaternion(q).determinant()-1)<1e-9);
  }
 });
}
// Guards the left-hand sign correction: mirror-image hands give the identical tool frame.
test('same palm direction produces the same gripper frame for either hand',()=>{
 assert.ok(palmOrientation(hand('Left'),'Left').angleTo(palmOrientation(hand('Right'),'Right'))<1e-9);
});
// Guards that unknown handedness or degenerate landmarks yield null instead of a bogus pose.
test('missing handedness and degenerate landmarks do not command a pose',()=>{
 assert.equal(palmOrientation(hand('Right'),undefined),null);
 assert.equal(palmOrientation(Array(21).fill({x:0,y:0,z:0}),'Right'),null);
 assert.equal(palmOrientation([], 'Left'),null);
});
