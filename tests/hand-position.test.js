// Monocular translation fit (web/hand-position.js).
import test from 'node:test';
import assert from 'node:assert/strict';
import {Vector3,Quaternion} from 'three';
import {handPosition} from '../web/hand-position.js';

// Guards that the projection fit recovers the exact palm centroid under rotation/foreshortening for both aspect ratios.
test('palm rotation does not invent translation or inflate calibration reach',()=>{
 const points=[[0,-.06,0],[.04,.02,0],[0,.04,-.005],[-.02,.025,0],[-.04,.01,.002]];
 for(const aspect of [4/3,16/9])for(const angle of [0,.8,1.4,Math.PI]){
  const q=new Quaternion().setFromAxisAngle(new Vector3(.2,1,.1).normalize(),angle);
  const world=[],image=[],center=new Vector3();
  for(const [j,i] of [0,5,9,13,17].entries()){
   const w=new Vector3(...points[j]).applyQuaternion(q);world[i]={x:w.x,y:w.y,z:w.z};center.add(w);
   const p=w.clone().add(new Vector3(.12,-.08,.65));
   image[i]={x:.5+.9*p.x/p.z,y:.5+.9*aspect*p.y/p.z};
  }
  center.divideScalar(5).add(new Vector3(.12,-.08,.65));
  const expected=[-center.z,center.x,-center.y],actual=handPosition(image,world,aspect);
  assert.ok(actual);assert.ok(actual.every((v,i)=>Math.abs(v-expected[i])<1e-9));
 }
});
// Guards rejection of empty input, a collapsed (singular) palm and a non-positive aspect ratio.
test('invalid, collapsed and behind-camera projections are rejected',()=>{
 assert.equal(handPosition([],[],4/3),null);
 const w=Array(21).fill({x:0,y:0,z:0}),l=Array(21).fill({x:.5,y:.5});
 assert.equal(handPosition(l,w,4/3),null);
 assert.equal(handPosition(l,w,0),null);
});
