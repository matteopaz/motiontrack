import test from 'node:test';
import assert from 'node:assert/strict';
import {Quaternion, Vector3} from 'three';
import {currentWrist, fuseHand, stereoRanges, networkInput, depthSampler, patchDepthSampler} from '../web/binocular-hand.js';
import {StereoHandControl} from '../web/stereo-hand-control.js';

const rig = {width:320,height:240,focalPx:240,cx:159.5,cy:119.5,baselineMeters:.02,
 direction:1,xAxis:[1,0,0],yAxis:[0,1,0],zAxis:[0,0,1]};
const point = (x,y,z) => ({x,y,z});
function view(right=false,z=.45,contact=null,geometry=rig) {
 const world = Array.from({length:21},()=>point(0,0,0));
 for (const [digit,i] of [5,9,13,17].entries()) {
  for (let j=0;j<4;j++) world[i+j]=point(.034-digit*.021,.06+j*.016,0);
 }
 world[4] = contact ? {...world[contact]} : point(.065,.035,0);
 const image = world.map(p=>({
  x:(geometry.focalPx*(p.x-(right?geometry.direction*.02:0))/z+160)/320,
  y:(geometry.focalPx*p.y/z+120)/240,
 }));
 return {world,image,width:.063,label:{score:.99,categoryName:'Right'}};
}

test('either camera recovers the same wrist origin for both baseline signs',()=>{
 for (const direction of [-1,1]) {
  const geometry = {...rig,direction};
  const left = view(false,.45,null,geometry), right=view(true,.45,null,geometry);
  for (const [ref,mate,isRight] of [[left,right,false],[left,null,false],[right,null,true]]) {
   const pose=fuseHand(ref,mate,isRight,geometry,()=>.45);
   assert.ok(new Vector3(...pose.position).distanceTo(new Vector3(-.45,0,0))<1e-9);
  }
 }
});

test('every fingertip can close the grasp and release reopens it; invisible tips cannot release',()=>{
 for (const tip of [8,12,16,20]) {
  const pinched=view(false,.45,tip);
  assert.equal(fuseHand(pinched,null,false,rig,()=>.45).pinch,true);
 }
 const open=view();
 assert.equal(fuseHand(open,null,false,rig,()=>.45).pinch,false);
 open.image[20].x=-1;
 assert.equal(fuseHand(open,null,false,rig,()=>.45).pinch,null);
});

test('rejects incompatible camera fits and missing or contradictory learned depth',()=>{
 const left=view(),right=view(true);
 right.image.forEach(p=>p.y+=.05);
 assert.equal(fuseHand(left,right,false,rig,()=>.45),null);
 assert.equal(fuseHand(left,null,false,rig,()=>null),null);
 assert.equal(fuseHand(left,view(true),false,rig,()=>.9),null);
});

test('dense crop scales disparity and preserves its sign without flipping the hand pose',()=>{
 for(const direction of [-1,1]) {
  const map={valid:new Uint8Array(320*240).fill(1)};
  const g={...rig,direction,leftMap:map,rightMap:map};
  const hand=view(), pixels=Uint8Array.from({length:320*240},(_,i)=>i%251);
  const crop=networkInput(pixels,pixels,hand,g,direction);
  const d=new Float32Array(160*120).fill(g.focalPx*.02/(.45*crop.scale));
  assert.ok(Math.abs(depthSampler(d,crop,g)(hand.image[9])-.45)<1e-6);
 }
});

test('either skeleton uses current stereo texture during inference and holds on featureless images', () => {
 const map = {valid:new Uint8Array(rig.width * rig.height).fill(1)};
 const g = {...rig, leftMap:map, rightMap:map};
 let seed = 123;
 const left = Uint8Array.from(map.valid, () => {
  seed = (Math.imul(1664525,seed) + 1013904223) >>> 0;
  return seed >>> 24;
 });
 const right = left.slice();
 for (let y=0; y<rig.height; y++) {
  right.set(left.subarray(y*rig.width+10,(y+1)*rig.width),y*rig.width);
 }
 for (const rightReference of [false,true]) {
  const hand = view(rightReference,.48);
  const pair = rightReference ? [right,left] : [left,right];
  const sample = patchDepthSampler(hand,...pair,g,rightReference);
  assert.ok(Math.abs(fuseHand(hand,null,rightReference,g,sample).wristDepth - .48) < .005);
 }
 const blank = new Uint8Array(left.length);
 const hand = view();
 assert.equal(fuseHand(hand,null,false,g,patchDepthSampler(hand,blank,blank,g,false)),null);
});

test('uses a matching fresh anchor or independently agreeing current depth measurements',()=>{
 const ranges=stereoRanges(view(),view(true),rig);
 const anchor={z:.45,ranges,at:10,side:'Right'};
 const closer=stereoRanges(view(false,.42),view(true,.42),rig);
 assert.ok(Math.abs(currentWrist(anchor,closer,30,'Right')-.42)<1e-6);
 assert.equal(currentWrist(anchor,null,30,'Right'),null);
 // An expired or other-hand anchor must never add its wrist offset to the current hand.
 const biasedAnchor = {...anchor, z:.70};
 for (const [prior, now, side] of [[null,30,'Right'],[biasedAnchor,311,'Right'],[biasedAnchor,30,'Left']]) {
  assert.ok(Math.abs(currentWrist(prior,closer,now,side)-.42)<1e-6);
  assert.equal(currentWrist(prior,{...closer,size:.65},now,side),null);
 }
});

test('position and rotation reject a jump together and freeze between accepted observations',()=>{
 const motion=new StereoHandControl(new Vector3());
 const pose=fuseHand(view(),view(true),false,rig,()=>.45);
 const send=(p,t)=>motion.ingest({binocular:true,pose:p},t);
 send(pose,1); assert.equal(Boolean(motion.ready(1)),false);
 send(pose,31); assert.ok(motion.enable(31));
 send({...pose,position:[-.45,.02,0]},61); motion.render(61,.03);
 const p=motion.renderPosition.clone(),q=motion.renderRotation.clone();
 assert.ok(p.y>0 && p.y<=.02);
 const normal=new Vector3(0,0,1).applyQuaternion(q);
 assert.ok(Math.abs(normal.length()-1)<1e-8);
 send({...pose,position:[-.45,.35,0],pinch:true},91);
 assert.equal(motion.position.latest.time,61);
 assert.equal(motion.rotation.latest.time,61);
 assert.equal(motion.gripOpen,true);
 for(const t of [92,112,180,300]) {
  motion.render(t,1/60);
  assert.deepEqual(motion.renderPosition,p);
  assert.deepEqual(motion.renderRotation,q);
 }
 assert.equal(Boolean(motion.ready(300)),false);
});

test('right-handed palm frame follows the outward normal for either anatomical hand',()=>{
 for (const side of ['Right','Left']) {
  const data=view();
  data.label.categoryName=side;
  // Mirror the anatomical hand across camera X while preserving its palmar side.
  if (side==='Left') {
   for (const p of data.world) p.x *= -1;
   for (const p of data.image) p.x = 1-p.x;
  }
  const pose=fuseHand(data,null,false,rig,()=>.45);
  const ctrl=new StereoHandControl(new Vector3());
  for (const t of [1,31]) ctrl.ingest({binocular:true,pose},t);
  const q=ctrl.rotation.latest.value;
  const x=new Vector3(1,0,0).applyQuaternion(q);
  const y=new Vector3(0,1,0).applyQuaternion(q);
  const z=new Vector3(0,0,1).applyQuaternion(q);
  assert.ok(x.cross(y).distanceTo(z)<1e-8);
  assert.ok(z.distanceTo(new Vector3(-1,0,0))<1e-8);
 }
});

test('reacquires the same hand across missing detections and keeps the original wrist origin', () => {
 const motion = new StereoHandControl(new Vector3());
 const pose = fuseHand(view(), view(true), false, rig, () => .45);
 const send = (observation, time) => motion.ingest({binocular:true, pose:observation}, time);
 send(pose, 10);
 send(null, 40);
 send(pose, 70);
 assert.ok(motion.recenter(70));
 assert.ok(motion.enable(70));
 const anchor = motion.anchor.clone();
 const held = motion.renderPosition.clone();
 const moved = {...pose, position:[-.45,.035,0]};
 send({...moved, side:'Left'}, 2010);
 send({...moved, side:'Left'}, 2040);
 send(moved, 3000);
 send(null, 3030);
 send(moved, 3400); // The first candidate has expired.
 motion.render(3400, .016);
 assert.deepEqual(motion.renderPosition, held);
 send(null, 3430);
 send(moved, 3460);
 motion.render(3460, .016);
 assert.deepEqual(motion.anchor, anchor);
 assert.ok(Math.abs(motion.renderPosition.distanceTo(held) - .035) < 1e-6);
});
