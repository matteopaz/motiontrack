import {
 Quaternion, Vector3, Bone, BufferGeometry, Float32BufferAttribute, Group, MathUtils, Mesh,
 MeshStandardMaterial, Skeleton, SkinnedMesh, SphereGeometry, Uint16BufferAttribute,
} from 'three';

import {cameraToRobot} from './frames.js';

const RING_SIDES = 16;
const GRIP_TRANSITION_MS = 32;

export function frameMeshHandView(camera, orbit, center) {
 orbit.target.fromArray(center);
 camera.up.set(0, 0, 1);
 camera.position.copy(orbit.target);
 camera.position.x -= .95;
 orbit.update();
 orbit.saveState();
}

// Ring entries are height, width radius, and depth radius in meters.
function loft(rings) {
 const vertices = [];
 const indices = [];
 for (const [height, width, depth] of rings) {
  for (let side = 0; side < RING_SIDES; side++) {
   const angle = 2 * Math.PI * side / RING_SIDES;
   vertices.push(width * Math.cos(angle), height, depth * Math.sin(angle));
  }
 }
 for (let row = 0; row < rings.length - 1; row++) {
  for (let side = 0; side < RING_SIDES; side++) {
   const a = row * RING_SIDES + side;
   const b = a + RING_SIDES;
   const d = row * RING_SIDES + (side + 1) % RING_SIDES;
   const c = d + RING_SIDES;
   indices.push(a, b, c, a, c, d);
  }
 }
 const geometry = new BufferGeometry();
 geometry.setAttribute('position', new Float32BufferAttribute(vertices, 3));
 geometry.setIndex(indices);
 geometry.computeVertexNormals();
 return geometry;
}

function digit(parent, skin, nailMaterial, nailGeometry, {position, lengths, radius}) {
 const [proximal, middle, distal] = lengths;
 const secondJoint = proximal + middle;
 const tip = secondJoint + distal;
 const profile = [
  [-.010, 0], [-.006, .85], [0, 1], [proximal * .5, .93],
  [proximal - .004, .86], [proximal, .87], [proximal + .004, .84],
  [proximal + middle * .5, .76], [secondJoint - .003, .72],
  [secondJoint, .73], [secondJoint + .003, .69],
  [tip - .004, .61], [tip - .001, .37], [tip, 0],
 ];
 const geometry = loft(profile.map(([height, scale]) => [height, radius * scale, radius * scale * .88]));
 const joints = [new Bone(), new Bone(), new Bone()];
 joints[0].add(joints[1]);
 joints[1].add(joints[2]);
 joints[1].position.y = proximal;
 joints[2].position.y = middle;

 const skinIndices = [];
 const skinWeights = [];
 const blend = .005;
 for (const [height] of profile) {
  const nearBase = height < proximal + blend;
  const joint = nearBase ? proximal : secondJoint;
  const lower = nearBase ? 0 : 1;
  const weight = MathUtils.smoothstep(height, joint - blend, joint + blend);
  for (let side = 0; side < RING_SIDES; side++) {
   skinIndices.push(lower, lower + 1, 0, 0);
   skinWeights.push(1 - weight, weight, 0, 0);
  }
 }
 geometry.setAttribute('skinIndex', new Uint16BufferAttribute(skinIndices, 4));
 geometry.setAttribute('skinWeight', new Float32BufferAttribute(skinWeights, 4));

 const mesh = new SkinnedMesh(geometry, skin);
 mesh.position.fromArray(position);
 mesh.add(joints[0]);
 mesh.bind(new Skeleton(joints));
 // The finger can curl outside its rest-pose bounding sphere.
 mesh.frustumCulled = false;
 parent.add(mesh);

 const nail = new Mesh(nailGeometry, nailMaterial);
 nail.position.set(0, distal * .60, -.56 * radius);
 nail.scale.set(.46 * radius, .34 * distal, .13 * radius);
 joints[2].add(nail);
 return joints;
}

/**
 * The palm is centered at the tool point. Local +Y follows the fingers
 * and +Z points out of the palm, so positive X-axis flexion curls inward.
 */
export function createMeshHand() {
 const object = new Group();
 const hand = new Group();
 object.add(hand);
 const skin = new MeshStandardMaterial({color:0xc58e70, roughness:.73});
 const nailMaterial = new MeshStandardMaterial({color:0xe2aa94, roughness:.47});
 const nailGeometry = new SphereGeometry(1, 12, 8);
 const palm = new Mesh(loft([
  [-.052, 0, 0], [-.050, .018, .009], [-.043, .022, .011],
  [-.030, .027, .013], [-.013, .034, .0145], [.007, .038, .014],
  [.024, .039, .012], [.033, .036, .009], [.040, .029, .005], [.044, 0, 0],
 ]), skin);
 hand.add(palm);
 // The base of the thumb broadens the palm and joins it below the index finger.
 const thumbBase = new Mesh(nailGeometry, skin);
 thumbBase.position.set(.024, -.017, .003);
 thumbBase.scale.set(.015, .022, .013);
 thumbBase.rotation.z = -.41;
 hand.add(thumbBase);

 const fingers = [
  {position:[-.027, .026, 0], lengths:[.026, .017, .013], radius:.0074, splay:.16},
  {position:[-.010, .034, 0], lengths:[.034, .021, .016], radius:.0083, splay:.055},
  {position:[.009, .037, 0], lengths:[.039, .024, .017], radius:.0088, splay:-.022},
  {position:[.027, .031, 0], lengths:[.035, .022, .016], radius:.0085, splay:-.12},
 ].map(spec => ({
  joints:digit(hand, skin, nailMaterial, nailGeometry, spec),
  splay:spec.splay,
 }));
 const thumb = digit(hand, skin, nailMaterial, nailGeometry, {
  position:[.031, -.023, .004], lengths:[.022, .023, .018], radius:.0108,
 });

 function poseFingers(value) {
  const curl = 1 - MathUtils.clamp(value, 0, 1);
  for (const {joints, splay} of fingers) {
   joints[0].rotation.set(.06 + 1.44 * curl, 0, splay * (1 - .8 * curl));
   joints[1].rotation.x = .045 + 1.725 * curl;
   joints[2].rotation.x = .025 + 1.005 * curl;
  }
  thumb[0].rotation.set(.22 + .43 * curl, -.18 - .09 * curl, -.93 + 1.38 * curl);
  thumb[1].rotation.x = .12 + .04 * curl;
  thumb[2].rotation.x = .055 + .175 * curl;
 }
 let gripFrom = 1;
 let gripTarget = 1;
 let gripStarted = 0;
 function opennessAt(now) {
  const progress = MathUtils.clamp((now - gripStarted) / GRIP_TRANSITION_MS, 0, 1);
  return MathUtils.lerp(gripFrom, gripTarget, 1 - (1 - progress) ** 3);
 }
 function setOpenness(value) {
  lastWorld = null;
  hand.position.y = 0;
  gripFrom = gripTarget = MathUtils.clamp(value, 0, 1);
  poseFingers(gripTarget);
 }
 // The mesh was authored around the palm center. For wrist tracking put
 // the wrist crease at the object's origin and express each bone in palm axes.
 const digits = [[thumb,1], ...fingers.map(({joints},i) => [joints,17-4*i])];
 const forward = new Vector3(0,1,0);
 let lastWorld;
 function setSkeleton(world, palmRotation, side) {
  if (world === lastWorld) return;
  const smooth = Boolean(lastWorld);
  lastWorld = world;
  hand.position.y = .046;
  const inverse = palmRotation.clone().invert();
  const points = world.map(p => {
   const v = cameraToRobot(p).applyQuaternion(inverse);
   if (side === 'Left') v.x *= -1;
   return v;
  });
  for (const [bones,base] of digits) {
   const parent = new Quaternion();
   for (let j=0;j<3;j++) {
    const direction = points[base+j+1].clone().sub(points[base+j]);
    if (direction.lengthSq()<1e-8) break;
    const absolute = new Quaternion().setFromUnitVectors(forward,direction.normalize());
    const local = parent.clone().invert().multiply(absolute);
    if (smooth) bones[j].quaternion.slerp(local,bones[j].quaternion.angleTo(local) < .15 ? .55 : .9);
    else bones[j].quaternion.copy(local);
    parent.copy(absolute);
   }
  }
 }
 setOpenness(1);
 return {
  object,
  setOpenness,
  setSkeleton,
  setGripOpen(isOpen, now = performance.now(), acceptedAt = now) {
   lastWorld = null;
   hand.position.y = 0;
   const target = isOpen ? 1 : 0;
   if (target !== gripTarget) {
    const start = MathUtils.clamp(acceptedAt, gripStarted, now);
    gripFrom = opennessAt(start);
    gripTarget = target;
    gripStarted = start;
   }
   poseFingers(opennessAt(now));
  },
  setHandedness(side) {
   hand.scale.x = side === 'Left' ? -1 : 1;
  },
 };
}
