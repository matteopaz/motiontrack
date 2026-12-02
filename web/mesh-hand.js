import {
 Bone, BufferGeometry, Float32BufferAttribute, Group, MathUtils, Mesh,
 MeshStandardMaterial, Skeleton, SkinnedMesh, SphereGeometry, Uint16BufferAttribute,
} from 'three';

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
  gripFrom = gripTarget = MathUtils.clamp(value, 0, 1);
  poseFingers(gripTarget);
 }
 setOpenness(1);
 return {
  object,
  setOpenness,
  setGripOpen(isOpen, now = performance.now(), acceptedAt = now) {
   const target = isOpen ? 1 : 0;
   if (target !== gripTarget) {
    const start = MathUtils.clamp(acceptedAt, gripStarted, now);
    gripFrom = opennessAt(start);
    gripTarget = target;
    gripStarted = start;
   }
   poseFingers(opennessAt(now));
  },
  // Pose each finger on its own. `angles`: per finger from index to little finger, [spread, knuckle bend,
  // middle bend, end bend] in radians; `thumbCurl`: 0 with the thumb out, 1 with it folded across the palm.
  setFingers(angles, thumbCurl = 0) {
   fingers.forEach(({joints, splay}, k) => {
    const [spread, knuckle, middle, end] = angles[3 - k];
    joints[0].rotation.set(knuckle, 0, splay + spread);
    joints[1].rotation.x = middle;
    joints[2].rotation.x = end;
   });
   const curl = MathUtils.clamp(thumbCurl, 0, 1);
   thumb[0].rotation.set(.22 + .43 * curl, -.18 - .09 * curl, -.93 + 1.38 * curl);
   thumb[1].rotation.x = .12 + .04 * curl;
   thumb[2].rotation.x = .055 + .175 * curl;
  },
  setHandedness(side) {
   hand.scale.x = side === 'Left' ? -1 : 1;
  },
 };
}
