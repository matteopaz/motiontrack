import { Matrix4, Quaternion, Vector3 } from 'three';

const GRAVITY = 9.81;
const STEP = 1 / 120;
const MAX_SUBSTEPS = 96;
const RELEASE_SPEED = .4;
const TABLE_FRICTION = .55;
const BLOCK_FRICTION = .45;
const CONTACT_EPSILON = 1e-8;
const UP = new Vector3(0, 0, 1);

function faceUp(rotation) {
 const axes = [
  new Vector3(1, 0, 0).applyQuaternion(rotation),
  new Vector3(0, 1, 0).applyQuaternion(rotation),
  new Vector3(0, 0, 1).applyQuaternion(rotation),
 ];
 const normal = axes.reduce((best, axis) => Math.abs(axis.z) > Math.abs(best.z) ? axis : best);
 if (normal.z < 0) normal.negate();
 return new Quaternion().setFromUnitVectors(normal, UP).multiply(rotation);
}

// Use conservative world-aligned contact bounds while the hand turns a block.
function updateHalfExtents(block, matrix) {
 const e = matrix.makeRotationFromQuaternion(block.rotation).elements;
 const { x, y, z } = block.size;
 block.half.set(
  (Math.abs(e[0]) * x + Math.abs(e[4]) * y + Math.abs(e[8]) * z) / 2,
  (Math.abs(e[1]) * x + Math.abs(e[5]) * y + Math.abs(e[9]) * z) / 2,
  (Math.abs(e[2]) * x + Math.abs(e[6]) * y + Math.abs(e[10]) * z) / 2,
 );
}

export class HandBlocks {
 constructor({ tableZ, bounds, blocks, gripRadius = .035 }) {
  this.tableZ = tableZ;
  this.bounds = bounds;
  this.gripRadius = gripRadius;
  this.matrix = new Matrix4();
  this.localOffset = new Vector3();
  this.relativeRotation = new Quaternion();
  this.inverseRotation = new Quaternion();
  this.scratch = new Vector3();
  this.goalPosition = new Vector3();
  this.goalRotation = new Quaternion();
  this.heldStart = new Vector3();
  this.heldStartRotation = new Quaternion();
  this.heldStep = new Vector3();
  this.blocks = blocks.map(({ position, size, ...properties }) => ({
   ...properties,
   start: new Vector3(...position),
   position: new Vector3(),
   size: typeof size === 'number' ? new Vector3().setScalar(size) : new Vector3(...size),
   half: new Vector3(),
   velocity: new Vector3(),
   rotation: new Quaternion(),
   landingRotation: new Quaternion(),
  }));
  this.contactStep = Math.min(...this.blocks.map(({ size }) => Math.min(size.x, size.y, size.z))) / 4;
  this.reset();
 }

 reset() {
  this.candidate = this.held = null;
  this.wasOpen = false;
  for (const block of this.blocks) {
   block.position.copy(block.start);
   block.rotation.identity();
   block.landingRotation.identity();
   block.velocity.set(0, 0, 0);
   updateHalfExtents(block, this.matrix);
   this.constrain(block);
  }
 }

 nearest(position) {
  let closest = null;
  let lowestScore = Infinity;
  for (const block of this.blocks) {
   const point = this.scratch.subVectors(position, block.position)
    .applyQuaternion(this.inverseRotation.copy(block.rotation).invert());
   const dx = Math.max(0, Math.abs(point.x) - block.size.x / 2);
   const dy = Math.max(0, Math.abs(point.y) - block.size.y / 2);
   const dz = Math.max(0, Math.abs(point.z) - block.size.z / 2);
   const distanceSquared = dx ** 2 + dy ** 2 + dz ** 2;
   const score = distanceSquared + .06 * point.lengthSq();
   if (distanceSquared <= this.gripRadius ** 2 && score < lowestScore) {
    lowestScore = score;
    closest = block;
   }
  }
  return closest;
 }

 grab(block, position, rotation) {
  const inverse = this.inverseRotation.copy(rotation).invert();
  this.localOffset.subVectors(block.position, position).applyQuaternion(inverse);
  this.relativeRotation.multiplyQuaternions(inverse, block.rotation);
  block.velocity.set(0, 0, 0);
  this.held = block;
  this.candidate = null;
 }

 release({ keepMomentum = false } = {}) {
  if (this.held) {
   const block = this.held;
   if (!keepMomentum) block.velocity.set(0, 0, 0);
   block.landingRotation.copy(faceUp(block.rotation));
  }
  this.held = this.candidate = null;
  this.wasOpen = false;
 }

 update(seconds, hand) {
  const dt = Math.max(0, Math.min(.075, seconds));
  const active = Boolean(hand?.active);
  if (active) {
   if (hand.open && this.held) this.release({ keepMomentum: true });
   if (!this.held && (hand.open || this.wasOpen)) {
    this.candidate = this.nearest(hand.position);
    if (!hand.open && this.candidate) this.grab(this.candidate, hand.position, hand.rotation);
   }
   this.wasOpen = hand.open;
  } else {
   this.wasOpen = false;
   this.candidate = null;
   this.held?.velocity.set(0, 0, 0);
  }
  if (!dt) return;
  const movingBlock = active ? this.held : null;
  let gripTravel = 0;
  if (movingBlock) {
   this.goalPosition.copy(this.localOffset).applyQuaternion(hand.rotation).add(hand.position);
   this.goalRotation.multiplyQuaternions(hand.rotation, this.relativeRotation);
   const { minX, maxX, minY, maxY } = this.bounds;
   this.goalPosition.x = Math.max(minX, Math.min(maxX, this.goalPosition.x));
   this.goalPosition.y = Math.max(minY, Math.min(maxY, this.goalPosition.y));
   this.goalPosition.z = Math.max(this.tableZ, this.goalPosition.z);
   this.heldStart.copy(movingBlock.position);
   this.heldStartRotation.copy(movingBlock.rotation);
   // Limit corner travel per contact test, rather than rate-limiting a block
   // behind an already-filtered grip. Unobstructed poses settle this frame.
   gripTravel = this.heldStart.distanceTo(this.goalPosition) +
    this.heldStartRotation.angleTo(this.goalRotation) * movingBlock.size.length() / 2;
  }
  let freeTravel = 0;
  for (const block of this.blocks) {
   if (block !== this.held) {
    freeTravel = Math.max(freeTravel, (block.velocity.length() + dt * GRAVITY) * dt);
   }
  }
  const steps = Math.min(MAX_SUBSTEPS, Math.max(
   Math.ceil(dt / STEP), Math.ceil(Math.max(gripTravel, freeTravel) / this.contactStep),
  ));
  const fraction = gripTravel ? Math.min(1, this.contactStep * steps / gripTravel) : 1;
  if (movingBlock) {
   this.heldStep.subVectors(this.goalPosition, this.heldStart).multiplyScalar(fraction / steps);
  }
  for (let i = 0; i < steps; i++) {
   if (movingBlock) {
    // Start each increment from the resolved pose so the target cannot keep
    // advancing through a stack after the held block has contacted its top.
    movingBlock.position.add(this.heldStep);
    movingBlock.rotation.slerpQuaternions(this.heldStartRotation, this.goalRotation, fraction * (i + 1) / steps);
    updateHalfExtents(movingBlock, this.matrix);
    this.constrain(movingBlock);
   }
   this.step(dt / steps, active);
  }
  if (movingBlock) {
   movingBlock.velocity.subVectors(movingBlock.position, this.heldStart)
    .multiplyScalar(1 / dt).clampLength(0, RELEASE_SPEED);
  }
 }

 step(dt, active) {
  for (const block of this.blocks) {
   if (block === this.held) continue;
   block.rotation.rotateTowards(block.landingRotation, 10 * dt);
   updateHalfExtents(block, this.matrix);
   block.velocity.z -= GRAVITY * dt;
   block.position.addScaledVector(block.velocity, dt);
   if (block.position.z <= this.tableZ + block.half.z && block.velocity.z < 0) {
    this.applyFriction(block, null, -TABLE_FRICTION * block.velocity.z);
   }
   this.constrain(block);
   const damping = Math.exp(-dt);
   block.velocity.x *= damping;
   block.velocity.y *= damping;
  }

  for (let iteration = 0; iteration < this.blocks.length; iteration++) {
   let overlaps = false;
   for (let i = 0; i < this.blocks.length - 1; i++) {
    for (let j = i + 1; j < this.blocks.length; j++) {
     overlaps = this.resolve(this.blocks[i], this.blocks[j], active) || overlaps;
    }
   }
   if (!overlaps) break;
  }
 }

 applyFriction(block, support, speedLimit) {
  const velocity = block.velocity;
  const dx = velocity.x - (support?.velocity.x ?? 0);
  const dy = velocity.y - (support?.velocity.y ?? 0);
  const speed = Math.hypot(dx, dy);
  if (!speed) return;
  // Clamp the friction impulse at the speed needed to stop slipping.
  // A loose supporting block shares the impulse; the table and grip don't move.
  const shared = support && support !== this.held;
  const factor = Math.min(shared ? .5 : 1, speedLimit / speed);
  velocity.x -= dx * factor;
  velocity.y -= dy * factor;
  if (shared) {
   support.velocity.x += dx * factor;
   support.velocity.y += dy * factor;
  }
 }

 constrain(block) {
  const { minX, maxX, minY, maxY } = this.bounds;
  const { position, half, velocity } = block;
  const x = Math.max(minX + half.x, Math.min(maxX - half.x, position.x));
  const y = Math.max(minY + half.y, Math.min(maxY - half.y, position.y));
  const z = Math.max(this.tableZ + half.z, position.z);
  if (x !== position.x) velocity.x = 0;
  if (y !== position.y) velocity.y = 0;
  if (z !== position.z && velocity.z < 0) velocity.z = 0;
  position.set(x, y, z);
 }

 resolve(a, b, active) {
  const dx = b.position.x - a.position.x;
  const dy = b.position.y - a.position.y;
  const dz = b.position.z - a.position.z;
  const x = a.half.x + b.half.x - Math.abs(dx);
  const y = a.half.y + b.half.y - Math.abs(dy);
  const z = a.half.z + b.half.z - Math.abs(dz);
  if (Math.min(x, y, z) <= CONTACT_EPSILON) return false;

  if (z <= Math.min(x, y)) {
   const [lower, upper] = dz < 0 ? [b, a] : [a, b];
   // A resting block can support a stack, including a cube still in the hand.
   if (active || upper !== this.held) {
    upper.position.z = lower.position.z + lower.half.z + upper.half.z;
    const impactSpeed = lower.velocity.z - upper.velocity.z;
    if (upper !== this.held && impactSpeed > 0) {
     this.applyFriction(upper, lower, BLOCK_FRICTION * impactSpeed / (lower === this.held ? 1 : 2));
    }
    upper.velocity.z = Math.max(0, Math.min(lower.velocity.z, upper.velocity.z));
    return true;
   }
  }

  const axis = x <= y ? 'x' : 'y';
  const separation = axis === 'x' ? x : y;
  const side = (axis === 'x' ? dx : dy) < 0 ? -1 : 1;
  const aShare = a === this.held ? 0 : b === this.held ? 1 : .5;
  const beforeA = a.position[axis], beforeB = b.position[axis];
  a.position[axis] -= side * separation * aShare;
  b.position[axis] += side * separation * (1 - aShare);
  for (const block of [a, b]) {
   block.velocity[axis] = 0;
   this.constrain(block);
  }
  // At a table edge the other block may have no room to move away.
  const remainder = separation - side * ((beforeA - a.position[axis]) + (b.position[axis] - beforeB));
  if (remainder > CONTACT_EPSILON) {
   if (active || a !== this.held) {
    a.position[axis] -= side * remainder;
    this.constrain(a);
   }
   const remaining = separation - side * ((beforeA - a.position[axis]) + (b.position[axis] - beforeB));
   if (remaining > CONTACT_EPSILON && (active || b !== this.held)) {
    b.position[axis] += side * remaining;
    this.constrain(b);
   }
  }
  return true;
 }
}
