import test from 'node:test';
import assert from 'node:assert/strict';
import { Quaternion, Vector3 } from 'three';
import { HandBlocks } from '../web/hand-blocks.js';

const bounds = { minX: -.22, maxX: .56, minY: -.44, maxY: .44 };
const size = .08;
const tableZ = .24;
const z = tableZ + size / 2;
const neutral = new Quaternion();
const makeWorld = () => new HandBlocks({
 tableZ, bounds,
 blocks: [
  { position: [.12, -.10, z], size },
  { position: [.28, .10, z], size: [size, size, size] },
 ],
});

function gesture(world, point, open, { rotation = neutral, active = true, frames = 1 } = {}) {
 for (let i = 0; i < frames; i++) world.update(1 / 60, { position: point, open, rotation, active });
}

test('grabs only a nearby block on a fresh open-to-closed transition', () => {
 const world = makeWorld();
 const block = world.blocks[0];
 const point = block.position.clone();
 const high = point.clone().add(new Vector3(0, 0, .16));
 gesture(world, high, true);
 assert.equal(world.candidate, null);
 gesture(world, point, false);
 assert.equal(world.held, block);
 world.reset();
 gesture(world, point, true);
 assert.equal(world.candidate, block);
 gesture(world, point, false, { active: false });
 gesture(world, point, false);
 assert.equal(world.held, null);
 gesture(world, point, true);
 gesture(world, point, false);
 assert.equal(world.held, block);
 const frozen = block.position.clone();
 gesture(world, high, false, { active: false, frames: 20 });
 assert.deepEqual(block.position.toArray(), frozen.toArray());
});

test('carries and rotates a block, then supports it on another block after release', () => {
 const world = makeWorld();
 const [block, base] = world.blocks;
 const point = block.position.clone();
 gesture(world, point, true);
 gesture(world, point, false);
 const high = base.position.clone().add(new Vector3(0, 0, .18));
 const rotation = new Quaternion().setFromAxisAngle(new Vector3(0, 0, 1), .4);
 gesture(world, high, false, { rotation, frames: 30 });
 assert.ok(block.position.distanceTo(high) < 1e-6);
 assert.ok(block.rotation.angleTo(rotation) < 1e-6);
 gesture(world, high, true, { rotation, frames: 60 });
 assert.equal(world.held, null);
 assert.ok(block.position.distanceTo(new Vector3(base.position.x, base.position.y, base.position.z + size)) < 1e-6);
 assert.ok(Math.abs(base.position.z - z) < 1e-6);
});

test('a free grip movement reaches the rendered pose in one frame and releases at bounded speed', () => {
 const world = makeWorld();
 const [block] = world.blocks;
 const start = block.position.clone();
 gesture(world, start, true);
 gesture(world, start, false);
 const target = start.clone().add(new Vector3(.15, 0, .08));
 const rotation = new Quaternion().setFromAxisAngle(new Vector3(0, 0, 1), 1);
 gesture(world, target, false, { rotation });
 assert.ok(block.position.distanceTo(target) < 1e-6);
 assert.ok(block.rotation.angleTo(rotation) < 1e-6);
 gesture(world, target, true, { rotation });
 assert.equal(world.held, null);
 assert.ok(block.position.distanceTo(target) < .008);
});

test('a fast downward grip stops on top of the stack before release', () => {
 const world = makeWorld();
 const [block, base] = world.blocks;
 const start = block.position.clone();
 const basePosition = base.position.clone();
 gesture(world, start, true);
 gesture(world, start, false);
 const high = basePosition.clone().add(new Vector3(0, 0, .28));
 gesture(world, high, false);
 assert.ok(block.position.distanceTo(high) < 1e-6);
 gesture(world, basePosition, false);
 const stacked = basePosition.clone().add(new Vector3(0, 0, size));
 assert.ok(block.position.distanceTo(stacked) < 1e-6);
 assert.ok(base.position.distanceTo(basePosition) < 1e-6);
 world.release();
 for (let i = 0; i < 60; i++) world.update(1 / 60);
 assert.ok(block.position.distanceTo(stacked) < 1e-6);
});

test('a lateral grip sweep cannot cross a block pressed against the table edge', () => {
 const world = new HandBlocks({
  tableZ, bounds, blocks: [
   { position: [.12, 0, z], size },
   { position: [bounds.maxX - size / 2, 0, z], size },
  ],
 });
 const [block, obstacle] = world.blocks;
 const start = block.position.clone();
 gesture(world, start, true);
 gesture(world, start, false);
 gesture(world, new Vector3(bounds.maxX, 0, z), false);
 assert.ok(Math.abs(block.position.x + size - obstacle.position.x) < 1e-6);
 assert.ok(Math.abs(obstacle.position.x + size / 2 - bounds.maxX) < 1e-6);
});

test('a held block cannot sink through the table; explicit release settles safely', () => {
 const world = makeWorld();
 const block = world.blocks[0];
 const point = block.position.clone();
 gesture(world, point, true);
 gesture(world, point, false);
 const rotation = new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), 1);
 gesture(world, new Vector3(-1, 0, 0), false, { rotation, frames: 60 });
 assert.ok(block.position.x - block.half.x >= bounds.minX - 1e-8);
 assert.ok(block.position.z - block.half.z >= tableZ - 1e-8);
 world.release();
 assert.equal(block.velocity.length(), 0);
 world.update(.075);
 for (let i = 0; i < 60; i++) world.update(1 / 60);
 const normal = new Vector3(1, 0, 0).applyQuaternion(block.rotation);
 assert.ok(Math.abs(normal.z) > .999);
 assert.ok(Math.abs(block.position.z - z) < 1e-6);
 world.reset();
 assert.deepEqual(block.position.toArray(), point.toArray());
 assert.ok(block.rotation.angleTo(neutral) < 1e-6);
});

test('free blocks stop sliding on contact with the table or another block, with little drag in the air', () => {
 const world = makeWorld();
 const [block, base] = world.blocks;
 block.velocity.x = .4;
 for (let i = 0; i < 9; i++) world.update(1 / 60);
 assert.equal(block.velocity.x, 0);
 assert.ok(block.position.x - block.start.x > 0 && block.position.x - block.start.x < .025);
 block.position.copy(base.position);
 block.position.z += size;
 block.velocity.x = .10;
 for (let i = 0; i < 12; i++) world.update(1 / 60);
 assert.ok(Math.abs(block.velocity.x) < 1e-6);
 assert.ok(Math.abs(block.position.z - base.position.z - size) < 1e-8);
 block.position.z += .5;
 block.velocity.x = .4;
 for (let i = 0; i < 6; i++) world.update(1 / 60);
 assert.ok(block.velocity.x > .35);
});
