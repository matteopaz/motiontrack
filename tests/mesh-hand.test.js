import test from 'node:test';
import assert from 'node:assert/strict';
import {PerspectiveCamera, Vector3} from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {createMeshHand, frameMeshHandView} from '../web/mesh-hand.js';

function tips(hand) {
 hand.object.updateMatrixWorld(true);
 return hand.object.children[0].children.filter(child => child.isSkinnedMesh).map(mesh => {
  const tip = mesh.getVertexPosition(mesh.geometry.attributes.position.count - 1, new Vector3());
  return mesh.localToWorld(tip);
 });
}

test('the binary grip curls toward the palm and finishes in a fixed fist', () => {
 const hand = createMeshHand();
 const [,, openTip] = tips(hand);
 hand.setGripOpen(false, 100);
 assert.ok(tips(hand)[2].distanceTo(openTip) < .001);
 hand.setGripOpen(false, 175);
 const [,, closedTip] = tips(hand);
 assert.ok(closedTip.y < openTip.y - .05);
 assert.ok(closedTip.z > openTip.z);
 hand.setGripOpen(false, 300);
 assert.ok(tips(hand)[2].distanceTo(closedTip) < .001);
 hand.setGripOpen(true, 300);
 hand.setGripOpen(true, 375);
 assert.ok(tips(hand)[2].distanceTo(openTip) < .001);
});

test('left-handed rendering reflects the thumb while retaining the palm frame', () => {
 const hand = createMeshHand();
 const rightThumb = tips(hand)[4];
 hand.setHandedness('Left');
 const leftThumb = tips(hand)[4];
 assert.ok(rightThumb.x > 0 && leftThumb.x < 0);
 assert.ok(leftThumb.distanceTo(new Vector3(-rightThumb.x, rightThumb.y, rightThumb.z)) < .001);
});

test('the default operator view keeps right and up movements aligned with the screen', () => {
 const camera = new PerspectiveCamera(42, 1, .01, 20);
 camera.up.set(0, 0, 1);
 const orbit = new OrbitControls(camera);
 frameMeshHandView(camera, orbit, [0, 0, .48]);
 camera.updateMatrixWorld(true);
 const right = new Vector3(0, -.15, .48).project(camera);
 const up = new Vector3(0, 0, .63).project(camera);
 assert.ok(right.x > 0 && Math.abs(right.y) < 1e-9);
 assert.ok(up.y > 0 && Math.abs(up.x) < 1e-9);
});
