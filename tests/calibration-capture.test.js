import test from 'node:test';
import assert from 'node:assert/strict';
import {Matrix4, Quaternion, Vector3} from 'three';
import {CalibrationCapture} from '../web/calibration-capture.js';

const down = new Quaternion().setFromRotationMatrix(new Matrix4().makeBasis(
 new Vector3(0, 1, 0), new Vector3(1, 0, 0), new Vector3(0, 0, -1),
));
const tilted = down.clone().premultiply(new Quaternion().setFromAxisAngle(
 new Vector3(0, 1, 0), -Math.PI / 4,
)).toArray();
const center = {p:[-.5, 0, .1], r:tilted};

function capture(position, rotation = tilted) {
 const stream = new CalibrationCapture();
 for (let i = 0; i < 11; i++) {
  const sign = i % 2 ? -1 : 1;
  stream.update({p:position, r:rotation.map(value => value * sign)}, i * 33, 'Right');
 }
 return stream;
}

test('capture waits for distinct stable frames and averages quaternion sign changes', () => {
 const duplicate = new CalibrationCapture();
 for (let i = 0; i < 20; i++) duplicate.update(center, 100, 'Right');
 assert.equal(duplicate.read(100).anchor, undefined);

 const steady = capture(center.p);
 const result = steady.read(350);
 assert.deepEqual(result.anchor.p, center.p);
 assert.ok(new Quaternion().fromArray(result.anchor.r).angleTo(new Quaternion().fromArray(tilted)) < 1e-7);
 assert.equal(steady.read(450).anchor, undefined);
 steady.update(null, 360, null);
 assert.ok(steady.read(360).anchor);
});

test('center avoids edge-on palm poses and depth captures respect the indicated direction', () => {
 assert.match(capture(center.p, down.toArray()).read(350).hint, /Raise your fingertips/);
 assert.match(capture(center.p, [0, 0, 0, 1]).read(350).hint, /Raise your fingertips/);
 const near = capture([-.64, 0, .1]);
 assert.ok(near.read(350, 'near', center).anchor);
 assert.match(near.read(350, 'far', center).hint, /direction/);
 assert.match(capture(center.p).read(350, 'left', center).hint, /farther from center/);
});

test('calibration explains a detected but unreliable palm and tolerates one outlier', () => {
 const lost = new CalibrationCapture();
 lost.update(null, 0, null, 'PALM POSE UNRELIABLE');
 assert.match(lost.read(0).hint, /laptop can see your palm/);
 const steady = capture(center.p);
 steady.update({p:[-.2, .3, .1], r:tilted}, 363, 'Right');
 assert.deepEqual(steady.read(365).anchor.p, center.p);
});
