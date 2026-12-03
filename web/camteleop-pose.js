// TEST PATH (2026-12-02, panda.html?tracker=camteleop): hand poses from the cam-teleop tracker in place of the
// ones our viewer works out (MediaPipe and our stereo depth). camteleop_relay.py hands over, for each camera
// frame, the tracker's 21 hand joints and palm centre in its wide camera's frame. Here they are put in the form
// the control already holds a hand in, so the calibration, the mapping and everything after them run unchanged.
import {Matrix4, Quaternion, Vector3} from 'three';
import {cameraToRobot} from './frames.js';
import {palmOrientation} from './hand-orientation.js';
import {pinchGap} from './hand-pose.js';

const triple = value => value?.length === 3 && value.every(Number.isFinite);

/**
 * A relay packet as {position, rotation, receivedAge, captureAge}, or null when it carries no hand.
 * The tracker's camera frame is x right, y down, z forward, in millimetres, and its joints are numbered as
 * MediaPipe's (0 wrist, 5 / 9 / 13 / 17 the knuckles). Those are the axes our own hand code is given, so the
 * rotation comes from the same palmOrientation the viewer's hand goes through (x the knuckle line, y along the
 * fingers, z out of the palm), and the position is turned by the same cameraToRobot (x toward the camera, y to
 * the picture's right, z up), in metres. The tracker follows right hands only.
 */
// The tracker's own hand rotation (user, 2026-12-02: "lets use his orientation matrix and model rotation"). Its
// `orientation` has as columns the little-to-index line, the wrist-to-knuckles direction made square to it, and
// their cross product, in its camera's frame: the same three axes as ours (knuckle line, fingers, out of the
// palm), so only the camera-to-page turn is applied. `model_rotation` is the turn that took the hand model's
// joints to joints_mm (orientation = model_rotation x the model's own palm axes): it is already in orientation.
export function trackerRotation(orientation) {
 if (orientation?.length !== 3 || !orientation.every(triple)) return null;
 const column = i => cameraToRobot(new Vector3(orientation[0][i], orientation[1][i], orientation[2][i])).normalize();
 const [x, y, z] = [0, 1, 2].map(column);
 if (Math.abs(x.clone().cross(y).dot(z) - 1) > .05) return null;  // not a rotation
 return new Quaternion().setFromRotationMatrix(new Matrix4().makeBasis(x, y, z));
}

export function poseFromPacket(packet, {rotationFrom = 'joints'} = {}) {
 const {joints_mm: joints, palm_mm: palm} = packet ?? {};
 if (packet?.status !== 'tracking' || joints?.length !== 21 || !joints.every(triple) || !triple(palm) ||
     !Number.isFinite(packet.received_age_ms)) return null;
 const world = joints.map(([x, y, z]) => ({x: x / 1000, y: y / 1000, z: z / 1000}));
 const rotation = (rotationFrom === 'tracker' && trackerRotation(packet.orientation)) ||
  palmOrientation(world, 'Right', {averageKnuckles: true});
 if (!rotation) return null;
 return {position: cameraToRobot(new Vector3(...palm).multiplyScalar(.001)), rotation, pinch: pinchGap(world),
  receivedAge: packet.received_age_ms, captureAge: Number.isFinite(packet.age_ms) ? packet.age_ms : null};
}

/**
 * Give a StereoHandControl a pose from poseFromPacket, measured at `time` (ms on the page's clock), where
 * ingest() would give it one worked out from a viewer frame. The pose goes into the same two channels, so
 * the jump check, the staleness limit and all that reads them are as for our tracker. What is left out is our
 * own depth filter (StereoDepth): it is tuned for 30 frames a second or more (a frame more than 55 ms after the
 * last may move the depth 1.3 cm at most), and this tracker has already filtered its pose.
 */
export function ingestPose(control, pose, time) {
 if (!Number.isFinite(time) || time <= control.lastTime) return;
 control.lastTime = time;
 control.position.coherent = control.rotation.coherent = false;
 control.fusion = null;
 control.depth.acceptedAt = time;  // the range is a measured one: positionAt() asks when it last was
 control.rotation.push(pose.rotation, time);
 control.position.push(pose.position, time, 'stereo');
 // Finger pinch, when the page has chosen it: thumb tip to index fingertip, as a share of the palm's width, with
 // the thresholds of our own pinch (closes under .45, opens over .76) and two readings in a row to change.
 if (control.gripGesture === 'pinch' && Number.isFinite(pose.pinch)) {
  const wants = control.gripOpen ? pose.pinch <= .45 : pose.pinch >= .76;
  control.trackerPinchCount = wants ? (control.trackerPinchCount ?? 0) + 1 : 0;
  if (control.trackerPinchCount >= 2) { control.gripOpen = !control.gripOpen; control.trackerPinchCount = 0; }
 }
}
