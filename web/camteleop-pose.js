// TEST PATH (2026-12-02, panda.html?tracker=camteleop): hand poses from the cam-teleop tracker in place of the
// ones our viewer works out (MediaPipe and our stereo depth). camteleop_relay.py hands over, for each camera
// frame, the tracker's 21 hand joints and palm centre in its wide camera's frame. Here they are put in the form
// the control already holds a hand in, so the calibration, the mapping and everything after them run unchanged.
import {Vector3} from 'three';
import {cameraToRobot} from './frames.js';
import {palmOrientation} from './hand-orientation.js';

const triple = value => value?.length === 3 && value.every(Number.isFinite);

/**
 * A relay packet as {position, rotation, receivedAge, captureAge}, or null when it carries no hand.
 * The tracker's camera frame is x right, y down, z forward, in millimetres, and its joints are numbered as
 * MediaPipe's (0 wrist, 5 / 9 / 13 / 17 the knuckles). Those are the axes our own hand code is given, so the
 * rotation comes from the same palmOrientation the viewer's hand goes through (x the knuckle line, y along the
 * fingers, z out of the palm), and the position is turned by the same cameraToRobot (x toward the camera, y to
 * the picture's right, z up), in metres. The tracker follows right hands only.
 */
export function poseFromPacket(packet) {
 const {joints_mm: joints, palm_mm: palm} = packet ?? {};
 if (packet?.status !== 'tracking' || joints?.length !== 21 || !joints.every(triple) || !triple(palm) ||
     !Number.isFinite(packet.received_age_ms)) return null;
 const rotation = palmOrientation(joints.map(([x, y, z]) => ({x: x / 1000, y: y / 1000, z: z / 1000})), 'Right',
  {averageKnuckles: true});
 if (!rotation) return null;
 return {position: cameraToRobot(new Vector3(...palm).multiplyScalar(.001)), rotation,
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
}
