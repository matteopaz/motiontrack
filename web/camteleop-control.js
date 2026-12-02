// Hand poses from the cam-teleop tracker (github.com/matteopaz/cam-teleop) for the Panda page.
//
// That tracker does the whole perception job itself (WiLoR hand model, dense stereo, One Euro filtering) and
// publishes one palm pose per camera frame on its `/playground/arm-targets` stream. camteleop_relay.py passes the
// stream on to this page. Here a pose only has to be put in the form the page's mapping takes: the same frame
// conventions as the older stereo tracker, so Calibrate, the range matching, the fingers mapping and everything
// after them work on it unchanged.
import {Matrix4, Quaternion, Vector3} from 'three';
import {StereoHandControl} from './stereo-hand-control.js';

const turn = rows => new Quaternion().setFromRotationMatrix(new Matrix4().set(
 rows[0][0], rows[0][1], rows[0][2], 0, rows[1][0], rows[1][1], rows[1][2], 0, rows[2][0], rows[2][1], rows[2][2], 0, 0, 0, 0, 1));
// The tracker's two frames, each turned into axes the page already knows.
// Native wide camera (x right, y down, z forward) -> the page's camera frame (x toward the camera, y to the
// picture's right, z up).
// Calibrated workspace (x right, y forward, z up, set by the tracker's own /calibrate) -> the arm's axes
// (x forward, y left, z up).
const LEVEL = turn([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]);
// The tracker's frames while its workspace is being calibrated (levelled by the phone's tilt, then with the
// forward stroke being measured) have the workspace's axes.
const FRAMES = {camera: turn([[0, 0, -1], [1, 0, 0], [0, -1, 0]]), workspace: LEVEL, gravity_aligned: LEVEL, stroke_preview: LEVEL};

/**
 * A packet of the tracker's arm-target stream as {position (metres), rotation, frame}, or null when it carries
 * no usable pose (no hand, a weak stereo fit, no motion data). `rotation` is the hand's: its x from the little
 * finger's knuckle to the index finger's, y along the fingers, z out of the palm, which is the hand frame the
 * page uses. `frame` names the frame the pose is in and changes whenever the tracker's workspace is calibrated
 * again; poses from different frames must not be mixed.
 */
export function poseFromPacket(packet) {
 const axes = FRAMES[packet?.frame];
 const {position, orientation} = packet ?? {};
 if (packet?.status !== 'tracking' || !axes || position?.length !== 3 || !position.every(Number.isFinite) ||
     orientation?.length !== 3 || !orientation.every(row => row?.length === 3 && row.every(Number.isFinite))) return null;
 return {
  position: new Vector3(...position).multiplyScalar(.001).applyQuaternion(axes),
  rotation: turn(orientation).premultiply(axes).normalize(),
  frame: `${packet.frame}/${packet.generation ?? ''}`,
 };
}

export class CamTeleopControl extends StereoHandControl {
 /** Take a pose from poseFromPacket, measured at `time` (ms on the page's clock). */
 ingestPose(pose, time) {
  if (!Number.isFinite(time) || time <= this.lastTime) return;
  this.lastTime = time;
  this.position.coherent = this.rotation.coherent = false;
  this.fusion = null;
  // The tracker only publishes a pose when stereo supports it, so the range is always a measured one.
  this.depth.acceptedAt = time;
  this.rotation.push(pose.rotation, time);
  this.position.push(pose.position, time, 'stereo');
 }

 /** Forget the calibration: the hand has to be calibrated again before control can be enabled. */
 clearCalibration() {
  this.calibration = null;
  this.cameraToWorkspace.identity();
  this.axisGain.set(1, 1, 1);
  this.axisGainBack.set(1, 1, 1);
  this.restPoint = null;
  this.originOffset.set(0, 0, 0);
  this.enabled = false;
  this.anchor = null;
 }
}
