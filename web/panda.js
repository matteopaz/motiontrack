// The block task's hand pipeline (StereoHandControl, or the mouse) driving a
// simulated Panda. Instead of drawing a hand at the filtered pose, the pose is
// sent to panda_server.py as the gripper target, and the streamed scene is drawn.
import {
 AgXToneMapping, BoxGeometry, BufferAttribute, BufferGeometry, Color, CylinderGeometry, DirectionalLight,
 HemisphereLight, MathUtils, Matrix4, Mesh, MeshBasicMaterial, MeshStandardMaterial, PCFShadowMap, PerspectiveCamera,
 Plane, PlaneGeometry, Quaternion, Raycaster, RingGeometry, Scene, SphereGeometry, SRGBColorSpace, Vector2,
 Vector3, WebGLRenderer,
} from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {FRAME_MAX_AGE_MS, palmDownRotation, setFrameMaxAge, StereoHandControl} from './stereo-hand-control.js';
import {ingestPose, poseFromPacket} from './camteleop-pose.js';
import {CALIBRATION_STEPS as PLAIN_STEPS, PITCH_CALIBRATION_STEPS, HAND_UP_CALIBRATION_STEPS, MotionCalibration, truePitch} from './motion-calibration.js';
// The default since 2026-12-02 (user: "can we try calibrating pitch? ... have a lot of smoothing between the
// two", then "nice this is pretty good. save this to main"): calibration also asks for fingers down and a flat
// hand, and the gripper's lean is the fingers' lean stretched between those two readings (0 to 90 degrees), eased
// with PITCH_SMOOTH_SECONDS. ?pitch=<seconds> in the address sets the easing; ?pitch=off gives the mapping before
// it (the tracker's rotation as read, reaches only in the calibration), which keeps its own saved calibration.
const PITCH_PARAM = new URLSearchParams(location.search).get('pitch');
const PITCH_SMOOTH = PITCH_PARAM !== 'off';
const PITCH_SMOOTH_SECONDS = Number(PITCH_PARAM) > 0 ? Number(PITCH_PARAM) : .6;
const PITCH_FAVOUR = .2;
// The hand is held a quarter turn higher (user, 2026-12-02, after trying it: "this is perfect by the way the hand up
// make that main"): flat hand = gripper down, palm to the camera = gripper forward. See HAND_UP_CALIBRATION_STEPS.
// ?hand=down gives the mapping before it (fingers down = gripper down), which keeps its own saved calibration.
const HAND_UP = PITCH_SMOOTH && new URLSearchParams(location.search).get('hand') !== 'down';
const CALIBRATION_STEPS = HAND_UP ? HAND_UP_CALIBRATION_STEPS : PITCH_SMOOTH ? PITCH_CALIBRATION_STEPS : PLAIN_STEPS;

const element = id => document.getElementById(id);
const text = (id, value) => {
 const node = element(id);
 if (node.textContent !== value) node.textContent = value;
};
// TEST PATH (2026-12-02): ?receiver=<port> takes the camera viewer from a second stereo_server.py, the one fed by
// Matteo's CamTeleop phone app through camteleop_camera.py (SETUP.md, "Test: the CamTeleop phone app as the camera").
// Only where the pictures come from differs; such a tab keeps its own saved calibration. Without it: port 8765.
// The default since 2026-12-02 evening is 8775, the receiver fed by the CamTeleop phone app (user: "his app is
// better. keep that app"); ?receiver=8765 is the one our Stereo Bridge app posts to.
const RECEIVER_PORT = Number(new URLSearchParams(location.search).get('receiver')) || 8775;
const receiver = `http://127.0.0.1:${RECEIVER_PORT}`;
// TEST PATH (2026-12-02): ?tracker=camteleop takes the hand's pose from the cam-teleop tracker (through
// camteleop_relay.py; &relay=<port> and &trackerport=<port> name other ports) where the viewer's MediaPipe and stereo
// depth would give it. Calibration, mapping, keys and the arm are the same code; the saved calibration is its own.
// SETUP.md, "Test: the cam-teleop tracker as the hand source". Without the parameter nothing here runs.
// The default since 2026-12-02 night (user: "from this current setup with his tracker this is our main");
// ?tracker=mediapipe gives our own tracker (MediaPipe and our stereo depth) with its own saved calibration.
const TRACKER = new URLSearchParams(location.search).get('tracker') !== 'mediapipe';
// Its poses are used until they are this old (user, 2026-12-02: "raise cutoff"); the default page keeps 180 ms.
if (TRACKER) setFrameMaxAge(Number(new URLSearchParams(location.search).get('maxage')) || 280);
// Whose hand rotation: the tracker's own matrix (the default on this tab; user, 2026-12-02), or with
// &rotation=ours the one our code works out from its joints, as this tab did at first.
const TRACKER_ROTATION = new URLSearchParams(location.search).get('rotation') === 'ours' ? 'joints' : 'tracker';
const TRACKER_RELAY = `ws://127.0.0.1:${Number(new URLSearchParams(location.search).get('relay')) || 8768}/ws`;
const TRACKER_PICTURE = `http://127.0.0.1:${Number(new URLSearchParams(location.search).get('trackerport')) || 8767}/camera.jpg`;
let trackerAge = null, relayOpen = false;
// One sim process per port; `?port=8002` lets several tasks stay open in separate tabs.
const port = Number(new URLSearchParams(location.search).get('port')) || 8001;
let wantedTask = new URLSearchParams(location.search).get('task');
const simulator = `ws://127.0.0.1:${port}/ws`;
const preview = element('stereoFrame');
const viewport = element('simulation');

const scene = new Scene();
scene.up.set(0, 0, 1);
scene.background = new Color(0x18232b);
const renderer = new WebGLRenderer({antialias: true});
// On the tracker tab the scene is drawn at one pixel per CSS pixel and every other frame (user, 2026-12-02): the
// tracker's hand model shares the GPU with this drawing, and last night the lighter drawing took its time per
// frame from about 170 ms to 85-95. Poses are still sent on every frame. &draw=full draws as the normal tab does.
const LIGHT_DRAWING = TRACKER && new URLSearchParams(location.search).get('draw') !== 'full';
let drawnFrames = 0;
renderer.setPixelRatio(LIGHT_DRAWING ? 1 : Math.min(devicePixelRatio, 2));
renderer.outputColorSpace = SRGBColorSpace;
renderer.toneMapping = AgXToneMapping;
renderer.toneMappingExposure = 1.1;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = PCFShadowMap;
viewport.prepend(renderer.domElement);
const camera = new PerspectiveCamera(46, 1, .05, 30);
camera.up.set(0, 0, 1);
const orbit = new OrbitControls(camera, renderer.domElement);
orbit.enablePan = false;
orbit.minDistance = .6;
orbit.maxDistance = 3.2;
orbit.maxPolarAngle = Math.PI / 2 - .05;

const ambient = new HemisphereLight(0xe3edfd, 0x716454, 1.5);
ambient.position.set(0, 0, 1);
const key = new DirectionalLight(0xffe1c1, 2.4);
key.castShadow = true;
key.shadow.mapSize.set(2048, 2048);
Object.assign(key.shadow.camera, {left: -1.1, right: 1.1, top: 1.1, bottom: -1.1, near: .3, far: 5});
key.shadow.bias = -.0002;
key.shadow.normalBias = .003;
const fill = new DirectionalLight(0xb9d9ff, .7);
scene.add(ambient, key, key.target, fill);

new ResizeObserver(([entry]) => {
 const {width, height} = entry.contentRect;
 if (!width || !height) return;
 renderer.setSize(width, height, false);
 camera.aspect = width / height;
 camera.updateProjectionMatrix();
}).observe(viewport);

// Target marker: where the gripper is being asked to go.
const targetDot = new Mesh(new SphereGeometry(.009, 20, 14), new MeshBasicMaterial({
 color: 0xff2a1f, transparent: true, opacity: .9, depthTest: false,
}));
const targetRing = new Mesh(new RingGeometry(.021, .024, 40), new MeshBasicMaterial({
 color: 0xf3fff0, transparent: true, opacity: .7, depthWrite: false,
}));
targetDot.renderOrder = 2;
targetDot.visible = targetRing.visible = false;
scene.add(targetDot, targetRing);

let model = null;
let state = null;
let stateAt = -Infinity;
let socket = null;
let motion = null;
let geoms = [];
const ARM_OPACITY = .18;
const home = new Vector3();
const eef = new Vector3();

let input = null;
let lastFrame = -Infinity;
let frameTimes = [];
let feedStatus = null;
let darkCamera = null;
let mouseOpen = true;
const mouseGrip = new Vector3();
const ray = new Raycaster();
const pointer = new Vector2();
const plane = new Plane(new Vector3(0, 0, 1), 0);
const intersection = new Vector3();
let pointerKnown = false;
let mouseYaw = 0;
const vertical = new Vector3(0, 0, 1);

function geometryFor(geom, buffer) {
 const [a, b, c] = geom.size;
 if (geom.type === 7) {
  const mesh = model.meshes[geom.mesh];
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(new Float32Array(buffer, 12 * mesh.vertex, 3 * mesh.vertices), 3));
  geometry.setIndex(new BufferAttribute(new Uint32Array(buffer, 12 * mesh.face, 3 * mesh.faces), 1));
  geometry.computeVertexNormals();
  return geometry;
 }
 if (geom.type === 6) return new BoxGeometry(2 * a, 2 * b, 2 * c);
 if (geom.type === 5) return new CylinderGeometry(a, a, 2 * b, 28).rotateX(Math.PI / 2);
 if (geom.type === 2) return new SphereGeometry(a, 24, 16);
 if (geom.type === 0) return new PlaneGeometry(2 * (a || 10), 2 * (b || 10));
 // Capsules and ellipsoids are approximated; robosuite's visual geoms rarely use them.
 if (geom.type === 3) return new CylinderGeometry(a, a, 2 * b, 20).rotateX(Math.PI / 2);
 return new SphereGeometry(a, 16, 12);
}

function build(buffer) {
 for (const {mesh} of geoms) { scene.remove(mesh); mesh.geometry.dispose(); mesh.material.dispose(); }
 geoms = model.geoms.map(geom => {
  const robot = geom.body.startsWith('robot') || geom.body.startsWith('gripper');
  // Everything of the robot except the two fingers: arm links, stand and the gripper's body.
  const ghost = (robot || geom.body.startsWith('fixed_mount')) && !geom.body.endsWith('finger');
  const material = new MeshStandardMaterial({
   color: new Color().setRGB(...geom.rgba.slice(0, 3), SRGBColorSpace),
   roughness: robot ? .42 : .7, metalness: robot ? .25 : 0,
   // The robot is drawn as a faint ghost apart from its fingers, so it does not hide them or the objects.
   transparent: ghost || geom.rgba[3] < 1, opacity: ghost ? ARM_OPACITY * geom.rgba[3] : geom.rgba[3],
   depthWrite: !ghost,
  });
  const mesh = new Mesh(geometryFor(geom, buffer), material);
  mesh.castShadow = geom.type !== 0 && geom.body !== 'world' && !ghost;
  if (ghost) mesh.renderOrder = 1;  // after the opaque scene, so what is behind the arm shows through
  mesh.receiveShadow = true;
  scene.add(mesh);
  return {mesh, name: model.blocks[geom.body]};
 });
 home.set(...model.home.p);
 key.position.set(home.x - .5, .7, model.table_z + 1.6);
 key.target.position.set(home.x + .1, 0, model.table_z);
 fill.position.set(home.x + .8, -.9, model.table_z + .9);
 // Operator's view: behind the arm's shoulder, looking away along +X like the block task.
 camera.position.set(home.x - .95, -.8, model.table_z + 1.2);
 orbit.target.set(home.x + .16, .02, model.table_z + .04);
 orbit.update();
 orbit.saveState();
 motion = new StereoHandControl(home, element('gain').valueAsNumber);
 // The gripper is toggled with the space bar for now (user, 2026-12-01): the pinch opened and closed on its own
 // while the hand moved. 'pinch' brings the hand gesture back.
 motion.gripGesture = 'key';
 // As at 20:33 on 2026-11-30 ("the red dot tracking is perfect"): when stereo depth drops, hold the last depth 2 s.
 motion.depthHoldMs = 2000;
 // Hand filtering is the control's stock one (user, 2026-12-01 00:10: "go back to old perception"). The
 // heavier smoothing, speed caps, line-of-sight correction and 2 s depth hold are options on the control, off.
 try {
  const saved = JSON.parse(localStorage.getItem(CALIBRATION_KEY));
  if (saved?.version === CALIBRATION_VERSION) {
   calibration = {rotation: new Quaternion().fromArray(saved.q), rest: new Vector3().fromArray(saved.rest), hand: saved.hand,
    pitch: saved.pitch ?? null};
  }
 } catch { /* no usable saved calibration */ }
 const select = element('task');
 select.replaceChildren(...model.tasks.map(({name, label}) => new Option(label, name)));
 // With ?task=Name in the address: switch to that task once.
 if (wantedTask && wantedTask !== model.task && model.tasks.some(({name}) => name === wantedTask)) {
  send({type: 'task', name: wantedTask});
 }
 wantedTask = null;
 select.value = model.task;
 select.disabled = false;
 if (!input) setInput('phone');
}

// A new episode starts with the gripper back at its reset pose, so the hand
// mapping starts over too; otherwise the arm would race back to the old target.
function restart() {
 if (!motion) return;
 // The start pose is randomized per episode on the benchmark tasks.
 home.set(...state.home.p);
 // With a calibration, the hand's rest point is this pose.
 motion.center.copy(home);
 applyRanges();  // the arm's range depends on where this episode starts
 plane.constant = -(state.table_z + .02);
 mouseYaw = 0;
 motion.enabled = motion.started = false;
 motion.renderPosition.copy(home);
 motion.renderVelocity.set(0, 0, 0);
 motion.renderRotation.copy(palmDownRotation).multiply(gripToFingers);  // fingers down = gripper down
 gripSpin = 0;
 pitchForward = false; pitchSince = null; pitchSmooth = 0;
 steadyStarted = false;
 motion.gripOpen = mouseOpen = true;
 mouseGrip.copy(home);
 pointerKnown = false;
}

function apply(next) {
 const fresh = !state || next.epoch !== state.epoch;
 state = next;
 stateAt = performance.now();
 if (fresh) restart();
 const poses = state.poses;
 for (let i = 0; i < geoms.length; i++) {
  const mesh = geoms[i].mesh, o = 7 * i;
  mesh.position.set(poses[o], poses[o + 1], poses[o + 2]);
  mesh.quaternion.set(poses[o + 4], poses[o + 5], poses[o + 6], poses[o + 3]);
 }
 eef.set(...state.eef.p);
}

function connect() {
 const ws = new WebSocket(simulator);
 ws.binaryType = 'arraybuffer';
 let pending = null;
 ws.onmessage = event => {
  if (typeof event.data !== 'string') {
   model = pending;
   state = null;
   build(event.data);
   apply(model);
   socket = ws;
   return;
  }
  const message = JSON.parse(event.data);
  if (message.type === 'model') pending = message;
  else if (message.type === 'state' && socket === ws) apply(message);
 };
 ws.onclose = () => {
  if (socket === ws) socket = null;
  if (motion) motion.enabled = false;
  setTimeout(connect, 1000);
 };
}

const send = message => { if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(message)); };

function setInput(next) {
 if (input === next) return;
 send({type: 'hold'});
 motion?.resetTracking();
 input = next;
 lastFrame = -Infinity;
 frameTimes = [];
 feedStatus = darkCamera = null;
 pointerKnown = false;
 if (state) { mouseGrip.copy(eef); mouseOpen = !state.closed; }
 viewport.dataset.mouse = String(next === 'mouse');
 orbit.enabled = next !== 'mouse';
 for (const mode of ['phone', 'mouse'])
  element(mode + 'Mode').setAttribute('aria-pressed', String(next === mode));
 for (const id of ['previewPanel', 'gainControl', 'phoneActions']) element(id).hidden = next === 'mouse';
 preview.src = next === 'phone' && !TRACKER ? receiver + '/stereo?embed=1' : 'about:blank';
 text('controlsHint', next === 'phone'
  ? 'Space: close or open the gripper · E: enable control · R: reset · S: save run · Q: recalibrate · Esc: pause'
  : 'Move to aim. Click to close or open the gripper. Scroll up to lift. Q and E turn the gripper.');
 if (next === 'mouse') orbit.reset();
}

function aimMouse() {
 if (!pointerKnown || !state) return;
 ray.setFromCamera(pointer, camera);
 if (!ray.ray.intersectPlane(plane, intersection)) return;
 mouseGrip.x = MathUtils.clamp(intersection.x, ...state.limits.x);
 mouseGrip.y = MathUtils.clamp(intersection.y, ...state.limits.y);
}

function updatePointer(event) {
 const bounds = renderer.domElement.getBoundingClientRect();
 pointer.set(2 * (event.clientX - bounds.left) / bounds.width - 1,
  1 - 2 * (event.clientY - bounds.top) / bounds.height);
 pointerKnown = true;
 aimMouse();
}
renderer.domElement.addEventListener('pointermove', event => {
 if (input === 'mouse') updatePointer(event);
});
renderer.domElement.addEventListener('pointerdown', event => {
 if (input !== 'mouse' || event.button !== 0) return;
 updatePointer(event);
 mouseOpen = !mouseOpen;
});
renderer.domElement.addEventListener('wheel', event => {
 if (input !== 'mouse' || !state) return;
 event.preventDefault();
 const pixels = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? 100 : 1);
 mouseGrip.z = MathUtils.clamp(mouseGrip.z - pixels * .00045, ...state.limits.z);
 updatePointer(event);
}, {passive: false});

window.addEventListener('message', event => {
 if (TRACKER || input !== 'phone' || !motion || event.origin !== receiver || event.source !== preview.contentWindow ||
     event.data?.type !== 'stereo-pose') return;
 takeFrame(event.data, time => motion.ingest(event.data, time));
});
// One frame's worth of hand tracking: `frame` says when the Mac received the pictures and how tracking went;
// ingest(time) gives the control the hand, measured at `time` on the page's clock.
function takeFrame(frame, ingest) {
 const now = performance.now();
 const age = Date.now() - frame.receivedAt;
 if (!Number.isFinite(age) || age < 0 || age > 1000) return;
 lastFrame = now;
 feedStatus = frame.trackingStatus;
 darkCamera = frame.darkCamera;
 if (age > FRAME_MAX_AGE_MS) return;
 ingest(now - age);
 frameTimes.push(now);
 if (calibrating && motion.positionAt(now)) {
  const sample = motion.position.latest;
  // Only measured depth counts here: an estimated or held depth would bend the axes.
  const fingers = motion.rotation.recent(now) ? fingersNow.set(0, 1, 0).applyQuaternion(motion.rotation.latest.value) : null;
  if (sample.source === 'stereo' && sample.time !== calibrating.lastTime &&
      calibrating.push(sample.value, calibrating.lastTime = sample.time, fingers) &&
      calibrating.done) finishCalibration();
 }
}
// TEST PATH: the cam-teleop tracker's poses, from the relay, take the same way in as the viewer's frames.
function connectRelay() {
 const ws = new WebSocket(TRACKER_RELAY);
 ws.onopen = () => { relayOpen = true; };
 ws.onmessage = event => {
  if (input !== 'phone' || !motion) return;
  const packet = JSON.parse(event.data);
  if (!Number.isFinite(packet.received_age_ms)) return;  // no tracker, or it has no camera frames
  const pose = poseFromPacket(packet, {rotationFrom: TRACKER_ROTATION});
  trackerAge = packet.age_ms;
  takeFrame({receivedAt: Date.now() - packet.received_age_ms, trackingStatus: packet.status, darkCamera: null},
   time => { if (pose) ingestPose(motion, pose, time); });
 };
 ws.onclose = () => { relayOpen = false; setTimeout(connectRelay, 1000); };
}
if (TRACKER) {
 connectRelay();
 // The tracker's own picture of the wide lens with the hand it found drawn in, five times a second, mirrored as
 // the viewer's is. It answers with nothing while it has no fresh frame; the last picture then stays.
 const picture = document.createElement('canvas'), shot = new Image();
 picture.style.cssText = 'display:block;width:100%;aspect-ratio:16/9;background:#0b100c;transform:scaleX(-1)';
 preview.replaceWith(picture);
 shot.onload = () => {
  picture.width = shot.naturalWidth; picture.height = shot.naturalHeight;
  picture.getContext('2d').drawImage(shot, 0, 0);
 };
 setInterval(() => {
  if (input === 'phone' && !document.hidden && !element('previewBody').hidden) shot.src = TRACKER_PICTURE + '?' + Date.now();
 }, 200);
}

// Pausing stops the arm where it is and leaves the gripper as it was, so a
// held block is not dropped.
function pause() {
 if (motion) motion.enabled = false;
 pointerKnown = false;
 send({type: 'hold'});
}
element('phoneMode').onclick = () => setInput('phone');
element('mouseMode').onclick = () => setInput('mouse');
element('togglePreview').onclick = () => {
 const body = element('previewBody');
 body.hidden = !body.hidden;
 element('togglePreview').setAttribute('aria-expanded', String(!body.hidden));
 text('togglePreview', body.hidden ? 'Show' : 'Hide');
};
element('enable').onclick = () => {
 if (!motion || !state) return;
 if (motion.enabled) return pause();
 // Resume from where the gripper actually is, and keep its current grip.
 motion.renderPosition.copy(eef);
 if (motion.enable(performance.now())) {
  motion.gripOpen = !state.closed;
  // Start from the hand's orientation right now, not from the one left over from before the pause or from
  // Recenter (which would swing the arm toward that old pose first).
  motion.renderRotation.copy(motion.rotation.latest.value).premultiply(motion.cameraToWorkspace);
 }
};
// Calibration by moving the hand: rest, then reach forward, up, down, left and right. It replaces Recenter.
let calibrating = null, calibrationNote = '';
const fingersNow = new Vector3(), pitchAxis = new Vector3(), pitchFix = new Quaternion();
const straightDown = new Vector3(0, 0, -1);
// Turns a hand rotation (workspace frame) so its fingers sit at their true angle from straight down, using the
// tracker's readings at the three calibration poses; the fingers stay in the same vertical plane, and the
// hand's roll and heading are untouched.
// Pitch is two-state (user, 2026-12-01 late): the gripper points straight down or level, forward, and moves
// smoothly between the two. Measured live with continuous pitch: the command jumped up to 50 degrees in a tick
// and the arm could not follow. A flat hand pointing at the phone is the pose the tracker reads worst, so the
// state does not rest on single readings there: it changes only on a steady reading (longer to go back down
// than to go forward), there is a wide band in between where nothing changes, and it is held while the hand
// is not tracked.
// Off (user, 2026-12-02: "take away binary pitch the roll is weird now"): pitch follows the fingers continuously.
const PITCH_BINARY = false;
const PITCH = {forwardAbove: 60, downBelow: 32, forwardMs: 150, downMs: 300, seconds: .22};
let pitchForward = false, pitchSince = null, pitchSmooth = 0;
// Roll (the hand's turn about its own fingers) is smoothed more than the rest (user, 2026-12-02: "filter roll a
// bit, it is quite noisy"). The fingers' direction passes through untouched; only the turn about it is eased,
// with this time constant, so pitch, heading and position respond as before.
const ROLL_SECONDS = .25;
const steadyRotation = new Quaternion(), rollSwing = new Quaternion(), rollTwist = new Quaternion();
const steadyFingers = new Vector3(), rollError = new Quaternion();
let steadyStarted = false;
// With the fingers pointing down the roll is eased more (user, 2026-12-02: "roll is very twitchy when hand is
// pointing down can we do some smoothing there"): ROLL_DOWN_SECONDS at a lean of 0, ROLL_SECONDS from 45 degrees up.
const ROLL_DOWN_SECONDS = Number(new URLSearchParams(location.search).get('rolldown')) || .8;
function rollSeconds() {
 if (!PITCH_SMOOTH || HAND_UP || !calibration?.pitch) return ROLL_SECONDS;  // hand up: the gripper is down with a flat hand, whose roll reads well
 return ROLL_DOWN_SECONDS + (ROLL_SECONDS - ROLL_DOWN_SECONDS) * MathUtils.clamp(pitchSmooth / 45, 0, 1);
}
function steadyRoll(rotation, dt) {
 if (!steadyStarted) { steadyRotation.copy(rotation); steadyStarted = true; return rotation; }
 // Carry the smoothed hand over to the new fingers direction by the shortest turn (which adds no roll) ...
 fingersNow.set(0, 1, 0).applyQuaternion(rotation);
 steadyFingers.set(0, 1, 0).applyQuaternion(steadyRotation);
 steadyRotation.premultiply(rollSwing.setFromUnitVectors(steadyFingers, fingersNow));
 // ... then what is left between it and the new reading is a turn about the fingers: take part of it.
 rollError.copy(rotation).multiply(steadyRotation.clone().invert());
 let angle = 2 * Math.atan2(rollError.x * fingersNow.x + rollError.y * fingersNow.y + rollError.z * fingersNow.z, rollError.w);
 if (angle > Math.PI) angle -= 2 * Math.PI;
 if (angle < -Math.PI) angle += 2 * Math.PI;
 steadyRotation.premultiply(rollTwist.setFromAxisAngle(fingersNow, angle * (1 - Math.exp(-dt / rollSeconds())))).normalize();
 return rotation.copy(steadyRotation);
}
function updatePitch(now, dt, rotation, tracked) {
 if (PITCH_SMOOTH) {
  // Held while the hand is not tracked; otherwise eased toward the stretched reading, never past level.
  if (!calibration?.pitch || !tracked) return;
  fingersNow.set(0, 1, 0).applyQuaternion(rotation);
  const read = Math.min(90, truePitch(Math.acos(MathUtils.clamp(-fingersNow.z, -1, 1)) * 180 / Math.PI, calibration.pitch));
  // The whole range is available, but 0, 45 and 90 degrees are favoured (user: "favoring either extreme or -45"):
  // near each of them the lean changes PITCH_FAVOUR times slower than the hand's, and faster in between.
  const wanted = read - (1 - PITCH_FAVOUR) * 45 * Math.sin(2 * Math.PI * read / 45) / (2 * Math.PI);
  pitchSmooth += (wanted - pitchSmooth) * (1 - Math.exp(-dt / PITCH_SMOOTH_SECONDS));
  return;
 }
 if (calibration?.pitch && tracked) {
  fingersNow.set(0, 1, 0).applyQuaternion(rotation);
  const reading = truePitch(Math.acos(MathUtils.clamp(-fingersNow.z, -1, 1)) * 180 / Math.PI, calibration.pitch);
  const wantsChange = pitchForward ? reading < PITCH.downBelow : reading > PITCH.forwardAbove;
  if (!wantsChange) pitchSince = null;
  else {
   pitchSince ??= now;
   if (now - pitchSince >= (pitchForward ? PITCH.downMs : PITCH.forwardMs)) {
    pitchForward = !pitchForward;
    pitchSince = null;
   }
  }
 } else pitchSince = null;
 pitchSmooth += ((pitchForward ? 90 : 0) - pitchSmooth) * (1 - Math.exp(-dt / PITCH.seconds));
}
// Off (user, 2026-12-02: "go back to the iteration before"): the hand's rotation is used as the tracker reads it.
const PITCH_CORRECTION = false;
function correctPitch(rotation) {
 if (!(PITCH_CORRECTION || PITCH_SMOOTH) || !calibration?.pitch) return rotation;
 fingersNow.set(0, 1, 0).applyQuaternion(rotation);
 const measured = Math.acos(MathUtils.clamp(-fingersNow.z, -1, 1)) * 180 / Math.PI;
 pitchAxis.crossVectors(straightDown, fingersNow);
 if (pitchAxis.lengthSq() < 1e-6) pitchAxis.set(1, 0, 0).applyQuaternion(rotation);  // fingers vertical: tip about the knuckle line
 pitchFix.setFromAxisAngle(pitchAxis.normalize(), ((PITCH_BINARY || PITCH_SMOOTH ? pitchSmooth : truePitch(measured, calibration.pitch)) - measured) * Math.PI / 180);
 return rotation.premultiply(pitchFix);
}
// Bumped when the calibration's meaning changes, so an older saved one is not reused.
const CALIBRATION_VERSION = 5;
const CALIBRATION_KEY = (HAND_UP ? 'panda-motion-calibration-hand-up' : PITCH_SMOOTH ? 'panda-motion-calibration-pitch' : 'panda-motion-calibration') +
 (TRACKER ? '-tracker-camteleop' : RECEIVER_PORT === 8765 ? '' : '-receiver-' + RECEIVER_PORT);  // test path: another camera source, another saved calibration
// What a calibration measures: the camera-to-workspace rotation, the hand's rest point, and how far the hand
// reached from rest in each direction (metres). The gains are NOT stored: they are worked out from these and
// the arm's range from wherever the current episode starts, so the hand's full reach is always the arm's full
// reach, also from a paired start that differs from the start the calibration was made at.
let calibration = null, pitchNote = '';
const WORK_SIDE = Infinity, WORK_UP = Infinity;  // no extra limit: the arm's whole box (limits of .30 were tried and withdrawn)
function armReach() {
 // How far the arm can go from its start pose: forward as far as a straight-down gripper reaches at this height,
 // back to the near edge, and up, down and sideways to the edges of its box.
 const {x, y, z} = state.limits;
 return {
  // Sideways and upward the arm's box is far bigger than any task needs (50 cm each side, 50 cm up): matching
  // the hand's reach to all of it sent the arm into its corners, where it folds against its joint stops.
  // WORK_SIDE and WORK_UP keep the mapped range to the working area over the table.
  forward: state.reach.forward_x - home.x, back: home.x - x[0],
  up: Math.min(z[1] - home.z, WORK_UP), down: home.z - z[0],
  left: Math.min(y[1] - home.y, WORK_SIDE), right: Math.min(home.y - y[0], WORK_SIDE),
 };
}
// Match the hand's reach to the arm's from the current start: each direction gets its own gain, so the hand's
// extreme that way is the arm's extreme that way (the price is a change of gain at the rest point).
function applyRanges() {
 if (!calibration || !state || !motion) return;
 const arm = armReach(), hand = calibration.hand;
 const gain = (armRange, handRange) => MathUtils.clamp(Math.max(armRange, .02) / Math.max(handRange, .02), .3, 8);
 // The calibration has no backward reach: behind the rest point the forward gain is used.
 const forward = gain(arm.forward, hand.forward);
 motion.calibrate(calibration.rotation, new Vector3(forward, gain(arm.left, hand.left), gain(arm.up, hand.up)),
  new Vector3(forward, gain(arm.right, hand.right), gain(arm.down, hand.down)), calibration.rest, null);
 const cm = value => Math.round(100 * value);
 calibrationNote = `Your reach → the arm's: forward ${cm(hand.forward)} → ${cm(arm.forward)} cm, ` +
  `left ${cm(hand.left)} → ${cm(arm.left)}, right ${cm(hand.right)} → ${cm(arm.right)}, ` +
  `up ${cm(hand.up)} → ${cm(arm.up)}, down ${cm(hand.down)} → ${cm(arm.down)}.` + pitchNote;
}
function finishCalibration() {
 const result = calibrating.result(armReach());
 calibrating = null;
 if (result.error) {
  calibrationNote = result.error + ' Press Calibrate to try again.';
  return;
 }
 calibration = {rotation: result.rotation, rest: result.rest, hand: result.hand, pitch: result.pitch};
 const shown = value => value === null ? '—' : Math.round(value) + '°';
 pitchNote = ` Pitch readings: down ${shown(result.pitchRead.down)}, flat ${shown(result.pitchRead.flat)}, up ${shown(result.pitchRead.up)}` +
  (result.pitch ? (result.pitch.up === null ? ' (mapped to 0° and 90°).' : ' (mapped to 0°, 90°, 180°).') : ' — too close together to use; pitch is not corrected. Recalibrate.');
 if (result.pitchRead.down === null) pitchNote = '';
 element('gain').value = 1;
 element('gain').dispatchEvent(new Event('input'));
 localStorage.setItem(CALIBRATION_KEY, JSON.stringify({q: result.rotation.toArray(), rest: result.rest.toArray(),
  hand: result.hand, pitch: result.pitch, version: CALIBRATION_VERSION}));
 applyRanges();
}
element('calibrate').onclick = () => {
 if (!motion || !state) return;
 if (calibrating) { calibrating = null; calibrationNote = 'Calibration cancelled.'; return; }
 pause();
 calibrationNote = '';
 calibrating = new MotionCalibration(CALIBRATION_STEPS);
};
// Space bar or finger pinch for the gripper (user, 2026-12-02: "have a button to switch between finger pinch and
// spacebar pinch"). It starts on the space bar every time the page loads.
element('gripMode').onclick = event => {
 if (!motion) return;
 motion.gripGesture = motion.gripGesture === 'key' ? 'pinch' : 'key';
 event.target.textContent = motion.gripGesture === 'key' ? 'Gripper: space bar' : 'Gripper: finger pinch';
 event.target.blur();
};
// The Hand tracking menu (user, 2026-12-02): choosing the other tracker loads the page again with it. Each keeps
// its own saved calibration. The page cannot start the programs behind them: see SETUP.md.
element('tracker').value = TRACKER ? 'camteleop' : 'mediapipe';
element('tracker').onchange = event => {
 const address = new URL(location.href);
 if (event.target.value === 'mediapipe') address.searchParams.set('tracker', 'mediapipe');
 else address.searchParams.delete('tracker');
 location.href = address.href;
};
element('resetView').onclick = () => { orbit.reset(); aimMouse(); };
element('resetScene').onclick = () => send({type: 'reset'});
element('task').onchange = event => {
 event.target.disabled = true;
 send({type: 'task', name: event.target.value});
 event.target.blur();
};
// Paired start: every reset restores the first state of the chosen robomimic demo.
const pairWith = (dataset, index) => send(dataset ? {type: 'demo', dataset, index} : {type: 'demo'});
element('dataset').onchange = event => { pairWith(event.target.value, 0); event.target.blur(); };
element('demoIndex').onchange = event => {
 const count = state?.demos[element('dataset').value] ?? 1;
 pairWith(element('dataset').value, MathUtils.clamp(Math.round(event.target.valueAsNumber) || 0, 0, count - 1));
 event.target.blur();
};
element('nextDemo').onclick = () => {
 if (state?.demo) pairWith(state.demo.dataset, (state.demo.index + 1) % state.demos[state.demo.dataset]);
};
element('saveRun').onclick = () => send({type: 'save', source: input});
element('gain').addEventListener('input', event => {
 const gain = Number(event.target.value);
 motion?.setGain(gain, performance.now());
 text('gainValue', gain.toFixed(1) + '×');
});
window.addEventListener('keydown', event => {
 if (event.code === 'Escape') pause();
 if (event.code === 'Space' && !event.repeat && input === 'phone' && motion?.gripGesture === 'key') {
  // Space would also press whichever button has focus: take the focus away and swallow the key.
  event.preventDefault();
  document.activeElement?.blur?.();
  motion.gripOpen = !motion.gripOpen;
 }
 // Keys for collecting demonstrations quickly (user, 2026-12-02): R resets the scene, S saves the run, and with the
 // phone E enables control and Q recalibrates (with the mouse Q and E turn the gripper). Each presses its button,
 // so a disabled button means the key does nothing. Not while typing in a field, and not with a modifier held.
 const typing = ['INPUT', 'SELECT', 'TEXTAREA'].includes(event.target?.tagName);
 if (!typing && !event.repeat && !event.metaKey && !event.ctrlKey && !event.altKey) {
  const button = {KeyR: 'resetScene', KeyS: 'saveRun', ...(input === 'phone' ? {KeyE: 'enable', KeyQ: 'calibrate'} : {})}[event.code];
  if (button && !element(button).disabled) { document.activeElement?.blur?.(); element(button).click(); }
 }
 // The mouse has no wrist, so two keys turn the gripper about vertical.
 const turn = input === 'mouse' && !event.metaKey && !event.ctrlKey && {KeyQ: 1, KeyE: -1}[event.code];
 if (turn) mouseYaw = MathUtils.clamp(mouseYaw + turn * Math.PI / 24, -Math.PI, Math.PI);
});
document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });

// true: gripper locked pointing down, spin only (the default in NVIDIA Isaac Lab's hand teleop, and what most
// working bare-hand projects do). false: the gripper takes the hand's full orientation.
const GRIPPER_DOWN = false;
// The gripper points where the hand's fingers point (user, 2026-12-01 evening): the hand's +y (along the fingers)
// becomes the gripper's pointing axis; the knuckle line stays the gripper's x. Fingers down = gripper down.
const fingersToGrip = new Quaternion().setFromAxisAngle(new Vector3(1, 0, 0), -Math.PI / 2);
const gripToFingers = fingersToGrip.clone().invert();
const knuckleLine = new Vector3();
let gripSpin = 0;
const hudRotation = new Quaternion(), hudHome = new Quaternion(), hudAxis = new Vector3();
const palmUndo = palmDownRotation.clone().invert();
// Turn about the vertical (degrees, counter-clockwise positive seen from above) and lean from it, of a rotation.
function turnAndLean(q) {
 const forward = hudAxis.set(1, 0, 0).applyQuaternion(q);
 const turn = Math.round(MathUtils.radToDeg(Math.atan2(forward.y, forward.x)));
 const lean = Math.round(MathUtils.radToDeg(Math.acos(MathUtils.clamp(hudAxis.set(0, 0, 1).applyQuaternion(q).z, -1, 1))));
 return {turn, lean};
}
function updateHud(now, active) {
 const live = Boolean(socket && state && now - stateAt < 500);
 if (live) {
  const seconds = state.elapsed.toFixed(1) + ' s';
  element('taskStatus').dataset.success = String(state.success);
  text('taskStatus', state.success ? 'Success in ' + seconds
   : !state.scored ? state.goal : state.elapsed ? state.goal + ' ' + seconds : state.goal);
  updateBenchmark();
 }
 const lag = live && state.following ? Math.hypot(...state.target.p.map((v, i) => v - state.eef.p[i])) : null;
 text('lag', lag === null ? 'Lag —' : 'Lag ' + (100 * lag).toFixed(1) + ' cm');
 // What the page reads from the hand, and what the gripper actually did, so a turn that does not come through
 // can be traced to tracking (hand number does not change) or to the arm (hand changes, gripper does not).
 const handPose = input === 'phone' && motion && motion.rotation.recent(now) ? turnAndLean(
  correctPitch(hudRotation.copy(motion.rotation.latest.value).premultiply(motion.cameraToWorkspace)).multiply(fingersToGrip).multiply(palmUndo)) : null;
 const [gw, gx, gy, gz] = state?.eef.q ?? [];
 const [hw, hx, hy, hz] = state?.home.q ?? [];
 const gripPose = live ? turnAndLean(hudRotation.set(gx, gy, gz, gw).multiply(hudHome.set(hx, hy, hz, hw).invert())) : null;
 text('handTurn', (handPose ? `Hand turn ${handPose.turn}° · lean ${handPose.lean}°` : 'Hand turn — · lean —') +
  (gripPose ? ` → gripper ${gripPose.turn}°` : ''));
 if (live) text('objectStatus', (state.closed ? 'Gripper closed' : 'Gripper open') +
  ' · ' + Math.round(1000 * state.opening) + ' mm');
 element('objectStatus').dataset.selected = String(live && state.closed && state.opening > .012);
 if (!live) {
  element('motionStatus').dataset.active = 'false';
  element('enable').disabled = element('calibrate').disabled = true;
  text('motionStatus', model ? 'Panda sim disconnected' : 'Connecting to the Panda sim');
  text('handHint', 'Start it with “npm run panda”.');
  return;
 }
 if (state.error || !state.owner) {
  element('motionStatus').dataset.active = 'false';
  text('motionStatus', state.error ? 'Simulation error' : 'Another page is in control');
  text('handHint', state.error ? state.error + ' Select Reset scene.' : 'Close the other Panda page to control the arm here.');
  return;
 }
 if (input === 'mouse') {
  element('motionStatus').dataset.active = String(active);
  text('motionStatus', active ? 'Mouse control' : 'Mouse control paused');
  text('handHint', active ? 'The dot is the target; the gripper follows it.' : 'Move over the table to start.');
  return;
 }
 const orientation = motion.rotation.recent(now);
 const position = motion.positionAt(now);
 const ready = Boolean(orientation && position);
 const receiving = now - lastFrame < 600;
 element('enable').disabled = Boolean(calibrating) || !motion.calibration || (!motion.enabled && !ready);
 element('calibrate').disabled = !ready && !calibrating;
 text('calibrate', calibrating ? 'Cancel' : motion.calibration ? 'Recalibrate' : 'Calibrate');
 element('motionStatus').dataset.active = String(active);
 text('enable', motion.enabled ? 'Pause control' : 'Enable control');
 text('motionStatus', !receiving ? 'Waiting for iPhone'
  : darkCamera && !position ? darkCamera[0].toUpperCase() + darkCamera.slice(1) + ' camera is too dark'
  : feedStatus === 'tracker-starting' ? 'Loading hand tracker'
  : !orientation ? 'Hand out of view'
  : !position ? 'Depth unavailable'
  : calibrating ? `Calibrating · step ${calibrating.index + 1} of ${CALIBRATION_STEPS.length}`
  : active ? (position.source === 'bridge' ? 'Following hand · depth held'
   : position.source === 'mono' ? 'Following hand · estimated depth' : 'Following hand')
  : 'Hand ready');
 text('handHint', !receiving ? (!TRACKER ? 'Open Stereo Bridge on the iPhone.' : relayOpen ? 'Start the cam-teleop tracker and open CamTeleop on the iPhone.' : 'Start the relay: npm run camteleop:relay.')
  : darkCamera && !position ? 'Check that both rear lenses are uncovered and well lit.'
  : !orientation ? 'Show one hand to both rear cameras.'
  : !position ? 'Translation holds until stereo depth returns.'
  : calibrating ? calibrating.step.prompt
  : active ? 'The gripper points where your fingers point: fingers down is gripper down. Space bar closes and opens it.'
  : !motion.calibration ? (calibrationNote || 'Press Calibrate, then follow the six prompts here.')
  : (calibrationNote ? calibrationNote + ' ' : '') + 'Enable control. The arm goes to where your hand is in its range.');
 text('depth', position ? Math.round(-100 * position.value.x) + ' cm' +
  (position.source === 'bridge' ? ' held' : position.source === 'mono' ? ' estimated' : '') : 'Depth —');
 frameTimes = frameTimes.filter(time => now - time < 1000);
 text('fps', receiving ? frameTimes.length + ' fps' + (TRACKER && Number.isFinite(trackerAge) ? ' · ' + Math.round(trackerAge) + ' ms old' : '') : '— fps');
}

const setNames = {ph: 'Expert demo', mh: 'Mixed demo'};
let datasetKey = null;
function updateBenchmark() {
 const sets = Object.keys(state.demos);
 element('benchmark').hidden = !state.scored;
 element('taskStatus').classList.toggle('paired', state.scored);
 if (!state.scored) return;
 const select = element('dataset'), index = element('demoIndex');
 const key = state.task + sets.join();
 if (key !== datasetKey) {
  datasetKey = key;
  select.replaceChildren(new Option('Random start', ''), ...sets.map(name => new Option(setNames[name], name)));
 }
 const demo = state.demo;
 if (document.activeElement !== select) select.value = demo ? demo.dataset : '';
 if (document.activeElement !== index) index.value = demo ? demo.index : 0;
 if (demo) index.max = state.demos[demo.dataset] - 1;
 index.disabled = element('nextDemo').disabled = !demo;
 const run = state.run;
 // Only a run that has succeeded can be saved (user, 2026-12-02): a save before success wrote the run cut off
 // there, marked failed, and the run could not be saved again once it did succeed.
 element('saveRun').disabled = !run.steps || run.saved || !state.success;
 text('saveRun', run.saved ? 'Saved' : 'Save run');
 text('runStatus', (demo ? 'Human: ' + demo.seconds.toFixed(1) + ' s · ' : '') + run.count + ' saved');
}

const target = new Vector3();
const reachOffset = new Vector3();
const handTarget = new Vector3(), reachClamped = new Vector3();
// Keep a point inside the box over the table and within the arm's reach from its shoulder
// (pulled in sideways at the same height), as the sim does.
function clampReach(point) {
 const {x, y, z} = state.limits;
 point.set(MathUtils.clamp(point.x, ...x), MathUtils.clamp(point.y, ...y), MathUtils.clamp(point.z, ...z));
 // Furthest the fingertips can get from the shoulder; the sim works out the exact limit and gripper tilt.
 const [cx, cy, cz] = state.reach.center;
 const dx = point.x - cx, dy = point.y - cy, dz = point.z - cz;
 const allowed = Math.sqrt(Math.max(state.reach.radius ** 2 - dz ** 2, 0));
 const horizontal = Math.hypot(dx, dy);
 if (horizontal > allowed) {
  point.x = cx + dx * allowed / horizontal;
  point.y = cy + dy * allowed / horizontal;
 }
 return point;
}
const rotation = new Quaternion();
let previous = performance.now();
let lastHud = -Infinity;
function draw(now) {
 const dt = Math.min(.05, Math.max(0, (now - previous) / 1000));
 previous = now;
 const mouse = input === 'mouse';
 const usable = Boolean(socket && state && motion && !state.error && state.owner);
 const active = usable && (mouse ? pointerKnown : motion.enabled && motion.ready(now));
 if (usable && !mouse && motion.enabled && motion.anchor && !motion.restPoint && motion.positionAt(now)) {
  // Pushing the hand past the edge of the arm's reach slides the mapping along with it, so the arm moves
  // again as soon as the hand comes back, instead of only after the whole overshoot is undone.
  motion.target(handTarget);
  motion.origin.add(reachOffset.copy(clampReach(reachClamped.copy(handTarget))).sub(handTarget));
 }
 if (usable && !mouse) {
  motion.render(now, dt);
  updatePitch(now, dt, motion.renderRotation, Boolean(motion.rotation.recent(now)));
 }
 if (active) {
  target.copy(mouse ? mouseGrip : motion.renderPosition);
  if (mouse) rotation.setFromAxisAngle(vertical, mouseYaw).multiply(palmDownRotation);
  // GRIPPER_DOWN: the gripper always points straight down and only spins. Its spin is the direction of the
  // hand's knuckle line (thumb side to little-finger side) seen from above, so turning the hand about the
  // vertical spins the gripper, and no tilt of the hand can lean it. Otherwise the gripper is the hand, rigidly:
  // palm down with fingers forward is straight down, and it turns and tilts with the hand.
  else if (GRIPPER_DOWN) {
   knuckleLine.set(1, 0, 0).applyQuaternion(motion.renderRotation);
   // With the knuckle line near vertical there is no heading to read: keep the last spin.
   if (Math.hypot(knuckleLine.x, knuckleLine.y) > .35) gripSpin = Math.atan2(-knuckleLine.x, knuckleLine.y);
   rotation.setFromAxisAngle(vertical, gripSpin).multiply(palmDownRotation);
  } else correctPitch(steadyRoll(rotation.copy(motion.renderRotation), dt)).multiply(fingersToGrip);
  if (!mouse) {
   target.copy(clampReach(motion.renderPosition));
  }
  send({type: 'pose', epoch: state.epoch, p: target.toArray(), q: rotation.toArray(),
   open: mouse ? mouseOpen : motion.gripOpen});
 }
 targetDot.visible = targetRing.visible = active;
 if (active) {
  targetDot.position.copy(target);
  targetRing.position.set(target.x, target.y, state.table_z + .001);
 }
 if (!LIGHT_DRAWING || drawnFrames++ % 2 === 0) renderer.render(scene, camera);
 if (now - lastHud > 65) {
  updateHud(now, active);
  lastHud = now;
 }
 requestAnimationFrame(draw);
}

connect();
requestAnimationFrame(draw);

element('refocus').addEventListener('click', () => fetch(`${receiver}/api/stereo/refocus`, {method: 'POST', mode: 'no-cors'}));
