import {PerspectiveCamera, Scene, Vector3, WebGLRenderer} from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {HAND_HOME, setupHandTable, resizeHandTableCamera} from './hand-table-scene.js';
import {createMeshHand} from './mesh-hand.js';
import {FRAME_MAX_AGE_MS, StereoHandControl, palmDownRotation} from './stereo-hand-control.js';

const table = document.querySelector('#table');
const status = document.querySelector('#status');
const feed = document.querySelector('#feed');
const feedUrl = new URL(location.port === '8000'
  ? 'http://127.0.0.1:8765/stereo?embed=1' : '/stereo.html?embed=1', location.href);
const scene = new Scene();
const renderer = new WebGLRenderer({antialias: true});
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
table.append(renderer.domElement);
const camera = new PerspectiveCamera(49, 1, .02, 15);
camera.up.set(0, 0, 1);
const orbit = new OrbitControls(camera, renderer.domElement);
setupHandTable(scene, renderer, camera, orbit);
camera.position.set(-.43, -.15, .86);
orbit.target.set(.055, 0, .365);
orbit.update();
orbit.saveState();

const hand = createMeshHand();
hand.object.traverse(part => { if (part.isMesh) part.castShadow = true; });
scene.add(hand.object);
const center = new Vector3(...HAND_HOME);
const motion = new StereoHandControl(center, 1);
motion.reference = palmDownRotation;
motion.renderRotation.copy(palmDownRotation);

new ResizeObserver(([entry]) => {
  const {width, height} = entry.contentRect;
  if (!width || !height) return;
  renderer.setSize(width, height, false);
  resizeHandTableCamera(camera, width, height);
}).observe(table);

let lastPhoneFrame = -Infinity;
let foreground = !document.hidden;
let foregroundSince = -Infinity;
let recenterPending = false;
let stopped = false;

function applyRecenter(now) {
  if (recenterPending && motion.position.latest?.time >= foregroundSince && motion.recenter(now)) {
    motion.enable(now);
    recenterPending = false;
  }
}

window.addEventListener('message', event => {
  if (event.origin !== feedUrl.origin || event.source !== feed.contentWindow) return;
  if (event.data?.type === 'stereo-connected') {
    lastPhoneFrame = event.data.receivedAt;
    return;
  }
  if (event.data?.type !== 'stereo-pose' || !foreground || document.hidden) return;
  const now = performance.now();
  const age = Date.now() - event.data.receivedAt;
  const sampleTime = now - age;
  if (!Number.isFinite(age) || age < 0 || age > FRAME_MAX_AGE_MS || sampleTime < foregroundSince) return;
  motion.ingest(event.data, sampleTime);
  applyRecenter(now);
});
feed.src = feedUrl.href;

function showStatus(now) {
  let message;
  if (stopped || !foreground) message = 'Paused';
  else if (Date.now() - lastPhoneFrame > 3000) message = 'Waiting for iPhone';
  else if (recenterPending) message = 'Acquiring hand…';
  // Keep brief detection gaps quiet. Rendering below still requires a fresh pose.
  else if (motion.enabled) message = now - motion.position.latest.time > 650 ? 'Holding position' : 'Tracking';
  else message = 'iPhone connected';
  if (status.textContent !== message) status.textContent = message;
}

function recenter() {
  orbit.reset();
  recenterPending = true;
  stopped = false;
  motion.enabled = false;
  if (foreground && !document.hidden) applyRecenter(performance.now());
}

function stop() {
  recenterPending = false;
  stopped = true;
  motion.enabled = false;
}

function setForeground(active) {
  if (foreground === active) return;
  foreground = active;
  if (active) foregroundSince = performance.now();
}

document.querySelector('#recenter').addEventListener('click', recenter);
window.addEventListener('keydown', event => {
  if (event.repeat || event.metaKey || event.ctrlKey || event.altKey) return;
  if (event.code === 'KeyR') recenter();
  if (event.code === 'Escape') stop();
});
window.addEventListener('blur', () => setForeground(false));
window.addEventListener('focus', () => setForeground(!document.hidden));
document.addEventListener('visibilitychange', () => setForeground(!document.hidden && document.hasFocus()));

let previous = performance.now();
renderer.setAnimationLoop(now => {
  const fresh = foreground && !document.hidden &&
    motion.position.latest?.time >= foregroundSince && motion.ready(now);
  showStatus(now);
  if (motion.enabled && fresh) {
    motion.render(now, Math.max(0, Math.min(.05, (now - previous) / 1000)));
    hand.setHandedness(motion.side);
    if (motion.fingerWorld)
      hand.setSkeleton(motion.fingerWorld, motion.fingerRotation, motion.side);
  }
  previous = now;
  hand.object.position.copy(motion.renderPosition);
  hand.object.quaternion.copy(motion.renderRotation);
  renderer.render(scene, camera);
});
