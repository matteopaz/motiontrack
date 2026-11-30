// The block task's hand pipeline (StereoHandControl, or the mouse) driving a
// simulated Panda. Instead of drawing a hand at the filtered pose, the pose is
// sent to panda_server.py as the gripper target, and the streamed scene is drawn.
import {
 AgXToneMapping, BoxGeometry, BufferAttribute, BufferGeometry, Color, CylinderGeometry, DirectionalLight,
 HemisphereLight, MathUtils, Mesh, MeshBasicMaterial, MeshStandardMaterial, PCFShadowMap, PerspectiveCamera,
 Plane, PlaneGeometry, Quaternion, Raycaster, RingGeometry, Scene, SphereGeometry, SRGBColorSpace, Vector2,
 Vector3, WebGLRenderer,
} from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {FRAME_MAX_AGE_MS, palmDownRotation, StereoHandControl} from './stereo-hand-control.js';

const element = id => document.getElementById(id);
const text = (id, value) => {
 const node = element(id);
 if (node.textContent !== value) node.textContent = value;
};
const receiver = 'http://127.0.0.1:8765';
// One sim process per port; `?port=8002` lets several tasks stay open in separate tabs.
const port = Number(new URLSearchParams(location.search).get('port')) || 8001;
const simulator = `ws://127.0.0.1:${port}/ws`;
const preview = element('stereoFrame');
const viewport = element('simulation');

const scene = new Scene();
scene.up.set(0, 0, 1);
scene.background = new Color(0x18232b);
const renderer = new WebGLRenderer({antialias: true});
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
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
 color: 0xf3fff0, transparent: true, opacity: .75, depthTest: false,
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
  const material = new MeshStandardMaterial({
   color: new Color().setRGB(...geom.rgba.slice(0, 3), SRGBColorSpace),
   roughness: robot ? .42 : .7, metalness: robot ? .25 : 0,
   transparent: geom.rgba[3] < 1, opacity: geom.rgba[3],
  });
  const mesh = new Mesh(geometryFor(geom, buffer), material);
  mesh.castShadow = geom.type !== 0 && geom.body !== 'world';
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
 const select = element('task');
 select.replaceChildren(...model.tasks.map(({name, label}) => new Option(label, name)));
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
 motion.center.copy(home);
 plane.constant = -(state.table_z + .02);
 mouseYaw = 0;
 motion.enabled = motion.started = false;
 motion.renderPosition.copy(home);
 motion.renderVelocity.set(0, 0, 0);
 motion.renderRotation.copy(palmDownRotation);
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
 preview.src = next === 'phone' ? receiver + '/stereo?embed=1' : 'about:blank';
 text('controlsHint', next === 'phone'
  ? 'Move to a block, make a fist to close the gripper, and open to release. Esc pauses.'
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
 if (input !== 'phone' || !motion || event.origin !== receiver || event.source !== preview.contentWindow ||
     event.data?.type !== 'stereo-pose') return;
 const now = performance.now();
 const frame = event.data;
 const age = Date.now() - frame.receivedAt;
 if (!Number.isFinite(age) || age < 0 || age > 1000) return;
 lastFrame = now;
 feedStatus = frame.trackingStatus;
 darkCamera = frame.darkCamera;
 if (age > FRAME_MAX_AGE_MS) return;
 motion.ingest(frame, now - age);
 frameTimes.push(now);
});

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
 if (motion.enable(performance.now())) motion.gripOpen = !state.closed;
};
element('recenter').onclick = () => {
 if (!motion || !state) return;
 // Recentering maps the hand's current pose to the gripper's reset pose.
 motion.recenter(performance.now());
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
 // The mouse has no wrist, so two keys turn the gripper about vertical.
 const turn = input === 'mouse' && !event.metaKey && !event.ctrlKey && {KeyQ: 1, KeyE: -1}[event.code];
 if (turn) mouseYaw = MathUtils.clamp(mouseYaw + turn * Math.PI / 24, -Math.PI, Math.PI);
});
document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });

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
 if (live) text('objectStatus', (state.closed ? 'Gripper closed' : 'Gripper open') +
  ' · ' + Math.round(1000 * state.opening) + ' mm');
 element('objectStatus').dataset.selected = String(live && state.closed && state.opening > .012);
 if (!live) {
  element('motionStatus').dataset.active = 'false';
  element('enable').disabled = element('recenter').disabled = true;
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
 element('enable').disabled = !motion.enabled && !ready;
 element('recenter').disabled = !motion.canRecenter(now);
 element('motionStatus').dataset.active = String(active);
 text('enable', motion.enabled ? 'Pause control' : 'Enable control');
 text('motionStatus', !receiving ? 'Waiting for iPhone'
  : darkCamera && !position ? darkCamera[0].toUpperCase() + darkCamera.slice(1) + ' camera is too dark'
  : feedStatus === 'tracker-starting' ? 'Loading hand tracker'
  : !orientation ? 'Hand out of view'
  : !position ? 'Depth unavailable'
  : active ? (position.source === 'bridge' ? 'Following hand · depth held'
   : position.source === 'mono' ? 'Following hand · estimated depth' : 'Following hand')
  : 'Hand ready');
 text('handHint', !receiving ? 'Open Stereo Bridge on the iPhone.'
  : darkCamera && !position ? 'Check that both rear lenses are uncovered and well lit.'
  : !orientation ? 'Show one hand to both rear cameras.'
  : !position ? 'Translation holds until stereo depth returns.'
  : active ? 'Palm down with fingers forward points the gripper straight down.'
  : 'Hold your palm flat with fingers forward, then Recenter and enable control.');
 text('depth', position ? Math.round(-100 * position.value.x) + ' cm' +
  (position.source === 'bridge' ? ' held' : position.source === 'mono' ? ' estimated' : '') : 'Depth —');
 frameTimes = frameTimes.filter(time => now - time < 1000);
 text('fps', receiving ? frameTimes.length + ' fps' : '— fps');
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
 element('saveRun').disabled = !run.steps || run.saved;
 text('saveRun', run.saved ? 'Saved' : 'Save run');
 text('runStatus', (demo ? 'Human: ' + demo.seconds.toFixed(1) + ' s · ' : '') + run.count + ' saved');
}

const target = new Vector3();
const rotation = new Quaternion();
let previous = performance.now();
let lastHud = -Infinity;
function draw(now) {
 const dt = Math.min(.05, Math.max(0, (now - previous) / 1000));
 previous = now;
 const mouse = input === 'mouse';
 const usable = Boolean(socket && state && motion && !state.error && state.owner);
 const active = usable && (mouse ? pointerKnown : motion.enabled && motion.ready(now));
 if (usable && !mouse) motion.render(now, dt);
 if (active) {
  target.copy(mouse ? mouseGrip : motion.renderPosition);
  if (mouse) rotation.setFromAxisAngle(vertical, mouseYaw).multiply(palmDownRotation);
  else rotation.copy(motion.renderRotation);
  if (!mouse) {
   // Keep the hand model inside the reachable box so it cannot wind up
   // beyond it and then have to be brought all the way back.
   const {x, y, z} = state.limits;
   motion.renderPosition.set(MathUtils.clamp(target.x, ...x), MathUtils.clamp(target.y, ...y), MathUtils.clamp(target.z, ...z));
   target.copy(motion.renderPosition);
  }
  send({type: 'pose', epoch: state.epoch, p: target.toArray(), q: rotation.toArray(),
   open: mouse ? mouseOpen : motion.gripOpen});
 }
 targetDot.visible = targetRing.visible = active;
 if (active) {
  targetDot.position.copy(target);
  targetRing.position.set(target.x, target.y, state.table_z + .001);
 }
 renderer.render(scene, camera);
 if (now - lastHud > 65) {
  updateHud(now, active);
  lastHud = now;
 }
 requestAnimationFrame(draw);
}

connect();
requestAnimationFrame(draw);

element('refocus').addEventListener('click', () => fetch(`${receiver}/api/stereo/refocus`, {method: 'POST', mode: 'no-cors'}));
