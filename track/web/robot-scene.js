// Draws the simulated Panda and its task from what the sim sends: a model (shapes, colours, meshes) once, then
// the pose of every shape on each tick. The arm is drawn as a faint ghost apart from its fingers, so it does not
// hide them or the objects from the operator, who looks along the arm from behind its shoulder.
import {
 AgXToneMapping, BoxGeometry, BufferAttribute, BufferGeometry, Color, CylinderGeometry, DirectionalLight,
 HemisphereLight, Mesh, MeshBasicMaterial, MeshStandardMaterial, PCFShadowMap, PerspectiveCamera, PlaneGeometry,
 RingGeometry, Scene, SphereGeometry, SRGBColorSpace, WebGLRenderer,
} from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';

const ARM_OPACITY = .18;

function geometryFor(geom, meshes, buffer) {
 const [a, b, c] = geom.size;
 if (geom.type === 7) {
  const mesh = meshes[geom.mesh];
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(new Float32Array(buffer, 12 * mesh.vertex, 3 * mesh.vertices), 3));
  geometry.setIndex(new BufferAttribute(new Uint32Array(buffer, 12 * mesh.face, 3 * mesh.faces), 1));
  geometry.computeVertexNormals();
  return geometry;
 }
 if (geom.type === 6) return new BoxGeometry(2 * a, 2 * b, 2 * c);
 if (geom.type === 5 || geom.type === 3) return new CylinderGeometry(a, a, 2 * b, 28).rotateX(Math.PI / 2);  // capsules drawn as cylinders
 if (geom.type === 0) return new PlaneGeometry(2 * (a || 10), 2 * (b || 10));
 return new SphereGeometry(a, 24, 16);
}

export function createRobotScene(viewport) {
 const scene = new Scene();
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
 camera.up.set(0, 0, 1);  // before the orbit control is made: it reads which way is up only once
 const orbit = new OrbitControls(camera, renderer.domElement);
 Object.assign(orbit, {enablePan: false, minDistance: .6, maxDistance: 3.2, maxPolarAngle: Math.PI / 2 - .05});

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

 // Where the gripper is being asked to go, and the spot on the table under it.
 const dot = new Mesh(new SphereGeometry(.009, 20, 14), new MeshBasicMaterial({color: 0xff2a1f, transparent: true, opacity: .9, depthTest: false}));
 const ring = new Mesh(new RingGeometry(.021, .024, 40), new MeshBasicMaterial({color: 0xf3fff0, transparent: true, opacity: .7, depthWrite: false}));
 dot.renderOrder = 2;
 dot.visible = ring.visible = false;
 scene.add(dot, ring);

 new ResizeObserver(([entry]) => {
  const {width, height} = entry.contentRect;
  if (!width || !height) return;
  renderer.setSize(width, height, false);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
 }).observe(viewport);

 let shapes = [];
 return {
  /** A new model from the sim: `model.geoms`, `model.meshes`, and the mesh data in `buffer`. */
  build(model, buffer) {
   for (const mesh of shapes) { scene.remove(mesh); mesh.geometry.dispose(); mesh.material.dispose(); }
   shapes = model.geoms.map(geom => {
    const robot = geom.body.startsWith('robot') || geom.body.startsWith('gripper');
    // Everything of the robot except the two fingers: arm links, stand and the gripper's body.
    const ghost = (robot || geom.body.startsWith('fixed_mount')) && !geom.body.endsWith('finger');
    const mesh = new Mesh(geometryFor(geom, model.meshes, buffer), new MeshStandardMaterial({
     color: new Color().setRGB(...geom.rgba.slice(0, 3), SRGBColorSpace),
     roughness: robot ? .42 : .7, metalness: robot ? .25 : 0,
     transparent: ghost || geom.rgba[3] < 1, opacity: ghost ? ARM_OPACITY * geom.rgba[3] : geom.rgba[3], depthWrite: !ghost,
    }));
    mesh.castShadow = geom.type !== 0 && geom.body !== 'world' && !ghost;
    if (ghost) mesh.renderOrder = 1;  // after the opaque scene, so what is behind the arm shows through
    mesh.receiveShadow = true;
    scene.add(mesh);
    return mesh;
   });
   const [x] = model.home.p, table = model.table_z;
   key.position.set(x - .5, .7, table + 1.6);
   key.target.position.set(x + .1, 0, table);
   fill.position.set(x + .8, -.9, table + .9);
   // The operator's view: from behind and above the arm, looking away along +x, so that away from the operator
   // is up the screen and their left is left. A little to the right, so the arm's own wrist is not in the way.
   camera.position.set(x - .95, -.22, table + 1.25);
   orbit.target.set(x + .22, 0, table + .05);
   orbit.update();
   orbit.saveState();
  },
  /** The pose of every shape: seven numbers each, position then quaternion (w first). */
  apply(poses) {
   for (let i = 0; i < shapes.length; i++) {
    const o = 7 * i;
    shapes[i].position.set(poses[o], poses[o + 1], poses[o + 2]);
    shapes[i].quaternion.set(poses[o + 4], poses[o + 5], poses[o + 6], poses[o + 3]);
   }
  },
  /** Show the target marker at `p` with its ring on the table at height `table`, or hide it with null. */
  target(p, table) {
   dot.visible = ring.visible = Boolean(p);
   if (!p) return;
   dot.position.set(...p);
   ring.position.set(p[0], p[1], table + .001);
  },
  render: () => renderer.render(scene, camera),
  resetView: () => orbit.reset(),
 };
}
