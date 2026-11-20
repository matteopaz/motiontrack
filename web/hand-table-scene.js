import {
 AgXToneMapping, Color, DataTexture, DirectionalLight, Fog, HemisphereLight,
 LinearFilter, LinearMipmapLinearFilter, Mesh, MeshStandardMaterial, PCFShadowMap,
 PlaneGeometry, SRGBColorSpace,
} from 'three';
import {RoundedBoxGeometry} from 'three/addons/geometries/RoundedBoxGeometry.js';

// Coordinates shared with the block world. +X is directly away from the user.
export const TABLE_BOUNDS = Object.freeze({minX: -.22, maxX: .56, minY: -.44, maxY: .44, z: .24});
export const HAND_HOME = Object.freeze([0, 0, .42]);

function surfaceTexture(width, height, paint) {
 const pixels = new Uint8Array(width * height * 4);
 let seed = 1979;
 for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  const [r, g, b] = paint(x, y, seed / 4294967296 - .5);
  pixels.set([r, g, b, 255], (y * width + x) * 4);
 }
 const texture = new DataTexture(pixels, width, height);
 texture.colorSpace = SRGBColorSpace;
 texture.magFilter = LinearFilter;
 texture.minFilter = LinearMipmapLinearFilter;
 texture.generateMipmaps = true;
 texture.anisotropy = 4;
 texture.needsUpdate = true;
 return texture;
}

function oakSurface() {
 return surfaceTexture(256, 256, (x, y, noise) => {
  const grain = y + 4.8 * Math.sin(x / 58 + y / 65) + 1.7 * Math.sin(x / 19);
  const growth = 6 * Math.sin(grain * .58) + 5 * Math.sin(grain * .15);
  const streak = 7 * Math.sin(grain * 1.2) ** 16;
  const variation = growth - streak + 7 * noise;
  return [142 + variation, 105 + variation, 75 + variation];
 });
}

function matSurface(spanX, spanY) {
 const side = 512;
 const spacing = .05;
 const centerX = spanX / 2, centerY = spanY / 2;
 const nearestTick = (a, center) => Math.abs(a - center - spacing * Math.round((a - center) / spacing));
 return surfaceTexture(side, side, (u, v, noise) => {
  const x = (u + .5) * spanX / side, y = (v + .5) * spanY / side;
  const edge = Math.min(x, spanX - x, y, spanY - y);
  const seam = Math.abs(edge - .007) < .001 && (Math.floor((edge === x || edge === spanX - x ? y : x) * 250) % 2 === 0);
  const dot = edge > .015 && Math.hypot(nearestTick(x, centerX), nearestTick(y, centerY)) < .0017;
  const variation = (seam ? 14 : dot ? 23 : 0) + noise * 5;
  return [48 + variation, 72 + variation, 74 + variation];
 });
}

function box(scene, material, position, size, radius) {
 const mesh = new Mesh(new RoundedBoxGeometry(...size, 2, radius), material);
 mesh.position.set(...position);
 mesh.receiveShadow = true;
 scene.add(mesh);
 return mesh;
}

export function setupHandTable(scene, renderer, camera, orbit) {
 const surround = new Color(0x18232b);
 scene.background = surround;
 scene.fog = new Fog(surround, 1.6, 3.8);
 scene.up.set(0, 0, 1);

 renderer.outputColorSpace = SRGBColorSpace;
 renderer.toneMapping = AgXToneMapping;
 renderer.toneMappingExposure = 1.1;
 renderer.shadowMap.enabled = true;
 renderer.shadowMap.type = PCFShadowMap;

 const {minX, maxX, minY, maxY, z} = TABLE_BOUNDS;
 const width = maxX - minX, depth = maxY - minY, centerX = (minX + maxX) / 2;
 const wood = new MeshStandardMaterial({map:oakSurface(), roughness:.63});
 const frame = new MeshStandardMaterial({color:0x283137, roughness:.78});
 const floor = new Mesh(new PlaneGeometry(8, 8),
  new MeshStandardMaterial({color:0x27343d, roughness:.91}));
 floor.position.z = -.47;
 floor.receiveShadow = true;
 scene.add(floor);

 const worktop = box(scene, wood, [centerX, 0, z - .017], [width, depth, .034], .006);
 worktop.castShadow = true;
 box(scene, frame, [centerX, 0, z - .047], [width - .041, depth - .044, .026], .004);
 const height = z - .055 - floor.position.z;
 for (const x of [minX + .037, maxX - .037]) for (const y of [minY + .045, maxY - .045]) {
  const leg = box(scene, frame, [x, y, floor.position.z + height / 2], [.035, .037, height], .004);
  leg.castShadow = true;
 }

 const spanX = width - .076, spanY = depth - .082;
 // The edge of the mat sits below the tabletop collision plane. The flat
 // printed surface has a sub-millimeter offset to avoid z-fighting.
 box(scene, frame, [centerX, 0, z - .0007], [spanX + .007, spanY + .007, .002], .0008);
 const mat = new Mesh(new PlaneGeometry(spanX, spanY),
  new MeshStandardMaterial({map:matSurface(spanX, spanY), roughness:.96}));
 mat.position.set(centerX, 0, z + .0005);
 mat.receiveShadow = true;
 scene.add(mat);

 const ambient = new HemisphereLight(0xe3edfd, 0x716454, 1.68);
 ambient.position.set(0, 0, 1);
 scene.add(ambient);
 const key = new DirectionalLight(0xffe1c1, 2.65);
 key.position.set(-.45, .58, 1.75);
 key.target.position.set(centerX, 0, z);
 key.castShadow = true;
 key.shadow.mapSize.set(1024, 1024);
 Object.assign(key.shadow.camera, {left:-.71, right:.71, top:.77, bottom:-.77, near:.3, far:3.2});
 key.shadow.bias = -.0002;
 key.shadow.normalBias = .0017;
 key.shadow.radius = 3;
 key.shadow.camera.updateProjectionMatrix();
 scene.add(key, key.target);
 const fill = new DirectionalLight(0xb9d9ff, .76);
 fill.position.set(.65, -.78, .87);
 scene.add(fill);

 camera.position.set(-.66, 0, .62);
 camera.up.set(0, 0, 1);
 orbit.target.set(.14, 0, .285);
 orbit.minPolarAngle = .52;
 orbit.maxPolarAngle = Math.PI / 2 - .075;
 orbit.minDistance = .52;
 orbit.maxDistance = 2.05;
 orbit.enablePan = false;
 orbit.update();
 orbit.saveState();
}

export function resizeHandTableCamera(camera, width, height) {
 camera.aspect = width / height;
 // Keep the forward work area visible in narrow panes without pulling the
 // physical point of view farther from the table.
 const minHorizontal = 52 * Math.PI / 180;
 const vertical = 2 * Math.atan(Math.tan(minHorizontal / 2) / camera.aspect) * 180 / Math.PI;
 camera.fov = Math.max(47, vertical);
 camera.updateProjectionMatrix();
}
