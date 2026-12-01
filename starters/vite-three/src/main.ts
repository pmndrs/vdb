import * as THREE from "three/webgpu";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { VDBGridPool } from "@pmndrs/vdb";
import { vdbBuildFromDense } from "@pmndrs/vdb/tools";
import { VDBGridNode, VDBVolumeMaterial, getDevice, vdbProxyGeometry } from "@pmndrs/vdb/three";

// 1. A grid built in the page: a soft fog ball in a 64^3 array (x-major, z fastest).
const N = 64;
const dense = new Float32Array(N * N * N);
for (let x = 0; x < N; x++)
  for (let y = 0; y < N; y++)
    for (let z = 0; z < N; z++) {
      const r = Math.hypot(x - N / 2, y - N / 2, z - N / 2) / (N / 2);
      dense[(x * N + y) * N + z] = Math.max(0, 1 - r) ** 1.5;
    }
const image = vdbBuildFromDense(dense, [N, N, N]);

// 2. three's WebGPU renderer, then the grid pool on its device.
const renderer = new THREE.WebGPURenderer({ antialias: true });
await renderer.init();
document.body.appendChild(renderer.domElement);

const pool = await VDBGridPool.create(getDevice(renderer));
const id = pool.add(image);
pool.flush();
await pool.settled();

// 3. One node per pool, one material per grid, a proxy box to draw it in.
const grids = new VDBGridNode(renderer, pool, { helpers: ["rayClipSupport"] });
const info = pool.info(id);
const scene = new THREE.Scene();
scene.add(new THREE.Mesh(vdbProxyGeometry(info), new VDBVolumeMaterial(renderer, grids, id, { jitter: true })));

const box = new THREE.Box3(new THREE.Vector3(...info.worldBBox.min), new THREE.Vector3(...info.worldBBox.max));
const center = box.getCenter(new THREE.Vector3());
const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 1000);
camera.position.copy(center).add(new THREE.Vector3(1, 0.5, 1.5).multiplyScalar(box.getSize(new THREE.Vector3()).length()));
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.copy(center);

function resize(): void {
  renderer.setSize(innerWidth, innerHeight, false);
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
}
addEventListener("resize", resize);
resize();

renderer.setAnimationLoop(() => {
  controls.update();
  grids.update(); // after any pool change, before the render
  renderer.render(scene, camera);
});
