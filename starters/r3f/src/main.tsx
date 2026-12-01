import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import * as THREE from "three/webgpu";
import { VDBGridPool } from "@pmndrs/vdb";
import { vdbBuildFromDense } from "@pmndrs/vdb/tools";
import { VDBGridNode, VDBVolumeMaterial, getDevice, vdbProxyGeometry } from "@pmndrs/vdb/three";

// A soft fog ball in a 64^3 array (x-major, z fastest).
const N = 64;
const dense = new Float32Array(N * N * N);
for (let x = 0; x < N; x++)
  for (let y = 0; y < N; y++)
    for (let z = 0; z < N; z++) {
      const r = Math.hypot(x - N / 2, y - N / 2, z - N / 2) / (N / 2);
      dense[(x * N + y) * N + z] = Math.max(0, 1 - r) ** 1.5;
    }
const image = vdbBuildFromDense(dense, [N, N, N]);

function Volume() {
  const gl = useThree((s) => s.gl) as unknown as THREE.WebGPURenderer;
  const [grids, setGrids] = useState<VDBGridNode | null>(null);
  const [mesh, setMesh] = useState<THREE.Mesh | null>(null);

  // The pool lives on the renderer's device; build it once the renderer exists.
  useEffect(() => {
    let dead = false;
    void (async () => {
      const pool = await VDBGridPool.create(getDevice(gl));
      const id = pool.add(image);
      pool.flush();
      await pool.settled();
      if (dead) return pool.dispose();
      const node = new VDBGridNode(gl, pool, { helpers: ["rayClipSupport"] });
      const material = new VDBVolumeMaterial(gl, node, id, { jitter: true });
      setGrids(node);
      setMesh(new THREE.Mesh(vdbProxyGeometry(pool.info(id)), material));
    })();
    return () => {
      dead = true;
    };
  }, [gl]);

  useFrame(() => grids?.update()); // rebinds the pool after a growth, before the render
  return mesh && <primitive object={mesh} />;
}

createRoot(document.getElementById("root")!).render(
  <Canvas
    camera={{ position: [90, 45, 135], fov: 45, near: 0.1, far: 2000 }}
    gl={async (props) => {
      const renderer = new THREE.WebGPURenderer(props as ConstructorParameters<typeof THREE.WebGPURenderer>[0]);
      await renderer.init();
      return renderer as never;
    }}
  >
    <Volume />
    <OrbitTarget />
  </Canvas>,
);

/** Aim the default camera at the ball's centre (grid index space = world space at voxel size 1). */
function OrbitTarget() {
  const camera = useThree((s) => s.camera);
  useEffect(() => camera.lookAt(N / 2, N / 2, N / 2), [camera]);
  return null;
}
