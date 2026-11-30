/**
 * G13c-a1b (D42 (3)): `VDBLevelSetVelocityNode`'s reprojection twin and its previous-frame bookkeeping, in Node.
 * The oracle is three's own `Vector3.project` on two cameras (and two object matrices). The shader runs on a GPU in
 * e2e/k3-levelset.spec.ts ("hit velocity equals its twin").
 */

import { describe, expect, it } from "vitest";
import * as THREE from "three";
import { velocity } from "three/tsl";
import { VDBLevelSetVelocityNode, vdbLevelSetGridMotion, vdbLevelSetVelocityCpu } from "../../src/three/internal.js";

function cameraAt(position: [number, number, number], aspect = 16 / 9): THREE.PerspectiveCamera {
  const camera = new THREE.PerspectiveCamera(40, aspect, 0.1, 100);
  camera.position.set(...position);
  camera.lookAt(0.2, 0.1, -0.3);
  camera.updateMatrixWorld(true);
  camera.updateProjectionMatrix();
  return camera;
}
const viewProjection = (camera: THREE.Camera, projection = camera.projectionMatrix) => new THREE.Matrix4().multiplyMatrices(projection, camera.matrixWorldInverse);
/** Row-major 3x4 (the pool's affines) of a three matrix. */
const affine = (m: THREE.Matrix4): number[] => {
  const e = m.elements;
  return [0, 1, 2].flatMap((r) => [e[r]!, e[4 + r]!, e[8 + r]!, e[12 + r]!]);
};
const POINTS: [number, number, number][] = [
  [0, 0, 0],
  [0.7, -0.4, 0.3],
  [-1.2, 0.9, -0.8],
  [0.25, 1.4, 0.6],
];

describe("vdbLevelSetVelocityCpu (G13c-a1b)", () => {
  it("is ndc(current) - ndc(previous) of the world hit, three's convention", () => {
    const before = cameraAt([3, 2, 5]);
    const now = cameraAt([3.4, 1.8, 4.7]);
    let largest = 0;
    for (const p of POINTS) {
      const a = new THREE.Vector3(...p).project(now);
      const b = new THREE.Vector3(...p).project(before);
      const v = vdbLevelSetVelocityCpu(p, viewProjection(now).elements, viewProjection(before).elements);
      expect(v[0]).toBeCloseTo(a.x - b.x, 12);
      expect(v[1]).toBeCloseTo(a.y - b.y, 12);
      largest = Math.max(largest, Math.hypot(v[0], v[1]));
    }
    // The move is large enough that a sign flip, a swapped pair or a dropped divide cannot pass.
    expect(largest).toBeGreaterThan(0.02);
  });

  it("is zero for an unmoved camera and a static grid", () => {
    const camera = cameraAt([3, 2, 5]);
    const vp = viewProjection(camera).elements;
    for (const p of POINTS) expect(vdbLevelSetVelocityCpu(p, vp, vp)).toEqual([0, 0]);
  });

  it("adds the grid's own motion: the hit's previous world position is motion * hit", () => {
    const before = cameraAt([3, 2, 5]);
    const now = cameraAt([3.1, 2.1, 5]);
    const map = new THREE.Matrix4().makeScale(0.05, 0.05, 0.05).setPosition(-1, -0.5, 0.25);
    const placedBefore = new THREE.Matrix4().makeRotationY(0.3).setPosition(0.1, 0, 0).multiply(map);
    const placedNow = new THREE.Matrix4().makeRotationY(0.42).setPosition(0.3, 0.15, -0.1).multiply(map);
    const motion = vdbLevelSetGridMotion(affine(placedBefore), affine(placedNow.clone().invert()));
    let moved = 0;
    for (const index of [[10, 20, 30], [40, 5, 12], [0, 0, 0]] as [number, number, number][]) {
      const hitNow = new THREE.Vector3(...index).applyMatrix4(placedNow);
      const hitBefore = new THREE.Vector3(...index).applyMatrix4(placedBefore);
      const carried = new THREE.Vector3().copy(hitNow).applyMatrix4(new THREE.Matrix4().fromArray(motion));
      expect(carried.distanceTo(hitBefore)).toBeLessThan(1e-12);
      const a = hitNow.clone().project(now);
      const b = hitBefore.clone().project(before);
      const v = vdbLevelSetVelocityCpu(hitNow.toArray(), viewProjection(now).elements, viewProjection(before).elements, motion);
      expect(v[0]).toBeCloseTo(a.x - b.x, 12);
      expect(v[1]).toBeCloseTo(a.y - b.y, 12);
      const cameraOnly = vdbLevelSetVelocityCpu(hitNow.toArray(), viewProjection(now).elements, viewProjection(before).elements);
      moved = Math.max(moved, Math.hypot(v[0] - cameraOnly[0], v[1] - cameraOnly[1]));
    }
    expect(moved).toBeGreaterThan(0.02);
  });
});

/** A pool double: `info(id)` reports the affines of `placement[id]`, `revision` moves with `place`. */
function fakePool() {
  const placement = new Map<number, THREE.Matrix4>();
  const pool = {
    revision: 0,
    reads: 0,
    info(id: number) {
      const m = placement.get(id);
      if (!m) throw new Error(`unknown grid ${id}`);
      pool.reads++;
      return { indexToWorld: Float64Array.from(affine(m)), worldToIndex: Float64Array.from(affine(m.clone().invert())) };
    },
    place(id: number, m: THREE.Matrix4) {
      placement.set(id, m.clone());
      pool.revision++;
    },
  };
  return pool;
}
const levelSet = (pool: object, id: unknown) => ({ hitWorldNode: {}, grids: { pool }, gridId: { value: id } });
const draw = (node: VDBLevelSetVelocityNode, renderId: number, camera: THREE.Camera, material: unknown = null) =>
  node.update({ renderId, camera, material, object: {} } as never);
const same = (a: THREE.Matrix4, b: THREE.Matrix4) => expect(a.elements.map((v, i) => v - b.elements[i]!).every((d) => Math.abs(d) < 1e-12)).toBe(true);

describe("VDBLevelSetVelocityNode bookkeeping (G13c-a1b)", () => {
  it("previous is the previous render with the same camera; the first render has none", () => {
    const node = new VDBLevelSetVelocityNode();
    expect(node.isVDBLevelSetVelocityNode).toBe(true);
    const camera = cameraAt([3, 2, 5]);
    const first = viewProjection(camera);
    draw(node, 1, camera);
    same(node.currentViewProjection.value, first);
    same(node.previousViewProjection.value, first);
    camera.position.x += 0.5;
    camera.updateMatrixWorld(true);
    const second = viewProjection(camera);
    draw(node, 2, camera);
    same(node.currentViewProjection.value, second);
    same(node.previousViewProjection.value, first);
    // More objects of the same render do not advance the frame.
    draw(node, 2, camera);
    draw(node, 2, camera);
    same(node.previousViewProjection.value, first);
    draw(node, 3, camera);
    same(node.previousViewProjection.value, second);
  });

  it("keeps cameras apart", () => {
    const node = new VDBLevelSetVelocityNode();
    const a = cameraAt([3, 2, 5]);
    const b = cameraAt([-4, 1, 2]);
    const a0 = viewProjection(a);
    draw(node, 1, a);
    draw(node, 2, b);
    a.position.y += 0.3;
    a.updateMatrixWorld(true);
    draw(node, 3, a);
    same(node.previousViewProjection.value, a0);
    draw(node, 4, b);
    same(node.previousViewProjection.value, viewProjection(b));
  });

  it("reset() drops the previous frame (a camera cut, an aspect change)", () => {
    const node = new VDBLevelSetVelocityNode();
    const camera = cameraAt([3, 2, 5]);
    draw(node, 1, camera);
    camera.position.set(-6, 4, 1);
    camera.aspect = 1;
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld(true);
    node.reset();
    draw(node, 2, camera);
    same(node.previousViewProjection.value, viewProjection(camera));
    same(node.currentViewProjection.value, viewProjection(camera));
  });

  it("uses the jitter-free projection: its own, else three's velocity node's, else the camera's", () => {
    const node = new VDBLevelSetVelocityNode();
    const camera = cameraAt([3, 2, 5]);
    const clean = camera.projectionMatrix.clone();
    camera.setViewOffset(320, 180, 0.37, -0.21, 320, 180);
    camera.updateProjectionMatrix();
    expect(camera.projectionMatrix.equals(clean)).toBe(false);
    const three = velocity as unknown as { projectionMatrix: THREE.Matrix4 | null; setProjectionMatrix(m: THREE.Matrix4 | null): void };
    try {
      draw(node, 1, camera);
      same(node.currentViewProjection.value, viewProjection(camera));
      // What three's TRAA does: it sets three's node only.
      three.setProjectionMatrix(clean);
      draw(node, 2, camera);
      same(node.currentViewProjection.value, viewProjection(camera, clean));
      three.setProjectionMatrix(null);
      // A host with its own jitter: one call serves both nodes.
      node.setProjectionMatrix(clean);
      expect(three.projectionMatrix).toBe(clean);
      draw(node, 3, camera);
      same(node.currentViewProjection.value, viewProjection(camera, clean));
      node.setProjectionMatrix(null);
      expect(three.projectionMatrix).toBe(null);
      draw(node, 4, camera);
      same(node.currentViewProjection.value, viewProjection(camera));
    } finally {
      three.setProjectionMatrix(null);
    }
  });

  it("gives a moved grid its motion, per grid, and reads the pool only when it changed", () => {
    const node = new VDBLevelSetVelocityNode();
    const camera = cameraAt([3, 2, 5]);
    const pool = fakePool();
    const p0 = new THREE.Matrix4().makeTranslation(0, 0, 0);
    const p1 = new THREE.Matrix4().makeRotationZ(0.2).setPosition(0.5, 0, 0.25);
    pool.place(0, p0);
    pool.place(1, p0);
    const identity = new THREE.Matrix4();
    draw(node, 1, camera, levelSet(pool, 0));
    same(node.gridMotion.value, identity);
    draw(node, 1, camera, levelSet(pool, 1));
    same(node.gridMotion.value, identity);
    expect(pool.reads).toBe(2);
    // A static frame: no pool read.
    draw(node, 2, camera, levelSet(pool, 0));
    draw(node, 2, camera, levelSet(pool, 1));
    expect(pool.reads).toBe(2);
    same(node.gridMotion.value, identity);
    // Grid 1 moves; grid 0 does not. Two materials on grid 1 get the same motion.
    pool.place(1, p1);
    const expected = new THREE.Matrix4().fromArray(vdbLevelSetGridMotion(affine(p0), affine(p1.clone().invert())));
    same(expected, p0.clone().multiply(p1.clone().invert()));
    draw(node, 3, camera, levelSet(pool, 0));
    same(node.gridMotion.value, identity);
    draw(node, 3, camera, levelSet(pool, 1));
    same(node.gridMotion.value, expected);
    draw(node, 3, camera, levelSet(pool, 0));
    same(node.gridMotion.value, identity);
    draw(node, 3, camera, levelSet(pool, 1));
    same(node.gridMotion.value, expected);
    // The frame after the move: at rest again.
    draw(node, 4, camera, levelSet(pool, 1));
    same(node.gridMotion.value, identity);
  });

  it("has no motion for a grid the camera did not draw in the previous frame, after reset(), for a node id or another material", () => {
    const node = new VDBLevelSetVelocityNode();
    const camera = cameraAt([3, 2, 5]);
    const pool = fakePool();
    const identity = new THREE.Matrix4();
    pool.place(0, new THREE.Matrix4());
    draw(node, 1, camera, levelSet(pool, 0));
    draw(node, 2, camera);
    pool.place(0, new THREE.Matrix4().makeTranslation(1, 0, 0));
    draw(node, 3, camera, levelSet(pool, 0));
    same(node.gridMotion.value, identity);
    pool.place(0, new THREE.Matrix4().makeTranslation(2, 0, 0));
    node.reset();
    draw(node, 4, camera, levelSet(pool, 0));
    same(node.gridMotion.value, identity);
    pool.place(0, new THREE.Matrix4().makeTranslation(3, 0, 0));
    draw(node, 5, camera, levelSet(pool, 0));
    expect(node.gridMotion.value.elements[12]).toBeCloseTo(-1, 12);
    // A TSL node as the grid id, a mesh material, a removed grid: the camera's motion alone.
    draw(node, 5, camera, levelSet(pool, { isNode: true }));
    same(node.gridMotion.value, identity);
    draw(node, 5, camera, { color: 1 });
    same(node.gridMotion.value, identity);
    draw(node, 6, camera, levelSet(pool, 7));
    same(node.gridMotion.value, identity);
  });
});
