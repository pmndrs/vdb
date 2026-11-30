/**
 * `VDBLevelSetVelocityNode`: the screen-space velocity of a traced level set's HIT, for temporal antialiasing and
 * upscalers (G13c-a1b, D42 (3)).
 *
 * A level-set material draws a proxy box and traces the surface inside it. three's `velocity` node reprojects the
 * rasterized vertex position, which is a point on the box, not on the surface: a temporal resolve fed with it fetches
 * its history from the wrong surface point and is worse than no antialiasing (G13c-a1a: ACES error against a 4x4
 * supersampled frame 0.0110, the plain frame 0.0084, with the hit's velocity 0.0048).
 *
 * This node writes the hit's velocity instead, in three's convention (NDC of this frame minus NDC of the previous
 * frame, y up, jitter-free), and three's own `velocity` for every material that has no traced hit. Put ONE node in
 * the MRT of the pass that renders the scene:
 *
 *   const hitVelocity = new VDBLevelSetVelocityNode();
 *   scenePass.setMRT(mrt({ output, velocity: hitVelocity }));        // a RenderPipeline pass (three's TRAA), or
 *   renderer.setMRT(mrt({ output, velocity: hitVelocity }));         // a render target of your own (an upscaler)
 *
 * Not `material.mrtNode`: three r187 takes a material's `mrtNode` as its whole output in a render into a target that
 * has no MRT (an accumulation pass, a read-back of the same scene).
 *
 * Bookkeeping. "Previous" is the previous render in which this node was drawn with the same camera (three's
 * `renderId`), so it needs no animation loop. Per camera it keeps the jitter-free view-projection; per camera and
 * grid the grid's placement (`pool.setTransform`), so a level set that moves gets its own motion too. The first
 * render after construction or {@link VDBLevelSetVelocityNode.reset} writes zero velocity for level sets.
 */

import * as THREE from "three";
import { Node, NodeUpdateType } from "three/webgpu";
import * as TSL from "three/tsl";
import type { VDBTslNode } from "./grid-node.js";

const { uniform, vec4, velocity, renderGroup } = TSL as unknown as Record<string, VDBTslNode>;

type Mat4Uniform = VDBTslNode & { value: THREE.Matrix4 };

/** What the node reads of a material: the traced hit, and (for a moving grid) the pool and the grid's id. */
interface HitMaterial {
  hitWorldNode?: VDBTslNode;
  grids?: { pool?: { info?: (id: number) => { indexToWorld: ArrayLike<number>; worldToIndex: ArrayLike<number> }; revision?: number } };
  gridId?: { value?: unknown };
}

interface GridRecord {
  /** The camera frame this record was last advanced in. */
  frame: number;
  /** `pool.revision` when `current` was read. */
  version: number | undefined;
  /** The grid's index-to-world affine (3x4, row-major) in the previous and in this frame. */
  previous: Float64Array;
  current: Float64Array;
  worldToIndex: Float64Array;
  motion: THREE.Matrix4;
}

interface CameraRecord {
  renderId: number;
  epoch: number;
  /** Renders of this node with this camera since the last reset. */
  frame: number;
  current: THREE.Matrix4;
  previous: THREE.Matrix4;
  grids: WeakMap<object, Map<number, GridRecord>>;
}

/**
 * CPU twin of the node's reprojection: the NDC velocity (current − previous, three's convention) of a world-space
 * hit. Matrices are column-major (`Matrix4.elements`): this and the previous frame's jitter-free projection × view,
 * and `motion`, which takes a world position of this frame to the same surface point's world position in the
 * previous frame ({@link vdbLevelSetGridMotion}; identity for a grid that did not move).
 */
export function vdbLevelSetVelocityCpu(
  hitWorld: ArrayLike<number>,
  currentViewProjection: ArrayLike<number>,
  previousViewProjection: ArrayLike<number>,
  motion?: ArrayLike<number>,
): [number, number] {
  const apply = (m: ArrayLike<number>, p: readonly number[]): number[] => [0, 1, 2, 3].map((r) => m[r]! * p[0]! + m[4 + r]! * p[1]! + m[8 + r]! * p[2]! + m[12 + r]! * p[3]!);
  const now = [hitWorld[0]!, hitWorld[1]!, hitWorld[2]!, 1];
  const before = motion ? apply(motion, now) : now;
  const a = apply(currentViewProjection, now);
  const b = apply(previousViewProjection, before);
  return [a[0]! / a[3]! - b[0]! / b[3]!, a[1]! / a[3]! - b[1]! / b[3]!];
}

/**
 * The world-space motion of a grid between two frames: `previous indexToWorld ∘ current worldToIndex` (both 3x4,
 * row-major, as `pool.info(id)` reports them), as a column-major 4x4. It takes this frame's world position of a
 * surface point to its world position in the previous frame.
 */
export function vdbLevelSetGridMotion(previousIndexToWorld: ArrayLike<number>, currentWorldToIndex: ArrayLike<number>): number[] {
  const a = previousIndexToWorld;
  const b = currentWorldToIndex;
  const out = new Array<number>(16).fill(0);
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 4; c++) {
      out[c * 4 + r] = a[r * 4]! * b[c]! + a[r * 4 + 1]! * b[4 + c]! + a[r * 4 + 2]! * b[8 + c]! + (c === 3 ? a[r * 4 + 3]! : 0);
    }
  }
  out[15] = 1;
  return out;
}

/**
 * The MRT `velocity` output for scenes with traced level sets: the hit's velocity for `VDBLevelSetMaterial` and
 * `VDBLevelSetPhysicalMaterial` (any material with a `hitWorldNode`), three's `velocity` for every other material.
 * See the file comment for the wiring.
 *
 * - **Convention:** three's: `ndc(current) − ndc(previous)`, x right, y up, in NDC units (2 = the viewport's side).
 * - **Jitter:** the velocity is jitter-free when the projection it uses is. three's TRAA gives its unjittered
 *   projection to the `velocity` node; this node reads the same one. A host that jitters the camera itself calls
 *   {@link setProjectionMatrix} with the unjittered projection (and with `null` when it stops).
 * - **Moving level sets:** a grid placed with `pool.setTransform` gets the motion of its placement (numeric grid ids
 *   only; a material whose `gridId` is a node gets the camera's motion alone). A grid whose image changes
 *   (`pool.replace`: a sequence) has no motion vectors: its history is wrong where the surface moved.
 * - **Cuts:** call {@link reset} at a camera cut, after a resize that changes the aspect, and when rendering resumes
 *   after frames this node did not draw (and reset the consumer's history too).
 * - **Several materials and grids** share the one node. One node per pass.
 */
export class VDBLevelSetVelocityNode extends Node {
  static get type(): string {
    return "VDBLevelSetVelocityNode";
  }

  /** Type flag: true. */
  readonly isVDBLevelSetVelocityNode = true;
  /**
   * The jitter-free projection the velocity is computed with, or `null`: three's `velocity` node's override (what
   * three's TRAA sets), else the camera's own projection. Set it with {@link setProjectionMatrix}.
   */
  projectionMatrix: THREE.Matrix4 | null = null;
  /** This render's jitter-free projection × view (a render-group uniform; written by the node). */
  readonly currentViewProjection = (uniform(new THREE.Matrix4()) as VDBTslNode).setGroup(renderGroup) as Mat4Uniform;
  /** The previous render's jitter-free projection × view (a render-group uniform; written by the node). */
  readonly previousViewProjection = (uniform(new THREE.Matrix4()) as VDBTslNode).setGroup(renderGroup) as Mat4Uniform;
  /** Per object: this frame's world position to the previous frame's, for a grid whose placement changed. */
  readonly gridMotion = uniform(new THREE.Matrix4()) as Mat4Uniform;

  #epoch = 0;
  readonly #cameras = new WeakMap<object, CameraRecord>();

  constructor() {
    super("vec2");
    const types = NodeUpdateType as unknown as { OBJECT: string };
    (this as unknown as { updateType: string }).updateType = types.OBJECT;
  }

  /**
   * Gives the velocity a jitter-free projection (a matrix the host keeps up to date, read at every render), or
   * `null` for the default. The same matrix is given to three's `velocity` node, so the other meshes of the pass
   * stay consistent. Not needed with three's TRAA, which sets three's node itself.
   */
  setProjectionMatrix(projectionMatrix: THREE.Matrix4 | null): void {
    this.projectionMatrix = projectionMatrix;
    (velocity as unknown as { setProjectionMatrix(m: THREE.Matrix4 | null): void }).setProjectionMatrix(projectionMatrix);
  }

  /**
   * Forgets the previous frame: the next render writes zero velocity for level sets (previous = current). For a
   * camera cut, an aspect change, or after renders this node did not draw. Other meshes keep three's bookkeeping.
   */
  reset(): void {
    this.#epoch++;
  }

  /** three's per-object update: latches the camera once per render and the grid's motion per object. */
  override update(frame: Parameters<Node["update"]>[0]): undefined {
    const { renderId, camera, material } = frame as unknown as { renderId: number; camera: THREE.Camera | null; material: HitMaterial | null };
    if (!camera) return undefined;
    let cam = this.#cameras.get(camera);
    if (!cam) {
      cam = { renderId: -1, epoch: -1, frame: 0, current: new THREE.Matrix4(), previous: new THREE.Matrix4(), grids: new WeakMap() };
      this.#cameras.set(camera, cam);
    }
    if (cam.renderId !== renderId) {
      cam.renderId = renderId;
      const projection = this.projectionMatrix ?? (velocity as unknown as { projectionMatrix: THREE.Matrix4 | null }).projectionMatrix ?? camera.projectionMatrix;
      if (cam.epoch !== this.#epoch) {
        cam.epoch = this.#epoch;
        cam.frame = 0;
        cam.grids = new WeakMap();
        cam.current.multiplyMatrices(projection, camera.matrixWorldInverse);
        cam.previous.copy(cam.current);
      } else {
        cam.previous.copy(cam.current);
        cam.current.multiplyMatrices(projection, camera.matrixWorldInverse);
      }
      cam.frame++;
    }
    this.currentViewProjection.value.copy(cam.current);
    this.previousViewProjection.value.copy(cam.previous);

    const motion = this.gridMotion.value;
    const pool = material?.grids?.pool;
    const id = material?.gridId?.value;
    if (!material?.hitWorldNode || !pool || typeof pool.info !== "function" || typeof id !== "number") {
      motion.identity();
      return undefined;
    }
    let byId = cam.grids.get(pool);
    if (!byId) cam.grids.set(pool, (byId = new Map()));
    let grid = byId.get(id);
    if (grid && grid.frame === cam.frame) {
      motion.copy(grid.motion);
      return undefined;
    }
    // A grid this camera did not draw in the previous frame has no previous placement: no motion.
    const fresh = !grid || grid.frame !== cam.frame - 1;
    if (!grid) {
      grid = { frame: 0, version: undefined, previous: new Float64Array(12), current: new Float64Array(12), worldToIndex: new Float64Array(12), motion: new THREE.Matrix4() };
      byId.set(id, grid);
    }
    grid.frame = cam.frame;
    grid.previous.set(grid.current);
    if (fresh || pool.revision === undefined || pool.revision !== grid.version) {
      let info: { indexToWorld: ArrayLike<number>; worldToIndex: ArrayLike<number> } | null = null;
      try {
        info = pool.info(id);
      } catch {
        info = null;
      }
      if (!info) {
        byId.delete(id);
        motion.identity();
        return undefined;
      }
      grid.version = pool.revision;
      grid.current.set(info.indexToWorld);
      grid.worldToIndex.set(info.worldToIndex);
    }
    if (fresh) grid.previous.set(grid.current);
    let moved = false;
    for (let i = 0; i < 12 && !moved; i++) moved = grid.previous[i] !== grid.current[i];
    if (moved) grid.motion.fromArray(vdbLevelSetGridMotion(grid.previous, grid.worldToIndex));
    else grid.motion.identity();
    motion.copy(grid.motion);
    return undefined;
  }

  /** The hit's NDC delta for a material with a traced hit, three's `velocity` otherwise. */
  override setup(builder: Parameters<Node["setup"]>[0]): ReturnType<Node["setup"]> {
    const hit = (builder.material as unknown as HitMaterial | null)?.hitWorldNode;
    if (!hit) return velocity as never;
    const now = vec4(hit, 1.0);
    const a = this.currentViewProjection.mul(now);
    const b = this.previousViewProjection.mul(this.gridMotion.mul(now));
    return a.xy.div(a.w).sub(b.xy.div(b.w)) as never;
  }
}
