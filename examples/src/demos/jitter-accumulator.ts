/**
 * G13c-a1: antialiasing by jittered accumulation while the camera rests (demo 13's traced level sets).
 *
 * A traced level set has no geometry edges for MSAA to find: a groove a few voxels wide aliases inside the surface (the
 * teapot lid's specks, G13c-a). Only more rays per pixel resolve it. This helper gives them over time: while the
 * camera moves it draws the plain frame (one ray per pixel, the pixel centre), and once the camera has stopped it
 * renders one frame per call with the camera shifted by a sub-pixel offset (`camera.setViewOffset`) and keeps the
 * running mean of those frames in linear colour, before tone mapping (as a supersampled frame resolves). With the
 * default 16 samples the offsets are the 4×4 grid of a 4×4 supersampled frame, so the converged mean IS the box filter
 * of that frame (and 4 samples, the 2×2 grid, the `x2` arm of the k3-levelset sparkle harness). After the last sample
 * it only redraws the mean. Any change the camera matrices do not show (a material, the environment, a shadow map, a
 * resize) needs `reset()`.
 *
 * No ghosting by construction: a moved camera (or a reset) throws the mean away. The cost: one scene render per frame
 * while accumulating (the same as without it), one full-screen pass to blend and one to draw the mean; nothing but the
 * draw once converged.
 *
 * Output: `render(scene, camera, target)` writes the mean into `target` (linear) or, with `target` null, into the canvas
 * through three's output transform (tone mapping, colour space), as `renderer.render` would.
 */
import * as THREE from "three/webgpu";
import * as TSL from "three/tsl";
import type { VDBTslNode } from "@pmndrs/vdb/three";

/** Sub-pixel offsets (pixels, +x right, +y down) of a k×k grid: the sample centres of a k×k supersampled pixel. */
export function jitterGrid(k: number): [number, number][] {
  const out: [number, number][] = [];
  for (let j = 0; j < k; j++) for (let i = 0; i < k; i++) out.push([(i + 0.5) / k - 0.5, (j + 0.5) / k - 0.5]);
  return out;
}

/** The 4×4 Bayer order: every prefix of 4 has one sample per quadrant, so the mean is balanced while it builds. */
const BAYER4 = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];

/** The offsets used for `samples` frames: 4 → the 2×2 grid, 16 → the 4×4 grid (Bayer order), 1 → the centre. */
export function jitterPattern(samples: number): [number, number][] {
  if (samples === 1) return [[0, 0]];
  if (samples === 4) return jitterGrid(2);
  if (samples === 16) {
    const grid = jitterGrid(4);
    const out: [number, number][] = new Array(16);
    for (let cell = 0; cell < 16; cell++) out[BAYER4[cell]!] = grid[cell]!;
    return out;
  }
  throw new Error(`jitter accumulation: samples must be 1, 4 or 16 (got ${samples})`);
}

export interface JitterAccumulatorOptions {
  /** Frames averaged at rest: 4 (2×2 grid) or 16 (4×4 grid, default). */
  samples?: number;
  /**
   * A fixed sub-pixel offset added to every frame, the plain one included (pixels). For harnesses that measure flicker
   * over camera offsets; 0 in demos.
   */
  offset?: [number, number];
}

/**
 * The jittered rest accumulator. Make one per renderer; call `render` once per frame in place of `renderer.render`.
 */
export class JitterAccumulator {
  /** The offsets of one accumulation. */
  readonly pattern: [number, number][];
  offset: [number, number];
  /** Jittered frames in the mean (0 while moving: the shown frame is the plain one; -1 until the next render after a change). */
  count = -1;
  private readonly frame: THREE.RenderTarget;
  private readonly sums: [THREE.RenderTarget, THREE.RenderTarget];
  /** Which of `sums` holds the current mean. */
  private current = 0;
  private readonly weight = TSL.uniform(1);
  /** blend[i]: reads sums[i] and the frame, writes the other. */
  private readonly blend: [THREE.NodeMaterial, THREE.NodeMaterial];
  /** show[i]: draws sums[i]. */
  private readonly show: [THREE.NodeMaterial, THREE.NodeMaterial];
  private readonly quad = new THREE.QuadMesh(undefined as never);
  private readonly lastView = new THREE.Matrix4();
  private readonly lastProjection = new THREE.Matrix4();
  private hasLast = false;
  private dirty = true;
  private readonly size = new THREE.Vector2();

  constructor(
    readonly renderer: THREE.WebGPURenderer,
    options: JitterAccumulatorOptions = {},
  ) {
    this.pattern = jitterPattern(options.samples ?? 16);
    this.offset = options.offset ?? [0, 0];
    // The frame: linear half float with depth, as the gallery's read-back target. The mean: f32 (16 frames of 1/n
    // weights in f16 would round each step).
    this.frame = new THREE.RenderTarget(1, 1, { type: THREE.HalfFloatType, depthBuffer: true, samples: 0 });
    const sum = () => {
      const rt = new THREE.RenderTarget(1, 1, { type: THREE.FloatType, depthBuffer: false, samples: 0 });
      rt.texture.minFilter = THREE.NearestFilter;
      rt.texture.magFilter = THREE.NearestFilter;
      rt.texture.generateMipmaps = false;
      return rt;
    };
    this.frame.texture.minFilter = THREE.NearestFilter;
    this.frame.texture.magFilter = THREE.NearestFilter;
    this.sums = [sum(), sum()];
    const { texture, uv, mix } = TSL as unknown as Record<string, VDBTslNode>;
    const material = (node: VDBTslNode, name: string) => {
      const m = new THREE.NodeMaterial();
      m.name = name;
      m.fragmentNode = node;
      m.blending = THREE.NoBlending;
      m.depthTest = false;
      m.depthWrite = false;
      m.fog = false;
      return m;
    };
    const frameNode = texture(this.frame.texture, uv());
    this.blend = [0, 1].map((i) => material(mix(texture(this.sums[i]!.texture, uv()), frameNode, this.weight), `jitter accumulate ${i}`)) as [THREE.NodeMaterial, THREE.NodeMaterial];
    this.show = [0, 1].map((i) => material(texture(this.sums[i]!.texture, uv()), `jitter show ${i}`)) as [THREE.NodeMaterial, THREE.NodeMaterial];
  }

  /** Whether the mean holds every sample of the pattern (nothing left to render until the next change). */
  get converged(): boolean {
    return this.count >= this.pattern.length;
  }

  /** Drops the mean: the next frame is the plain one (call after any change the camera matrices don't show). */
  reset(): void {
    this.dirty = true;
  }

  /**
   * Renders one frame of `scene` (plain while the camera moves, the next jittered sample at rest) and draws the mean
   * into `target`, or into the canvas when `target` is null.
   */
  render(scene: THREE.Scene, camera: THREE.PerspectiveCamera | THREE.OrthographicCamera, target: THREE.RenderTarget | null): void {
    const { renderer } = this;
    const width = target ? target.width : renderer.getDrawingBufferSize(this.size).x;
    const height = target ? target.height : renderer.getDrawingBufferSize(this.size).y;
    if (this.frame.width !== width || this.frame.height !== height) {
      this.frame.setSize(width, height);
      for (const s of this.sums) s.setSize(width, height);
      this.dirty = true;
    }
    if (camera.view?.enabled) throw new Error("JitterAccumulator: the camera already has a view offset");
    camera.updateMatrixWorld();
    const moved = !this.hasLast || !near(camera.matrixWorldInverse, this.lastView) || !near(camera.projectionMatrix, this.lastProjection);
    this.lastView.copy(camera.matrixWorldInverse);
    this.lastProjection.copy(camera.projectionMatrix);
    this.hasLast = true;
    if (moved || this.dirty) this.count = -1;
    this.dirty = false;

    const previous = renderer.getRenderTarget();
    if (!this.converged) {
      // -1: the plain frame (moving, or the first frame after a change); 0…n-1: the jittered samples.
      const sample = this.count < 0 ? null : this.pattern[this.count]!;
      const ox = this.offset[0] + (sample?.[0] ?? 0);
      const oy = this.offset[1] + (sample?.[1] ?? 0);
      if (ox !== 0 || oy !== 0) camera.setViewOffset(width, height, ox, oy, width, height);
      renderer.setRenderTarget(this.frame);
      renderer.render(scene, camera);
      if (ox !== 0 || oy !== 0) camera.clearViewOffset();
      // The plain frame replaces the mean (weight 1); sample k (0-based) enters with 1 / (k + 1).
      this.weight.value = this.count < 0 ? 1 : 1 / (this.count + 1);
      renderer.setRenderTarget(this.sums[1 - this.current]!);
      this.quad.material = this.blend[this.current]!;
      this.quad.render(renderer);
      this.current = 1 - this.current;
      // After the plain frame the count is 0, so the next frame at rest starts the pattern (its weight 1 replaces it).
      this.count++;
    }
    renderer.setRenderTarget(target);
    this.quad.material = this.show[this.current]!;
    this.quad.render(renderer);
    renderer.setRenderTarget(previous);
  }

  dispose(): void {
    this.frame.dispose();
    for (const s of this.sums) s.dispose();
    for (const m of [...this.blend, ...this.show]) m.dispose();
  }
}

/** Element-wise equality within 1e-6 relative (OrbitControls damping leaves sub-ulp drift for a long time). */
function near(a: THREE.Matrix4, b: THREE.Matrix4): boolean {
  for (let i = 0; i < 16; i++) {
    const x = a.elements[i]!;
    const y = b.elements[i]!;
    if (Math.abs(x - y) > 1e-6 * Math.max(1, Math.abs(x), Math.abs(y))) return false;
  }
  return true;
}
