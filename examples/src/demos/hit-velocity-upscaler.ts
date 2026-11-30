/**
 * G13c-a1a (#54): temporal antialiasing of traced level sets through `@pmndrs/upscaler` (FSR 2/3-style, at ratio 1:
 * its "native AA"), with motion vectors of the HIT, not of the proxy box.
 *
 * A level-set material draws a proxy box and traces the surface inside it, so three's `velocity` node gives the box's
 * screen motion, not the surface's (the reason three's stock TRAA blurred demo 13's lid groove, G13c-a1). The surface
 * is static in the world, so its motion is the camera's: the traced hit (`material.hitWorldNode`) projected with this
 * frame's and the previous frame's jitter-free view-projection. `HitVelocityNode` is that, as an MRT `velocity`
 * output: for a material with a `hitWorldNode` it writes the hit's NDC delta (current − previous, three's convention),
 * for every other material three's own `velocity`. It sits in the RENDERER's MRT (not in `material.mrtNode`, which
 * would also replace the output of renders without an MRT, e.g. `JitterAccumulator`'s), so materials are untouched.
 *
 * `HitVelocityUpscaler.render(scene, camera, target)` replaces `renderer.render`: the scene into a (colour, velocity,
 * depth) target under the upscaler's sub-pixel jitter, the upscaler's compute passes, then its output into `target`
 * (linear) or the canvas (three's output transform). The materials' `frag_depth` is the hit's, which the upscaler's
 * disocclusion needs. Moving level sets (a pool transform that changes) would need the previous transform too: not
 * handled, call `reset()`.
 */
import * as THREE from "three/webgpu";
import * as TSL from "three/tsl";
import { QualityMode, Upscaler } from "@pmndrs/upscaler";
import type { VDBTslNode } from "@pmndrs/vdb/three";

const { texture, uv, vec4, uniform, mrt, output, velocity } = TSL as unknown as Record<string, VDBTslNode>;

/** The MRT `velocity` output: the traced hit's for level-set materials, three's `velocity` for the rest. */
export class HitVelocityNode extends THREE.Node {
  static get type(): string {
    return "VDBHitVelocityNode";
  }
  /** Jitter-free projection × view of this frame and of the previous one (set by the owner before each render). */
  readonly current = uniform(new THREE.Matrix4());
  readonly previous = uniform(new THREE.Matrix4());
  /** `'proxy'`: three's velocity for every material (the A/B arm: what stock TRAA sees). */
  mode: "hit" | "proxy" = "hit";

  constructor() {
    super("vec2");
  }

  override setup(builder: THREE.NodeBuilder): THREE.Node {
    const hit = (builder.material as unknown as { hitWorldNode?: VDBTslNode } | null)?.hitWorldNode;
    if (!hit || this.mode === "proxy") return velocity as never;
    const p = vec4(hit, 1.0);
    const a = this.current.mul(p);
    const b = this.previous.mul(p);
    return a.xy.div(a.w).sub(b.xy.div(b.w)) as never;
  }
}

export interface HitVelocityUpscalerOptions {
  /** RCAS sharpening after the resolve, 0–1 (the upscaler's default is 0.8). Default 0: the plain resolve. */
  sharpness?: number;
  /** History length cap (the upscaler's default 24). */
  maxAccumulation?: number;
  velocity?: "hit" | "proxy";
}

export class HitVelocityUpscaler {
  readonly upscaler: Upscaler;
  readonly velocityNode = new HitVelocityNode();
  /** Frames dispatched since the last reset. */
  frames = 0;
  private readonly mrtNode: VDBTslNode;
  private target: THREE.RenderTarget | null = null;
  private readonly show = new THREE.NodeMaterial();
  private readonly quad = new THREE.QuadMesh(undefined as never);
  private readonly size = new THREE.Vector2();
  private readonly viewProjection = new THREE.Matrix4();
  private hasPrevious = false;
  private pending: Promise<void> | null = null;
  private ready = false;
  private last = 0;

  constructor(
    readonly renderer: THREE.WebGPURenderer,
    options: HitVelocityUpscalerOptions = {},
  ) {
    this.upscaler = new Upscaler({ renderer });
    this.upscaler.settings.sharpness = options.sharpness ?? 0;
    if (options.maxAccumulation !== undefined) this.upscaler.settings.maxAccumulation = options.maxAccumulation;
    this.velocityNode.mode = options.velocity ?? "hit";
    this.mrtNode = mrt({ output, velocity: this.velocityNode });
    // three's own velocity (the other meshes) must be jitter-free too.
    (velocity as unknown as { setProjectionMatrix(m: THREE.Matrix4): void }).setProjectionMatrix(this.upscaler.unjitteredProjectionMatrix);
    this.show.name = "hit-velocity upscaler output";
    this.show.blending = THREE.NoBlending;
    this.show.transparent = true;
    this.show.depthTest = false;
    this.show.depthWrite = false;
    this.show.fog = false;
  }

  /** Sizes the upscaler (ratio 1) and its input target; resolves when its pipelines are built. */
  configure(width: number, height: number): Promise<void> {
    this.ready = false;
    this.upscaler.configure({ displayWidth: width, displayHeight: height, qualityMode: QualityMode.NativeAA, path: "temporal" });
    this.target?.dispose();
    const depthTexture = new THREE.DepthTexture(width, height);
    depthTexture.type = THREE.FloatType;
    const rt = new THREE.RenderTarget(width, height, { count: 2, type: THREE.HalfFloatType, depthTexture, samples: 0 });
    rt.textures[0]!.name = "output";
    rt.textures[1]!.name = "velocity";
    this.target = rt;
    this.hasPrevious = false;
    this.frames = 0;
    const pending = this.upscaler.init().then(() => {
      if (this.pending !== pending) return;
      this.show.fragmentNode = texture(this.upscaler.outputTexture, uv()) as never;
      this.show.needsUpdate = true;
      this.ready = true;
    });
    this.pending = pending;
    return pending;
  }

  /** Drops the history (a camera cut, or any change the motion vectors do not describe). */
  reset(): void {
    this.upscaler.resetHistory();
    this.hasPrevious = false;
    this.frames = 0;
  }

  /**
   * One frame. Returns false (and draws nothing) while the upscaler's pipelines are still being built or after a
   * resize: the caller then draws the plain frame.
   */
  render(scene: THREE.Scene, camera: THREE.PerspectiveCamera | THREE.OrthographicCamera, target: THREE.RenderTarget | null): boolean {
    const { renderer, upscaler } = this;
    const width = target ? target.width : renderer.getDrawingBufferSize(this.size).x;
    const height = target ? target.height : renderer.getDrawingBufferSize(this.size).y;
    if (!this.target || this.target.width !== width || this.target.height !== height) void this.configure(width, height);
    if (!this.ready || !this.target) return false;
    const previousTarget = renderer.getRenderTarget();
    const previousMrt = renderer.getMRT();
    camera.updateMatrixWorld();
    upscaler.beginFrame(camera);
    this.viewProjection.multiplyMatrices(upscaler.unjitteredProjectionMatrix, camera.matrixWorldInverse);
    const v = this.velocityNode;
    (v.current.value as THREE.Matrix4).copy(this.viewProjection);
    if (!this.hasPrevious) (v.previous.value as THREE.Matrix4).copy(this.viewProjection);
    renderer.setMRT(this.mrtNode as never);
    renderer.setRenderTarget(this.target);
    renderer.render(scene, camera);
    renderer.setMRT(previousMrt);
    upscaler.endFrame(camera);
    const now = performance.now();
    const deltaTime = this.last ? Math.min(0.1, (now - this.last) / 1000) : 1 / 60;
    this.last = now;
    upscaler.dispatch({ color: this.target.textures[0]!, depth: this.target.depthTexture!, velocity: this.target.textures[1]!, deltaTime }, camera);
    (v.previous.value as THREE.Matrix4).copy(this.viewProjection);
    this.hasPrevious = true;
    this.frames++;
    renderer.setRenderTarget(target);
    this.quad.material = this.show;
    this.quad.render(renderer);
    renderer.setRenderTarget(previousTarget);
    return true;
  }

  dispose(): void {
    this.pending = null;
    this.target?.dispose();
    this.show.dispose();
    this.upscaler.dispose();
    (velocity as unknown as { setProjectionMatrix(m: THREE.Matrix4 | null): void }).setProjectionMatrix(null);
  }
}
