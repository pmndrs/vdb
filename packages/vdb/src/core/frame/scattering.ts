// Portions derived from mjurczyk/openvdb (MIT), commit 75e7345 (v0.26.0):
//   src/three-openvdb/frame/webgpu/FrameRenderer.js L291–296 and L642–699 (isNeural, the grid mip targets and their
//   redraw, renderGridMips); commit 4e2d46f (the 'multi-scale' mips and levels); commit 92421cc (v0.31.0, VDB-168:
//   releaseGridMipTargets).
// Copyright (c) mjurczyk/openvdb contributors. Licensed under the MIT License (see THIRD_PARTY_NOTICES.md).
// Changes: the network is data for a generic MLP evaluator (shape uniform + weight storage buffer) and its feature
// levels are mips of one 3D texture; 'multi-scale' uses K7.3's core mips. Divergences: DIVERGES.md (K6.3 rows).

/**
 * K6.3 (design §3.6): the resources of the transmittance kernel's pluggable scattered-light term.
 *
 * - `'mlp'` (EXPERIMENTAL, Q5; his `'neural'` maps to it): the network as data (`VDBFrameMlp`: a shape uniform and a
 *   weight storage buffer, the source-free kernel's one storage buffer, D10) and the box mips of its feature levels
 *   (`gridMips`: one rgba16float 3D texture of side R/2 with mips to one voxel (≤ 8; K6.N: ≤ 5), redrawn with the shadow
 *   grid) and (K6.Nb) the feature reach in the shape uniform (`mlpReach`). K7.4d-a `mlpFeatures: 'cubic'` on a last
 *   cascade with non-cubic voxels: the texture holds the cubic chain instead (mip 0 = level 0, boxes of the largest
 *   voxel side: R >> e texels per axis; `vdbFrameMlpCubicReduce`), and the kernel reads level k at mip k.
 * - `'multi-scale'` (K7.3): `vdbCreateMultiScaleMips` on the last shadow grid cascade (rg16float, edge `'zero'` or his
 *   `'clamp'`, `multiScaleLevels`; K6.3a `multiScaleSigma: 'paper'` adds one level and the lookup's `levelOffset`),
 *   recorded in its own compute pass after the grid, and the `VdbFrameMultiScale` uniform.
 *
 * 'frame' lighting only; elsewhere these modes run as 1D diffusion (his `isNeural`). K7.4a: spectral 'frame' lighting runs
 * `'mlp'` per channel (a second mip chain of the absorption stack beside the extinction one). K7.4a-3: spectral
 * `'multi-scale'` runs K7.3's lookup per channel the same way: two rgba16float chains (channels 0–2: the extinction rgb
 * stack's, the absorption rgb stack's) in place of the grey rg16float (extinction, absorption) chain.
 */

import { vdbCreateMultiScaleMips, vdbFrameMultiScaleParams, VDB_FRAME_MULTI_SCALE_PARAMS_BYTES, type VDBMultiScaleMips } from "../compute/multi-scale.js";
import {
  vdbFrameMlpCheck,
  vdbFrameMlpCubicReduce,
  vdbFrameMlpCubicSizes,
  vdbFrameMlpExtraValues,
  vdbFrameMlpMipSizes,
  vdbFrameMlpPack,
  vdbFrameMlpPackedShape,
  vdbFrameMlpReach,
  vdbFrameMlpReachUniform,
  vdbFrameMlpShape,
  VDB_FRAME_MLP_REACH_OFFSET,
  type VDBFrameMlp,
  type VDBFrameMlpReach,
} from "../../tools/frame/mlp.js";
import { vdbFrameMultiScaleLevelOffset, type VDBFrameMultiScaleEdge } from "../../tools/frame/multi-scale.js";
import { GRID_MIP_BINDINGS, TRANSMITTANCE_MLP_BINDINGS, TRANSMITTANCE_MULTI_SCALE_BINDINGS, vdbFrameScatteringIsMlp, type VDBFrameScatteringKernel } from "./wgsl/lighting.js";
import { vdbFrameGridMipSpec } from "./kernels.js";
import { computePipeline } from "./pipelines.js";
import { BUFFER_USAGE, TEXTURE_USAGE, VDBRetireQueue } from "./resources.js";
import { vdbFrameBeamRampCode, vdbFrameBeamStrength, type VDBFrameInternalSettings, type VDBFrameSettings } from "./settings.js";

/** K6.Nb2: the phase an `extra` network's anisotropy inputs describe (`vdbFramePhaseVector`, `vdbFramePhaseSpectrum`). */
export interface VDBFrameMlpPhase {
  phase: readonly [number, number, number, number];
  spectrum: readonly [number, number, number];
}
const DEFAULT_PHASE: VDBFrameMlpPhase = { phase: [0, 0, 0, 0], spectrum: [1, 1, 0] };

/** The last cascade of the shadow grid, as the scattered-light terms read it. */
export interface VDBFrameScatteringGrid {
  resolution: number;
  /** World box and voxel of the last cascade. */
  min: readonly number[];
  size: readonly number[];
  voxel: readonly number[];
  /** Its texel origin in the shadow grid stack. */
  origin: readonly number[];
  /** K6.Nb: the world size of the casters' box (the last cascade's box before the voxel snap; 'world' MLP reaches). */
  extent: readonly number[];
}

/** The scattered-light term of an update: the kernel family and the uniform values. */
export interface VDBFrameScatteringPlan {
  kind: VDBFrameScatteringKernel;
  /** The transmittance redraw signature's part (network identity, levels, edge, mip versions). */
  signature: unknown[];
}

// info, the layer table, then (K6.Nb) the reach and (K6.Nb2) the extra inputs
const MLP_SHAPE_BYTES = VDB_FRAME_MLP_REACH_OFFSET + 32;

/** The `'mlp'` and `'multi-scale'` resources of one renderer (see the file comment). */
export class VDBFrameScattering {
  readonly #device: GPUDevice;
  readonly #label: string;
  readonly #retire: VDBRetireQueue;
  readonly #warn: (key: string, message: string) => void;
  // 'mlp'
  #mlp: VDBFrameMlp | null = null;
  #mlpValid = false;
  #mlpVersion = 0;
  /** K6.Na: the evaluator the uploaded weights are laid out for (`mlpRuntime`). */
  #mlpPacked = false;
  #weights: GPUBuffer | null = null;
  #shape: GPUBuffer | null = null;
  #mips: GPUTexture | null = null;
  /** K7.4a spectral: the absorption rgb box mips (null when grey). */
  #absorptionMips: GPUTexture | null = null;
  #mipsResolution = 0;
  /** K7.4d-a: the cubic chain's per-axis reduction the mips were made for ("0,0,0": the K6.3 chain). */
  #mipsReduce = "0,0,0";
  #reduce: readonly number[] = [0, 0, 0];
  #reachBase: 0 | 1 = 0;
  /** The grid version the feature mips hold (−1: none). */
  #mipsDrawn = -1;
  /** K6.Nb: the reach and extra input in the shape uniform (null: not written since the buffer was made). */
  #reach: VDBFrameMlpReach | null = null;
  #reachExtra: readonly number[] = [];
  // 'multi-scale'
  #ms: VDBMultiScaleMips | null = null;
  /** K7.4a-3 spectral: the absorption rgb chain (`#ms` holds the extinction rgb; null when grey). */
  #msAbsorption: VDBMultiScaleMips | null = null;
  #msKey = "";
  #msParams: GPUBuffer | null = null;
  #msDrawn = -1;
  #msVersion = 0;

  constructor(device: GPUDevice, label: string, retire: VDBRetireQueue, warn: (key: string, message: string) => void) {
    this.#device = device;
    this.#label = label;
    this.#retire = retire;
    this.#warn = warn;
  }

  /**
   * The kernel family of this update ('frame' lighting): `'neural'` / `'mlp'` with a valid network → `'mlp'`,
   * `'multi-scale'` → `'multi-scale'`, else `'none'` (a bad or missing network warns once and runs as 1D diffusion).
   * K7.4a / K7.4a-3: spectral runs the network and the multi-scale lookup per channel.
   */
  /** K7.4b-a6: the frame's largest extinction (the renderer sets it before planning); `diffusionBeamThin` scales the lookup's strength by it. */
  beamExtinction = 0;

  kind(settings: VDBFrameSettings, mlp: VDBFrameMlp | null): VDBFrameScatteringKernel {
    const mode = settings.multipleScattering;
    if (mode === "multi-scale") return "multi-scale";
    if (mode !== "neural" && mode !== "mlp") return "none";
    // K6.Na: `mlpRuntime: 'packed'` runs the same network on the packed evaluator (its own weight layout)
    const packed = (settings as VDBFrameInternalSettings).mlpRuntime === "packed";
    if (mlp !== this.#mlp || packed !== this.#mlpPacked) {
      this.#mlp = mlp;
      this.#mlpPacked = packed;
      const problem = mlp ? vdbFrameMlpCheck(mlp) : null;
      this.#mlpValid = !!mlp && !problem;
      this.#mlpVersion++;
      if (this.#weights) this.#retire.retire(this.#weights);
      this.#weights = null;
      if (!mlp) this.#warn("mlp-none", `multipleScattering '${mode}' has no network (mlp is null); the light slots use 1D diffusion (true).`);
      else if (problem) this.#warn(`mlp-shape-${this.#mlpVersion}`, `the mlp ${mlp.name ?? ""} does not fit the evaluator (${problem}); using 1D diffusion.`);
    }
    return this.#mlpValid ? (packed ? "mlp-packed" : "mlp") : "none";
  }

  /**
   * Prepares the resources of `kind` for the last cascade `grid` (drawn at `gridVersion`): uploads a new network,
   * (re)allocates the mips, writes the multi-scale uniform. Returns the plan; `recordPass` / `recordEncoder` draw the
   * mips when the grid moved.
   */
  plan(kind: VDBFrameScatteringKernel, settings: VDBFrameSettings, grid: VDBFrameScatteringGrid, multipleScattering: number, phase: VDBFrameMlpPhase = DEFAULT_PHASE): VDBFrameScatteringPlan {
    if (vdbFrameScatteringIsMlp(kind)) {
      const spectral = !!settings.spectral;
      const mlp = this.#mlp!;
      if (!this.#weights) {
        // K6.Na: 'mlp-packed' uploads the packed layout (and vec4 offsets in the shape); 'mlp' the flat weights
        const weights = kind === "mlp-packed" ? vdbFrameMlpPack(mlp) : mlp.weights;
        this.#weights = this.#device.createBuffer({ label: `${this.#label} mlp weights`, size: Math.max(16, weights.byteLength), usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_DST });
        this.#device.queue.writeBuffer(this.#weights, 0, weights.buffer as ArrayBuffer, weights.byteOffset, weights.byteLength);
        this.#shape ??= this.#device.createBuffer({ label: `${this.#label} mlp shape`, size: MLP_SHAPE_BYTES, usage: BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST });
        this.#device.queue.writeBuffer(this.#shape, 0, (kind === "mlp-packed" ? vdbFrameMlpPackedShape(mlp) : vdbFrameMlpShape(mlp)).buffer as ArrayBuffer);
      }
      // K6.Nb: the feature reach of this grid (`mlpReach`), written when it moves
      const reach = vdbFrameMlpReach((settings as VDBFrameInternalSettings).mlpReach === "world" ? "world" : "grid", grid.extent, grid.voxel);
      // K6.Nb / K6.Nb2: an `extra` network's anisotropy inputs ('g': the mean cosine; 'phase': the lobes; f32 as the kernel reads them)
      const extra = vdbFrameMlpExtraValues(mlp, phase.phase, phase.spectrum).map(Math.fround);
      // K7.4d-a `mlpFeatures: 'cubic'`: on non-cubic voxels the chain starts with an anisotropic step and holds level 0
      const reduce = (settings as VDBFrameInternalSettings).mlpFeatures === "cubic" ? vdbFrameMlpCubicReduce(grid.voxel) : [0, 0, 0];
      const base: 0 | 1 = reduce.some((e) => e > 0) ? 1 : 0;
      const reduceKey = reduce.join(",");
      if (!this.#reach || this.#reach.unit !== reach.unit || this.#reach.shift !== reach.shift || this.#reachBase !== base || this.#reachExtra.length !== extra.length || extra.some((v, i) => this.#reachExtra[i] !== v)) {
        this.#device.queue.writeBuffer(this.#shape!, VDB_FRAME_MLP_REACH_OFFSET, vdbFrameMlpReachUniform(reach, extra, base).buffer as ArrayBuffer);
        this.#reach = reach;
        this.#reachExtra = extra;
        this.#reachBase = base;
      }
      if (!this.#mips || this.#mipsResolution !== grid.resolution || this.#mipsReduce !== reduceKey || spectral !== !!this.#absorptionMips) {
        this.#retire.retire(this.#mips);
        this.#retire.retire(this.#absorptionMips);
        const cubes = base ? vdbFrameMlpCubicSizes(grid.resolution, reduce) : null;
        const sizes = cubes ? cubes.map((s) => s[0]) : vdbFrameMlpMipSizes(grid.resolution);
        const mips = (label: string) =>
          this.#device.createTexture({
            label: `${this.#label} ${label}`,
            size: cubes ? [...cubes[0]!] : [sizes[0]!, sizes[0]!, sizes[0]!],
            dimension: "3d",
            format: "rgba16float",
            mipLevelCount: sizes.length,
            usage: TEXTURE_USAGE.STORAGE_BINDING | TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_SRC,
          });
        this.#mips = mips("mlp feature mips");
        // K7.4a spectral: the absorption rgb chain (the extinction chain holds the extinction rgb)
        this.#absorptionMips = spectral ? mips("mlp absorption feature mips") : null;
        this.#mipsResolution = grid.resolution;
        this.#mipsReduce = reduceKey;
        this.#reduce = reduce;
        this.#mipsDrawn = -1;
      }
      return { kind, signature: [kind, this.#mlpVersion, this.#mips, this.#absorptionMips, reach.unit, reach.shift, ...extra] };
    }
    if (kind === "multi-scale") {
      const levels = Math.min(8, Math.max(2, Math.round(settings.multiScaleLevels)));
      const internal = settings as VDBFrameInternalSettings;
      const edge: VDBFrameMultiScaleEdge = internal.multiScaleEdge === "clamp" ? "clamp" : "zero";
      // K6.3a: the paper's σ = 2^k reads mip k + 1 for level k, so the chain holds one more level (at most 8)
      const levelOffset = vdbFrameMultiScaleLevelOffset(internal.multiScaleSigma);
      const chainLevels = Math.min(8, levels + levelOffset);
      // K7.4a-3 spectral: two rgb chains (extinction stack, absorption stack) instead of the grey (extinction, absorption)
      const spectral = !!settings.spectral;
      // K7.4b-a2: the beam term of the 1D diffusion total in each slot's scattered light, as the march (V320, internal diffusionBeam)
      const beam = { scale: vdbFrameBeamStrength(internal, this.beamExtinction) * (internal.diffusionBeamMs ?? 1.3), ramp: vdbFrameBeamRampCode(internal) / 128, top: internal.diffusionBeamTop ?? 0.4 };
      const key = `${grid.resolution}:${levels}:${edge}:${levelOffset}:${spectral}`;
      if (!this.#ms || this.#msKey !== key) {
        if (this.#ms) this.#retire.retire(this.#ms);
        if (this.#msAbsorption) this.#retire.retire(this.#msAbsorption);
        const size: [number, number, number] = [grid.resolution, grid.resolution, grid.resolution];
        const chain = (label: string) => vdbCreateMultiScaleMips(this.#device, { size, levels: chainLevels, edge, channels: spectral ? [0, 1, 2] : [0, 1], label: `${this.#label} ${label}` });
        this.#ms = chain("multi-scale");
        this.#msAbsorption = spectral ? chain("multi-scale absorption") : null;
        this.#msKey = key;
        this.#msDrawn = -1;
        this.#msVersion++;
      }
      this.#msParams ??= this.#device.createBuffer({ label: `${this.#label} multi-scale params`, size: VDB_FRAME_MULTI_SCALE_PARAMS_BYTES, usage: BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST });
      const r = grid.resolution;
      this.#device.queue.writeBuffer(
        this.#msParams,
        0,
        vdbFrameMultiScaleParams({
          boxMin: [grid.min[0]!, grid.min[1]!, grid.min[2]!],
          boxSize: [grid.size[0]!, grid.size[1]!, grid.size[2]!],
          unit: Math.max(grid.voxel[0]!, grid.voxel[1]!, grid.voxel[2]!),
          levels,
          multipleScattering,
          baseOrigin: [grid.origin[0]!, grid.origin[1]!, grid.origin[2]!],
          baseSize: [r, r, r],
          levelOffset,
          beam,
        }),
      );
      return { kind, signature: ["multi-scale", key, this.#msVersion, beam.scale, beam.ramp] };
    }
    return { kind, signature: ["none"] };
  }

  /** `'mlp'`: whether the feature mips must be drawn for the grid at `gridVersion`. */
  mipsStale(kind: VDBFrameScatteringKernel, gridVersion: number): boolean {
    if (vdbFrameScatteringIsMlp(kind)) return this.#mipsDrawn !== gridVersion;
    if (kind === "multi-scale") return this.#msDrawn !== gridVersion;
    return false;
  }

  /**
   * `'mlp'`: records the feature mip chain (one dispatch per mip) into `pass` from the shadow grid `stack`; K7.4a
   * spectral: also the absorption chain from the `absorption` stack.
   */
  recordMips(pass: GPUComputePassEncoder, group0: GPUBindGroup, stack: GPUTexture, gridVersion: number, absorption: GPUTexture | null = null): void {
    this.#recordChain(pass, group0, stack, this.#mips!, "feature");
    if (this.#absorptionMips && absorption) this.#recordChain(pass, group0, absorption, this.#absorptionMips, "absorption");
    this.#mipsDrawn = gridVersion;
  }

  #recordChain(pass: GPUComputePassEncoder, group0: GPUBindGroup, stack: GPUTexture, mips: GPUTexture, name: string): void {
    const b = GRID_MIP_BINDINGS;
    for (let level = 0; level < mips.mipLevelCount; level++) {
      // K7.4d-a: the cubic chain's level 0 is the anisotropic box of the last cascade (its own module per reduction)
      const built = computePipeline(this.#device, vdbFrameGridMipSpec({ first: level === 0, reduce: this.#reduce }));
      const source = level === 0 ? stack.createView({ dimension: "3d" }) : mips.createView({ dimension: "3d", baseMipLevel: level - 1, mipLevelCount: 1 });
      const out = mips.createView({ dimension: "3d", baseMipLevel: level, mipLevelCount: 1 });
      pass.setPipeline(built.pipeline);
      pass.setBindGroup(0, group0);
      pass.setBindGroup(
        1,
        this.#device.createBindGroup({
          label: `${this.#label} grid ${name} mip ${level + 1} group 1`,
          layout: built.layouts[1]!,
          entries: [
            { binding: b.source, resource: source },
            { binding: b.out, resource: out },
          ],
        }),
      );
      const groups = (n: number): number => Math.ceil(Math.max(1, n >> level) / 4);
      pass.dispatchWorkgroups(groups(mips.width), groups(mips.height), groups(mips.depthOrArrayLayers));
    }
  }

  /**
   * `'multi-scale'`: records K7.3's mip build (its own compute pass) into `encoder` from the last cascade; K7.4a-3
   * spectral: also the absorption chain from the `absorption` stack (a second pass).
   */
  recordMultiScale(encoder: GPUCommandEncoder, stack: GPUTexture, origin: readonly number[], gridVersion: number, absorption: GPUTexture | null = null): void {
    const at: [number, number, number] = [origin[0]!, origin[1]!, origin[2]!];
    this.#ms!.record(encoder, stack, { origin: at });
    if (this.#msAbsorption && absorption) this.#msAbsorption.record(encoder, absorption, { origin: at });
    this.#msDrawn = gridVersion;
  }

  /** The transmittance kernel's group 2 for `kind` (null for `'none'`). */
  group2(kind: VDBFrameScatteringKernel, layout: GPUBindGroupLayout | undefined): GPUBindGroup | null {
    if (!layout) return null;
    if (vdbFrameScatteringIsMlp(kind)) {
      const m = TRANSMITTANCE_MLP_BINDINGS;
      return this.#device.createBindGroup({
        label: `${this.#label} transmittance mlp group 2`,
        layout,
        entries: [
          { binding: m.weights, resource: { buffer: this.#weights! } },
          { binding: m.shape, resource: { buffer: this.#shape! } },
          { binding: m.mips, resource: this.#mips!.createView({ dimension: "3d" }) },
          // K7.4a spectral: the absorption rgb chain
          ...(this.#absorptionMips ? [{ binding: m.absorptionMips, resource: this.#absorptionMips.createView({ dimension: "3d" }) }] : []),
        ],
      });
    }
    if (kind === "multi-scale") {
      const m = TRANSMITTANCE_MULTI_SCALE_BINDINGS;
      return this.#device.createBindGroup({
        label: `${this.#label} transmittance multi-scale group 2`,
        layout,
        entries: [
          { binding: m.params, resource: { buffer: this.#msParams! } },
          { binding: m.mips, resource: this.#ms!.view },
          // K7.4a-3 spectral: the absorption rgb chain
          ...(this.#msAbsorption ? [{ binding: m.absorptionMips, resource: this.#msAbsorption.view }] : []),
        ],
      });
    }
    return null;
  }

  /**
   * K7.16 (his VDB-168 `releaseGridMipTargets`): retires the 'mlp' feature mips and the 'multi-scale' chain when the
   * settings no longer run them (`keep` false); the next plan of that mode makes them again and draws them (a new mips
   * texture and a new chain version are in the transmittance signature).
   */
  release(keep: { mlp: boolean; multiScale: boolean }): void {
    if (!keep.mlp && this.#mips) {
      this.#retire.retire(this.#mips);
      this.#retire.retire(this.#absorptionMips);
      this.#mips = null;
      this.#absorptionMips = null;
      this.#mipsResolution = 0;
      this.#mipsReduce = "0,0,0";
      this.#reduce = [0, 0, 0];
      this.#mipsDrawn = -1;
    }
    if (!keep.multiScale && this.#ms) {
      this.#retire.retire(this.#ms);
      if (this.#msAbsorption) this.#retire.retire(this.#msAbsorption);
      this.#ms = null;
      this.#msAbsorption = null;
      this.#msKey = "";
      this.#msDrawn = -1;
    }
  }

  /** @internal (harness probes) the feature mips texture and the multi-scale chain (K7.4a-3 spectral: and its absorption chain). */
  get debug(): { mips: GPUTexture | null; absorptionMips: GPUTexture | null; multiScale: VDBMultiScaleMips | null; multiScaleAbsorption: VDBMultiScaleMips | null; mlp: VDBFrameMlp | null; reach: VDBFrameMlpReach | null; reduce: readonly number[] } {
    return { mips: this.#mips, absorptionMips: this.#absorptionMips, multiScale: this.#ms, multiScaleAbsorption: this.#msAbsorption, mlp: this.#mlpValid ? this.#mlp : null, reach: this.#reach, reduce: this.#mips ? this.#reduce : [0, 0, 0] };
  }

  dispose(): void {
    this.#weights?.destroy();
    this.#shape?.destroy();
    this.#mips?.destroy();
    this.#absorptionMips?.destroy();
    this.#ms?.destroy();
    this.#msAbsorption?.destroy();
    this.#msParams?.destroy();
    this.#weights = this.#shape = this.#msParams = null;
    this.#reach = null;
    this.#reachExtra = [];
    this.#reachBase = 0;
    this.#mipsReduce = "0,0,0";
    this.#reduce = [0, 0, 0];
    this.#mips = null;
    this.#absorptionMips = null;
    this.#ms = null;
    this.#msAbsorption = null;
  }
}
