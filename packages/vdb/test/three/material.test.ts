/**
 * `VDBVolumeMaterial` and `vdbProxyGeometry` (K2.3) in Node: construction on a
 * `VDBGridNode` over a stand-in renderer, the march entry's text (public `vdb*`
 * API only, no v1 binding trick), option validation, and the proxy box. The
 * shader itself runs on a GPU in e2e/demo-02, demo-05 and demo-07.
 */

import { describe, expect, it } from "vitest";
import * as THREE from "three";
import { NodeMaterial } from "three/webgpu";
import { VDB_GPU_LAYOUT_VERSION, VDBError, VDBGridPool } from "../../src/core/index.js";
import {
  VDBGridNode,
  VDBVolumeMaterial,
  VDB_VOLUME_MAX_STEPS_CAP,
  VDB_VOLUME_SAMPLE_BUDGET_CAP,
  VDB_VOLUME_SHADOW_STEPS_CAP,
  vdbProxyGeometry,
} from "../../src/three/index.js";
import {
  VDB_VOLUME_MIN_REFERENCE,
  VDB_VOLUME_OPTICAL_DEPTH,
  VDB_VOLUME_SHADOW_REACH,
  VDB_VOLUME_SUN_INTENSITY,
  vdbVolumeDensityReference,
  vdbVolumeMarchScales,
} from "../../src/three/internal.js";
import { FakeDevice } from "../core/fake-gpu.js";
import { makeImage } from "../core/synthetic-image.js";
import { fakeRenderer } from "./fake-three.js";

function fakePool(device: object, types: string[] = ["float"]) {
  return {
    device: device as GPUDevice,
    buffer: { label: "pool" } as unknown as GPUBuffer,
    version: 1,
    layoutVersion: VDB_GPU_LAYOUT_VERSION,
    types: new Set(types) as ReadonlySet<never>,
  };
}

const shared = fakeRenderer().renderer;

/** A node on the shared stand-in renderer (one device for every node). */
function setup(options: object = { helpers: ["rayClipSupport"] }) {
  const grids = new VDBGridNode(shared, fakePool(shared.backend.device), options as never);
  return { renderer: shared, grids };
}

const code = (fn: () => unknown): string | undefined => {
  try {
    fn();
  } catch (e) {
    return e instanceof VDBError ? e.code : `not a VDBError: ${String(e)}`;
  }
  return undefined;
};

describe("VDBVolumeMaterial (K2.3)", () => {
  it("constructs a transparent, depth-write-off, premultiplied BackSide NodeMaterial", () => {
    const { renderer, grids } = setup();
    const mat = new VDBVolumeMaterial(renderer, grids, 3);
    expect(mat).toBeInstanceOf(NodeMaterial);
    expect(mat.isVDBVolumeMaterial).toBe(true);
    expect(mat.transparent).toBe(true);
    expect(mat.depthWrite).toBe(false);
    expect(mat.depthTest).toBe(true);
    expect(mat.side).toBe(THREE.BackSide);
    expect(mat.premultipliedAlpha).toBe(true);
    expect(mat.toneMapped).toBe(false);
    expect(mat.fragmentNode).toBeTruthy();
    expect(mat.grids).toBe(grids);
    // A number id becomes a live uint uniform.
    expect(mat.gridId.value).toBe(3);
    expect(mat.gridId.nodeType).toBe("uint");
  });

  it("exposes the uniform surface with its defaults (EX1a: sized to the grid); overrides flow through", () => {
    const { renderer, grids } = setup();
    const mat = new VDBVolumeMaterial(renderer, grids, 0);
    // 0 = no per-voxel extinction given: the march uses opticalDepth across the grid's longest index side.
    expect(mat.densityScale.value).toBe(0);
    expect(mat.opticalDepth.value).toBe(VDB_VOLUME_OPTICAL_DEPTH);
    expect(mat.opticalDepth.value).toBe(6);
    // The stand-in pool has no info(): the reference stays 1 (opticalDepth then refers to density 1).
    expect(mat.densityReference.value).toBe(1);
    expect(mat.densityReferenceAuto).toBe(true);
    expect(mat.shadowReach.value).toBe(VDB_VOLUME_SHADOW_REACH);
    expect(mat.shadowReach.value).toBe(0.3);
    expect(mat.stepSize.value).toBe(0.75);
    expect(mat.maxSteps.value).toBe(512);
    expect(mat.anisotropy.value).toBe(0.3);
    expect(mat.shadowSteps.value).toBe(12);
    expect(mat.shadowDensity.value).toBe(1);
    expect(mat.ambient.value).toBe(0.15);
    expect(mat.sunIntensity.value).toBe(VDB_VOLUME_SUN_INTENSITY);
    // The sun term is sunIntensity * phase (1 / 4π isotropic): the default sun must read against the ambient term.
    expect(mat.sunIntensity.value / (4 * Math.PI)).toBeGreaterThan(1);
    expect(mat.sunIntensity.value / (4 * Math.PI)).toBeGreaterThan(5 * mat.ambient.value);
    expect(mat.jitter.value).toBe(1);
    expect(mat.sunDirection.value.length()).toBeCloseTo(1, 12);
    const mat2 = new VDBVolumeMaterial(renderer, grids, 0, { densityScale: 10, jitter: false, sunDirection: new THREE.Vector3(0, 2, 0) });
    expect(mat2.densityScale.value).toBe(10);
    // An explicit densityScale leaves the other defaults alone; 0.1's look is three explicit values.
    expect(mat2.opticalDepth.value).toBe(6);
    const v01 = new VDBVolumeMaterial(renderer, grids, 0, { densityScale: 40, sunIntensity: 3, shadowReach: 0, opticalDepth: 7 });
    expect([v01.densityScale.value, v01.sunIntensity.value, v01.shadowReach.value, v01.opticalDepth.value]).toEqual([40, 3, 0, 7]);
    expect(mat2.jitter.value).toBe(0);
    expect(mat2.sunDirection.value.toArray()).toEqual([0, 1, 0]);
  });

  it("marches with the public vdb* API only: no storage pointer, arrayLength or vendored names", () => {
    const { renderer, grids } = setup();
    const src = new VDBVolumeMaterial(renderer, grids, 0).entrySource;
    expect(src.match(/\bfn\s+\w+\s*\(/g)).toEqual(["fn vdbThreeVolumeMarch("]); // wgslFn parses the first fn
    for (const call of ["vdbWorldToIndex(", "vdbWorldToIndexDir(", "vdbRayClipSupport(", "vdbRayClip(", "vdbAccessorInit(", "vdbSample(&acc,", "vdbSample(&sacc,", "vdbIndexMin(", "vdbIndexMax("]) {
      expect(src).toContain(call);
    }
    expect(src).not.toMatch(/ptr<storage|arrayLength|pnanovdb_|nanovdb_buffer|vdb_/);
    expect(src).toContain(`clamp(max_steps, 1.0, ${VDB_VOLUME_MAX_STEPS_CAP}.0)`);
    expect(src).toContain(`clamp(shadow_steps, 0.0, ${VDB_VOLUME_SHADOW_STEPS_CAP}.0)`);
    expect(src).toContain(`let budget = ${VDB_VOLUME_SAMPLE_BUDGET_CAP};`);
    // The first sample is never before t0 = max(entry, 0) (behind the eye), and stays on the lattice.
    expect(src).toContain("let t0 = max(span.x, 0.0);");
    expect(src).toMatch(/t \+= step_size \* jitter \* vdbThreeHash12\(pix\);\s*\/\/[^]*?if t < t0 \{\s*t \+= ceil\(\(t0 - t\) \/ step_size\) \* step_size;\s*\}/);
    // Every sample counts against the budget, and both loops stop on it.
    expect(src.match(/samples\+\+/g)).toHaveLength(2);
    expect(src.match(/samples >= budget/g)).toHaveLength(2);
  });

  it("EX1a: the entry derives the extinction and the shadow step from the grid's longest index side", () => {
    const { renderer, grids } = setup();
    const src = new VDBVolumeMaterial(renderer, grids, 0).entrySource;
    // The longest side comes from the pool record (inclusive index box, so + 1), never below one voxel.
    expect(src).toContain("let dims = vec3f(vdbIndexMax(grid_id) - vdbIndexMin(grid_id) + vec3i(1));");
    expect(src).toContain("let longest = max(max(dims.x, max(dims.y, dims.z)), 1.0);");
    // An explicit density_scale is used as it is (the uniform's value, no arithmetic: 0.1's frames byte for byte).
    expect(src).toMatch(
      /var extinction = density_scale;\s*if !\(extinction > 0\.0\) \{\s*extinction = optical_depth \/ \(longest \* max\(density_reference, 1\.0e-20\)\);\s*\}/,
    );
    expect(VDB_VOLUME_MIN_REFERENCE).toBe(1e-20);
    // shadow_reach 0 keeps 0.1's shadow ray (step_size steps, the first one step away).
    expect(src).toMatch(
      /var shadow_step = step_size;\s*var shadow_start = step_size;\s*if shadow_reach > 0\.0 \{\s*shadow_step = shadow_reach \* longest \/ f32\(max\(shadow_n, 1\)\);\s*shadow_start = shadow_step \* 0\.5;\s*\}/,
    );
    // Both marches use the derived values, and nothing else scales the density.
    expect(src).toContain("max(vdbSample(&acc, pos), 0.0) * extinction;");
    expect(src).toContain("max(vdbSample(&sacc, pos + sun_idx * st), 0.0) * extinction * shadow_density;");
    expect(src).toContain("var st = shadow_start;");
    expect(src).toContain("tau += sd * shadow_step;");
    expect(src).toContain("st += shadow_step;");
    expect(src.match(/density_scale/g)).toHaveLength(2); // the parameter and the one read
    expect(src.match(/optical_depth/g)).toHaveLength(2);
    expect(src.match(/density_reference/g)).toHaveLength(2);
  });

  it("EX1a: vdbVolumeMarchScales is the CPU twin of those lines", () => {
    const base = { densityScale: 0, opticalDepth: 14, stepSize: 0.75, shadowSteps: 12, shadowReach: 0.3 };
    // Defaults: the optical depth across the longest side is opticalDepth whatever the resolution.
    for (const longest of [8, 64, 96, 577, 1024]) {
      const s = vdbVolumeMarchScales(longest, base);
      expect(s.extinction * longest).toBeCloseTo(14, 12);
      // ...at the reference density, whatever the grid's value range: extinction x density is what the march integrates.
      for (const reference of [0.047, 0.5, 5.7]) {
        const r = vdbVolumeMarchScales(longest, { ...base, densityReference: reference });
        expect(r.extinction * reference * longest).toBeCloseTo(14, 10);
        expect(r.shadowStep).toBe(s.shadowStep);
      }
      // The shadow ray spans shadowReach of the side: 12 midpoint samples.
      expect(s.shadowStep * 12).toBeCloseTo(0.3 * longest, 12);
      expect(s.shadowStart).toBe(s.shadowStep / 2);
    }
    // A coarse preview (k-times larger voxels, a k-times shorter index side) gets k times the extinction per voxel:
    // the same optical depth across the box, with no voxelRatio scale.
    expect(vdbVolumeMarchScales(48, base).extinction / vdbVolumeMarchScales(192, base).extinction).toBeCloseTo(4, 12);
    // An explicit densityScale is the extinction per voxel as given, for any grid (0.1).
    for (const longest of [8, 577]) expect(vdbVolumeMarchScales(longest, { ...base, densityScale: 40, densityReference: 0.2 }).extinction).toBe(40);
    // A zero or negative reference never divides by zero (the shader's clamp).
    expect(vdbVolumeMarchScales(10, { ...base, densityReference: 0 }).extinction).toBe(14 / (10 * 1e-20));
    // shadowReach 0 is 0.1's shadow ray.
    expect(vdbVolumeMarchScales(577, { ...base, shadowReach: 0 })).toEqual({ extinction: 14 / 577, shadowStep: 0.75, shadowStart: 0.75 });
    // The shadow step count is clamped as in the shader; 0 steps divides by 1.
    expect(vdbVolumeMarchScales(100, { ...base, shadowSteps: 1000 }).shadowStep).toBeCloseTo(30 / 128, 12);
    expect(vdbVolumeMarchScales(100, { ...base, shadowSteps: 1000, shadowStepsCap: 32 }).shadowStep).toBeCloseTo(30 / 32, 12);
    expect(vdbVolumeMarchScales(100, { ...base, shadowSteps: 0 }).shadowStep).toBe(30);
    expect(vdbVolumeMarchScales(100, { ...base, shadowSteps: 7.9 }).shadowStep).toBeCloseTo(30 / 7, 12);
    // A dead or empty grid (index box max < min) never divides by zero.
    expect(vdbVolumeMarchScales(0, base).extinction).toBe(14);
    expect(vdbVolumeMarchScales(-3, base).extinction).toBe(14);
  });

  it("EX1a: densityReference is the grid's root average, read from pool.info at construction and at each render", () => {
    expect(vdbVolumeDensityReference(0.25)).toBe(0.25);
    for (const none of [Number.NaN, 0, -1, Infinity, undefined]) expect(vdbVolumeDensityReference(none)).toBe(1);

    const averages = new Map<number, number>([[0, 0.25], [1, Number.NaN], [2, 3]]);
    const pool = { ...fakePool(shared.backend.device), revision: 1, calls: 0, info: (_id: number): { rootAverage: number } => ({ rootAverage: 0 }) };
    pool.info = (id) => {
      pool.calls++;
      if (!averages.has(id)) throw new Error(`no grid ${id}`);
      return { rootAverage: averages.get(id)! };
    };
    const grids = new VDBGridNode(shared, pool, { helpers: ["rayClipSupport"] });
    const render = (m: VDBVolumeMaterial): void => (m.densityReference as unknown as { update(frame: object): void }).update({});

    const mat = new VDBVolumeMaterial(shared, grids, 0);
    expect(mat.densityReference.value).toBe(0.25); // known before the first render
    render(mat);
    render(mat);
    expect(pool.calls).toBe(1); // same pool revision and id: not read again
    // pool.replace (a new revision) with other values: the next render follows.
    averages.set(0, 0.5);
    pool.revision = 2;
    render(mat);
    expect(mat.densityReference.value).toBe(0.5);
    // Another grid id: its own mean; a grid without the statistic reads 1; a dead id keeps the last value.
    mat.gridId.value = 2;
    render(mat);
    expect(mat.densityReference.value).toBe(3);
    mat.gridId.value = 1;
    render(mat);
    expect(mat.densityReference.value).toBe(1);
    mat.gridId.value = 7;
    render(mat);
    expect(mat.densityReference.value).toBe(1);
    // Auto off: the value is the caller's.
    mat.gridId.value = 2;
    mat.densityReferenceAuto = false;
    mat.densityReference.value = 0.75;
    render(mat);
    expect(mat.densityReference.value).toBe(0.75);

    // A constructor value pins it (a sequence sharing one scale); a node id is never looked up.
    const pinned = new VDBVolumeMaterial(shared, grids, 0, { densityReference: 2 });
    expect(pinned.densityReferenceAuto).toBe(false);
    render(pinned);
    expect(pinned.densityReference.value).toBe(2);
    const calls = pool.calls;
    const byNode = new VDBVolumeMaterial(shared, grids, { isNode: true });
    render(byNode);
    expect(byNode.densityReference.value).toBe(1);
    expect(pool.calls).toBe(calls);
  });

  it("compiles custom caps in", () => {
    const { renderer, grids } = setup();
    const src = new VDBVolumeMaterial(renderer, grids, 0, { maxStepsCap: 256, shadowStepsCap: 32, sampleBudgetCap: 4096 }).entrySource;
    expect(src).toContain("clamp(max_steps, 1.0, 256.0)");
    expect(src).toContain("clamp(shadow_steps, 0.0, 32.0)");
    expect(src).toContain("let budget = 4096;");
  });

  it("validates the node, the id and the caps", () => {
    const { renderer, grids } = setup();
    expect(code(() => new VDBVolumeMaterial(renderer, {} as never, 0))).toBe("VDB_BAD_OPTION");
    // The node must compile vdbSample and the support clip.
    const noHelper = setup({}).grids;
    expect(() => new VDBVolumeMaterial(renderer, noHelper, 0)).toThrow(/helpers: \['rayClipSupport'\]/);
    expect(code(() => new VDBVolumeMaterial(renderer, setup({ profile: "read", helpers: [] }).grids, 0))).toBe("VDB_BAD_OPTION");
    expect(() => new VDBVolumeMaterial(renderer, setup({ profile: "read" }).grids, 0)).toThrow(/profile 'sample' or 'march'/);
    expect(code(() => new VDBVolumeMaterial(renderer, setup({ profile: "march", helpers: ["rayClipSupport", "hddaCellEnd"] }).grids, 0))).toBeUndefined();
    // Another renderer, on another device or on the same one: one VDBGridNode per renderer.
    expect(code(() => new VDBVolumeMaterial(fakeRenderer().renderer, grids, 0))).toBe("VDB_BAD_OPTION");
    const sameDevice = fakeRenderer(shared.backend.device).renderer;
    expect(() => new VDBVolumeMaterial(sameDevice, grids, 0)).toThrow(/another renderer.*one VDBGridNode per renderer/);
    expect(code(() => new VDBVolumeMaterial(sameDevice, new VDBGridNode(sameDevice, fakePool(shared.backend.device), { helpers: ["rayClipSupport"] }), 0))).toBeUndefined();
    expect(code(() => new VDBVolumeMaterial({ backend: { isWebGPUBackend: true, device: null } } as never, grids, 0))).toBe("VDB_UNSUPPORTED_DEVICE");
    for (const id of [-1, 1.5, Number.NaN, "0", null]) {
      expect(code(() => new VDBVolumeMaterial(renderer, grids, id as never))).toBe("VDB_BAD_OPTION");
    }
    for (const caps of [{ maxStepsCap: 0 }, { shadowStepsCap: 1.5 }, { sampleBudgetCap: -1 }]) {
      expect(code(() => new VDBVolumeMaterial(renderer, grids, 0, caps))).toBe("VDB_BAD_OPTION");
    }
  });

  it("takes a uint node as the id, unchanged", () => {
    const { renderer, grids } = setup();
    const node = { isNode: true, tag: "my id" };
    expect(new VDBVolumeMaterial(renderer, grids, node).gridId).toBe(node);
  });
});

describe("VDBGridNode helpers option (K2.3)", () => {
  it("passes helpers to the module, normalized as a sorted set", () => {
    const { grids } = setup({ profile: "march", helpers: ["rayClipSupport", "cellBoundTrilinear", "rayClipSupport"] });
    expect(grids.options.helpers).toEqual(["cellBoundTrilinear", "rayClipSupport"]);
    const mod = grids.module as unknown as { moduleFor(ref: string): string };
    const text = mod.moduleFor("vdbPool.value");
    expect(text).toContain("fn vdbRayClipSupport(");
    expect(text).toContain("fn vdbCellBoundTrilinear(");
    expect(text).not.toContain("fn vdbHddaCellEnd(");
    // Without helpers the option is absent (and the module has none).
    expect("helpers" in setup({}).grids.options).toBe(false);
    // One-shot iterables survive validation; bad helpers are the generator's VDB_BAD_OPTION.
    expect(setup({ helpers: new Set(["rayClipSupport"]).values() }).grids.options.helpers).toEqual(["rayClipSupport"]);
    expect(code(() => setup({ helpers: ["nope"] }))).toBe("VDB_BAD_OPTION");
    expect(code(() => setup({ helpers: "rayClipSupport" }))).toBe("VDB_BAD_OPTION");
    expect(code(() => setup({ profile: "sample", helpers: ["hddaCellEnd"] }))).toBe("VDB_BAD_OPTION");
  });
});

describe("vdbProxyGeometry (K2.3)", () => {
  const boxOf = (g: THREE.BufferGeometry) => {
    g.computeBoundingBox();
    return g.boundingBox!;
  };

  it("pad 0 is pool.info(id).worldBBox; pad 1 adds the trilinear support shell", async () => {
    const device = new FakeDevice();
    const pool = await VDBGridPool.create(device.asGPU());
    const id = pool.add(makeImage({ bytes: 4096, voxelSize: 0.5, translation: [1, 2, 3], bboxMin: [-4, 0, 2], bboxMax: [7, 3, 9] }));
    const info = pool.info(id);
    const box = boxOf(vdbProxyGeometry(info));
    for (let a = 0; a < 3; a++) {
      expect(box.min.getComponent(a)).toBeCloseTo(info.worldBBox.min[a]!, 6);
      expect(box.max.getComponent(a)).toBeCloseTo(info.worldBBox.max[a]!, 6);
    }
    const padded = boxOf(vdbProxyGeometry(info, { pad: 1 }));
    for (let a = 0; a < 3; a++) {
      expect(padded.min.getComponent(a)).toBeCloseTo(info.worldBBox.min[a]! - 0.5, 6);
      expect(padded.max.getComponent(a)).toBeCloseTo(info.worldBBox.max[a]! + 0.5, 6);
    }
    expect(code(() => vdbProxyGeometry(info, { pad: -1 }))).toBe("VDB_BAD_OPTION");
  });

  it("bounds a rotated instance by its transformed corners", () => {
    // 90° about z: index (x, y, z) -> world (-y, x, z).
    const info = { indexBBox: { min: [0, 0, 0], max: [3, 1, 0] }, indexToWorld: [0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0] };
    const box = boxOf(vdbProxyGeometry(info));
    expect(box.min.toArray()).toEqual([-2, 0, 0]);
    expect(box.max.toArray()).toEqual([0, 4, 1]);
  });
});
