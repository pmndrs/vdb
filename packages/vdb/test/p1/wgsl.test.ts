/**
 * P1.3–P1.5 generator checks without a GPU (the GPU parity is e2e/p1-parity.spec.ts): what each new variant pulls
 * in, and the lean reader's baked offsets against the vendored stride tables (so a NanoVDB ABI change that moves a
 * field fails here, not in a render).
 */
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { vdbModuleWgsl, type VDBModuleOptions } from "../../src/core/index.js";
import { LEAN_OFFSETS } from "../../src/core/wgsl/lean.js";
import { vdbModuleDeclarations } from "../../src/core/wgsl/generate.js";

const STRIDES = JSON.parse(readFileSync(new URL("../../vendor/stride-tables.json", import.meta.url), "utf8")) as {
  defines: Record<string, number | string>;
  gridTypeConstants: Record<string, Record<string, number>>;
};
const slot = { group: 0, firstBinding: 0 } as const;

describe("P1.5 lean reader", () => {
  it("bakes the vendored stride tables' offsets (Float, Half and every Fp type above the leaf)", () => {
    const d = (k: string) => Number(STRIDES.defines[`PNANOVDB_${k}`]);
    expect(LEAN_OFFSETS.gridSize).toBe(d("GRID_SIZE"));
    expect(LEAN_OFFSETS.treeRootOffset).toBe(d("TREE_OFF_NODE_OFFSET_ROOT"));
    expect(LEAN_OFFSETS.rootTableSize).toBe(d("ROOT_OFF_TABLE_SIZE"));
    expect(LEAN_OFFSETS.rootTileChild).toBe(d("ROOT_TILE_OFF_CHILD"));
    expect(LEAN_OFFSETS.rootTileState).toBe(d("ROOT_TILE_OFF_STATE"));
    expect(LEAN_OFFSETS.upperValueMask).toBe(d("UPPER_OFF_VALUE_MASK"));
    expect(LEAN_OFFSETS.upperChildMask).toBe(d("UPPER_OFF_CHILD_MASK"));
    expect(LEAN_OFFSETS.lowerValueMask).toBe(d("LOWER_OFF_VALUE_MASK"));
    expect(LEAN_OFFSETS.lowerChildMask).toBe(d("LOWER_OFF_CHILD_MASK"));
    expect(LEAN_OFFSETS.leafValueMask).toBe(d("LEAF_OFF_VALUE_MASK"));
    expect(LEAN_OFFSETS.leafFlags).toBe(d("LEAF_OFF_BBOX_DIF_AND_FLAGS"));
    for (const t of ["FLOAT", "HALF", "FP4", "FP8", "FP16", "FPN"]) {
      const g = STRIDES.gridTypeConstants[t]!;
      expect(g.root_off_background, t).toBe(LEAN_OFFSETS.rootBackground);
      expect(g.root_size, t).toBe(LEAN_OFFSETS.rootTiles);
      expect(g.root_tile_size, t).toBe(LEAN_OFFSETS.rootTileSize);
      expect(g.root_tile_off_value, t).toBe(LEAN_OFFSETS.rootTileValue);
      expect(g.upper_off_table, t).toBe(LEAN_OFFSETS.upperTable);
      expect(g.lower_off_table, t).toBe(LEAN_OFFSETS.lowerTable);
      expect(g.table_stride, t).toBe(LEAN_OFFSETS.tableStride);
      expect(g.leaf_off_table, t).toBe(LEAN_OFFSETS.leafTable);
    }
    // Fp leaves: minimum and quantum sit just before the table (LeafFnBase).
    expect(LEAN_OFFSETS.leafTable - d("LEAF_TABLE_NEG_OFF_MINIMUM")).toBe(LEAN_OFFSETS.leafMinimum);
    expect(LEAN_OFFSETS.leafTable - d("LEAF_TABLE_NEG_OFF_QUANTUM")).toBe(LEAN_OFFSETS.leafQuantum);
  });

  it("pulls in no vendored function, only the grid-type constants", () => {
    for (const types of [["float"], ["float", "fp8", "fpn"], ["half"]] as const) {
      for (const profile of ["read", "sample"] as const) {
        const decls = vdbModuleDeclarations({ slot, types, profile, reader: "lean", outside: "zero" });
        const fns = decls.filter((n) => !/^PNANOVDB_GRID_TYPE_/.test(n));
        // sample's vdbRayClip keeps the vendored slab test (its one vendored function).
        expect(fns, `${types}/${profile}`).toEqual(profile === "sample" ? ["pnanovdb_hdda_ray_clip"] : []);
      }
    }
    const code = vdbModuleWgsl({ slot, types: ["float"], profile: "read", reader: "lean" });
    expect(code).not.toContain("vdb_readaccessor");
    expect(code).toContain("fn vdbReadValue(");
    expect(code).toContain("fn vdbIsActive(");
    expect(vdbModuleWgsl({ slot, types: ["float"], profile: "read", reader: "lean", isActive: false })).not.toContain("fn vdbIsActive(");
  });
});

describe("P1.3 / P1.4 majorant profile", () => {
  const m = (o: Partial<VDBModuleOptions>) => vdbModuleWgsl({ slot, types: ["float"], profile: "majorant", ...o } as VDBModuleOptions);
  it("brick and global are sample + the walk (no march layer); nodeMax adds it", () => {
    for (const majorant of ["brick", "global"] as const) {
      const code = m({ majorant });
      expect(code).toContain("fn vdbMajorantInit(");
      expect(code).toContain("fn vdbMajorantNext(");
      expect(code).toContain("fn vdbMajorantGlobal(");
      expect(code).toContain("fn vdbSample(");
      expect(code).not.toContain("vdb_hdda_init");
      expect(code).not.toContain("fn vdbNodeMax(");
    }
    expect(m({ majorant: "brick" })).toContain("VDB_MAJORANT_MAGIC");
    expect(m({ majorant: "global" })).not.toContain("VDB_MAJORANT_MAGIC");
    const node = m({ majorant: "nodeMax" });
    expect(node).toContain("fn vdbNodeMax(");
    expect(node).toContain("fn vdb_maj_bound(");
  });

  it("minima adds vdbMajorantMinimum only when asked; outside 'zero' clamps the global bound at 0", () => {
    expect(m({})).not.toContain("vdbMajorantMinimum");
    expect(m({ minima: true })).toContain("fn vdbMajorantMinimum(");
    expect(m({ outside: "zero" })).toContain("max(bitcast<f32>(vdb_rec(g, VDB_REC_VALUE_MAX)), 0.0)");
    expect(m({ sampler: "nearest", majorant: "global" })).toContain("vec3f(vdbIndexMin(g)) - vec3f(0.5)");
  });

  it("default modules keep their bytes: a sample module never mentions the majorant", () => {
    expect(vdbModuleWgsl({ slot, types: ["float"], profile: "sample" })).not.toMatch(/Majorant|VDB_MAJ/);
  });
});

describe("EX1f-b majorant helpers (opt-in: world and global inits, the two trackers)", () => {
  const base = { slot, types: ["float"], profile: "majorant" } as const;
  const m = (o: Partial<VDBModuleOptions>) => vdbModuleWgsl({ ...base, ...o } as VDBModuleOptions);
  const all = ["majorantWorld", "majorantGlobal", "deltaTrack", "ratioTrack"] as const;

  it("none is emitted unless listed, and a module without them keeps its bytes", () => {
    for (const majorant of ["brick", "global", "nodeMax"] as const) {
      const plain = m({ majorant });
      expect(plain).not.toMatch(/vdbMajorantInitWorld|vdbMajorantInitGlobal|vdbDeltaTrack|vdbRatioTrack|VdbCollision|VdbTransmittance/);
    }
    // The brick / global iterator has no ray fields without a tracker.
    expect(m({})).not.toMatch(/\n    o: vec3f,\n    d: vec3f,/);
    expect(m({ helpers: ["majorantWorld", "majorantGlobal"] })).not.toMatch(/\n    o: vec3f,\n    d: vec3f,/);
    // Listing a helper only appends: the module without it is a prefix but for the iterator's ray fields.
    expect(m({ helpers: ["majorantWorld"] }).startsWith(m({}))).toBe(true);
    expect(m({ helpers: ["majorantGlobal"] }).startsWith(m({}))).toBe(true);
  });

  it("each helper emits its function; the trackers call the host's random function by name", () => {
    const code = m({ helpers: all, random: "hostRand" });
    expect(code).toContain("fn vdbMajorantInitWorld(g: u32, o: vec3f, d: vec3f, tMin: f32, tMax: f32) -> VdbMajorantIter {");
    expect(code).toContain("return vdbMajorantInit(g, vdbWorldToIndex(g, o), vdbWorldToIndexDir(g, d), tMin, tMax);");
    expect(code).toContain("fn vdbMajorantInitGlobal(g: u32, o: vec3f, d: vec3f, tMin: f32, tMax: f32) -> VdbMajorantIter {");
    expect(code).toContain("fn vdbDeltaTrack(it: ptr<function, VdbMajorantIter>, acc: ptr<function, VdbAccessor>, sigma: f32, maxLookups: u32) -> VdbCollision {");
    expect(code).toContain("fn vdbRatioTrack(it: ptr<function, VdbMajorantIter>, acc: ptr<function, VdbAccessor>, sigma: vec3f, cutoff: f32, maxLookups: u32) -> VdbTransmittance {");
    // delta: a distance draw and an accept draw; ratio: a distance draw and a roulette draw
    expect(code.match(/hostRand\(\)/g)).toHaveLength(4);
    expect(code).not.toContain("fn hostRand"); // the host declares it
    // the iterator keeps the ray, set by both inits
    expect(code).toMatch(/struct VdbMajorantIter \{[^}]*\n    o: vec3f,\n    d: vec3f,/);
    expect(code.match(/it\.o = o;\n    it\.d = d;/g)).toHaveLength(2);
    // one tracker alone
    const delta = m({ helpers: ["deltaTrack"], random: "rnd" });
    expect(delta).toContain("fn vdbDeltaTrack(");
    expect(delta).not.toContain("vdbRatioTrack");
    expect(delta.match(/rnd\(\)/g)).toHaveLength(2);
  });

  it("vdbMajorantInitGlobal: its own one-segment init in a brick module, vdbMajorantInit in a global one", () => {
    const brick = m({ majorant: "brick", helpers: ["majorantGlobal"] });
    const body = brick.slice(brick.indexOf("fn vdbMajorantInitGlobal("));
    expect(body).toContain("it.mode = 1u;");
    expect(body).not.toContain("VDB_REC_FLAG_HAS_BRICK_MAJORANT");
    const global = m({ majorant: "global", helpers: ["majorantGlobal"] });
    expect(global.slice(global.indexOf("fn vdbMajorantInitGlobal("))).toContain("return vdbMajorantInit(g, o, d, tMin, tMax);");
  });

  it("every walk and the lean reader take them; nodeMax has no global init", () => {
    for (const majorant of ["brick", "global"] as const) {
      for (const reader of ["vendored", "lean"] as const) {
        const code = m({ majorant, reader, minima: true, outside: "zero", helpers: all, random: "r" });
        for (const fn of ["vdbMajorantInitWorld", "vdbMajorantInitGlobal", "vdbDeltaTrack", "vdbRatioTrack"]) expect(code, `${majorant}/${reader}`).toContain(`fn ${fn}(`);
      }
    }
    const node = m({ majorant: "nodeMax", helpers: ["majorantWorld", "deltaTrack", "ratioTrack"], random: "r" });
    expect(node).toContain("fn vdbDeltaTrack(");
    expect(node.match(/\n    o: vec3f,\n    d: vec3f,/g)).toHaveLength(1); // its iterator already had the ray
    expect(() => m({ majorant: "nodeMax", helpers: ["majorantGlobal"] })).toThrow(/'majorantGlobal' needs majorant 'brick' or 'global'/);
  });

  it("bad options: the profile, a missing or invalid random, random without a tracker", () => {
    expect(() => vdbModuleWgsl({ slot, types: ["float"], profile: "sample", helpers: ["majorantWorld"] })).toThrow(/needs profile 'majorant'/);
    expect(() => vdbModuleWgsl({ slot, types: ["float"], profile: "march", helpers: ["deltaTrack"], random: "r" })).toThrow(/needs profile 'majorant'/);
    expect(() => m({ helpers: ["deltaTrack"] })).toThrow(/need random: '<name>'/);
    expect(() => m({ helpers: ["ratioTrack"] })).toThrow(/need random: '<name>'/);
    expect(() => m({ helpers: ["majorantWorld"], random: "r" })).toThrow(/random applies to the helpers/);
    expect(() => m({ random: "r" })).toThrow(/random applies to the helpers/);
    for (const bad of ["my rand", "rand()", "1rand", "", "fn", "__r", "_", "vdbRand", 7]) {
      expect(() => m({ helpers: ["deltaTrack"], random: bad as string }), String(bad)).toThrow(/random/);
    }
    // random is part of the module: two names give two texts, the same name the same bytes
    expect(m({ helpers: ["deltaTrack"], random: "a1" })).not.toBe(m({ helpers: ["deltaTrack"], random: "a2" }));
    expect(m({ helpers: ["deltaTrack"], random: "a1" })).toBe(m({ helpers: new Set(["deltaTrack"] as const), random: "a1" }));
  });
});
