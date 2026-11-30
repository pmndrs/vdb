/**
 * P1.16: the load-counting twin of the lean reader (`LeanReadCounter`).
 *
 * Oracles: the values it returns equal the plain CPU readers' (`vdbReadValueF32Cpu`, `isActive`,
 * `vdbSampleTrilinearCpu`) for every cache and grid type, so a twin that loaded the wrong word would fail; the
 * counts on a one-root-tile dense block are derived by hand from the WGSL (`core/wgsl/lean.ts`):
 * root walk to the lower node = tile count 1 + key 2 + child 1 + upper mask 1 + upper entry 1 = 6 words;
 * lower child lookup = mask 1 + entry 1 = 2; a Float voxel = 1.
 */
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { vdbModuleWgsl } from "../../src/core/index.js";
import { vdbBuildFromDense, vdbQuantize } from "../../src/tools/index.js";
import { LeanReadCounter, isActive, vdbReadValueF32Cpu, type LeanCache } from "../../src/tools/internal.js";
import { vdbSampleTrilinearCpu } from "../../src/tools/cpu/sample-trilinear.js";
import { NvdbFile } from "../../src/tools/nvdb-file.js";

type Vec3 = [number, number, number];
const CACHES: LeanCache[] = ["leaf", "lower", "lowerLeaf"];
const fr = Math.fround;

function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** 32^3 voxels at the origin, all positive: one root tile, one upper and one lower node, 64 leaves, no tiles inside. */
function block(): Uint32Array {
  const r = rng(7);
  return vdbBuildFromDense(Float32Array.from({ length: 32 * 32 * 32 }, () => fr(0.1 + r())), [32, 32, 32]);
}

const fixture = (name: string) => fileURLToPath(new URL(`../../../../fixtures/primitives/${name}.nvdb`, import.meta.url));
const load = (name: string): Uint32Array => {
  const b = readFileSync(fixture(name));
  return NvdbFile.fromArrayBuffer(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer).gridImage(0);
};
const present = ["sphere_fog_float", "sphere_fog_fp8", "sphere_fog_fpn", "torus_fog_fpn"].every((n) => existsSync(fixture(n)));

function grids(): { name: string; image: Uint32Array }[] {
  const out = [{ name: "block (float)", image: block() }];
  out.push({ name: "block (half)", image: vdbQuantize(out[0]!.image, "half") });
  for (const mode of ["fp4", "fp8", "fp16", "fpn"] as const) out.push({ name: `block (${mode})`, image: vdbQuantize(out[0]!.image, mode) });
  if (present) {
    const sphere = load("sphere_fog_float");
    out.push({ name: "sphere_fog_float", image: sphere }, { name: "sphere_fog_half", image: vdbQuantize(sphere, "half") });
    for (const n of ["sphere_fog_fp8", "sphere_fog_fpn", "torus_fog_fpn"]) out.push({ name: n, image: load(n) });
  }
  return out;
}

describe("LeanReadCounter: the values are the plain readers'", () => {
  for (const { name, image } of grids()) {
    for (const cache of CACHES) {
      it(`${name}, cache '${cache}': reads through one accessor, active bits and samples`, () => {
        const r = rng(31);
        const span = name.startsWith("block") ? 40 : 130;
        const lo = name.startsWith("block") ? -4 : -65;
        const c = new LeanReadCounter(image, { cache });
        const acc = c.accessor();
        let at: Vec3 = [0, 0, 0];
        for (let k = 0; k < 4000; k++) {
          // Mostly short steps (cache hits and near misses), sometimes a jump (lower-node and root-tile changes).
          at = r() < 0.2 ? [lo + Math.floor(r() * span), lo + Math.floor(r() * span), lo + Math.floor(r() * span)] : [at[0] + Math.floor(r() * 5) - 2, at[1] + Math.floor(r() * 5) - 2, at[2] + Math.floor(r() * 19) - 9];
          expect(c.readValue(acc, at), `${at}`).toBe(vdbReadValueF32Cpu(image, at));
          if (k % 16 === 0) expect(c.isActive(acc, at), `active ${at}`).toBe(isActive(image, at));
        }
        for (const outside of ["background", "zero"] as const) {
          const s = new LeanReadCounter(image, { cache, outside });
          const a = s.accessor();
          for (let k = 0; k < 1500; k++) {
            const p: Vec3 = [fr(lo + r() * span), fr(lo + r() * span), fr(lo + r() * span)];
            const want = vdbSampleTrilinearCpu(image, p, { outside });
            expect(Math.abs(s.sample(a, p) - want), `${p}`).toBeLessThanOrEqual(2e-6 * Math.max(1, Math.abs(want)));
          }
        }
      });
    }
  }
});

describe("LeanReadCounter: words loaded (hand-derived from the WGSL)", () => {
  const image = block();
  const words = (c: LeanReadCounter) => c.counts.table + c.counts.image;

  it("vdbAccessorInit and vdbAccessorInitUnchecked", () => {
    const table: [("background" | "zero"), ("checked" | "unchecked"), number, number][] = [
      ["background", "checked", 1, 4 + 1],
      ["zero", "checked", 1, 14 + 1],
      ["background", "unchecked", 1, 1 + 1],
      ["zero", "unchecked", 1, 7 + 1],
      ["zero", "unchecked", 3, 8 + 1],
    ];
    for (const [outside, init, compiledTypes, want] of table) {
      const c = new LeanReadCounter(image, { outside, compiledTypes });
      c.accessor(init);
      expect(words(c), `${outside} ${init} ${compiledTypes}`).toBe(want);
      expect(c.counts.image).toBe(1);
    }
  });

  it("the unchecked init's WGSL makes exactly the loads the twin counts", () => {
    const body = (code: string) => /fn vdbAccessorInitUnchecked\(g: u32\) -> VdbAccessor \{([\s\S]*?)\n\}/.exec(code)![1]!;
    const loads = (code: string) => (body(code).match(/vdb_rec\(|vdb_ln_w\(/g) ?? []).length;
    const base = { slot: { group: 0, firstBinding: 0 }, profile: "sample", reader: "lean", helpers: ["accessorUnchecked"] } as const;
    expect(loads(vdbModuleWgsl({ ...base, types: ["float"] }))).toBe(2);
    expect(loads(vdbModuleWgsl({ ...base, types: ["float"], outside: "zero" }))).toBe(8);
    expect(loads(vdbModuleWgsl({ ...base, types: ["float", "fp8", "fpn"], outside: "zero" }))).toBe(9);
    expect(body(vdbModuleWgsl({ ...base, types: ["float"] }))).not.toMatch(/vdb_live|vdb_type_ok|vdbGridType/);
  });

  it("vdbReadValue per cache: first read, the same leaf, another leaf of the lower node", () => {
    const want: Record<LeanCache, [number, number, number, number]> = {
      // [first read, same leaf, next leaf, back to the first leaf]
      leaf: [9, 1, 9, 9],
      lower: [9, 3, 3, 3],
      lowerLeaf: [9, 1, 3, 3],
    };
    for (const cache of CACHES) {
      const c = new LeanReadCounter(image, { cache });
      const acc = c.accessor();
      const got = ([[3, 3, 3], [4, 3, 3], [9, 3, 3], [4, 3, 3]] as Vec3[]).map((ijk) => {
        c.reset();
        c.readValue(acc, ijk);
        return words(c);
      });
      expect(got, cache).toEqual(want[cache]);
    }
  });

  it("vdbSample per cache: inside one leaf, across a leaf face in z, y and x, across a corner", () => {
    const points: Vec3[] = [[3.5, 3.5, 3.5], [3.5, 3.5, 7.5], [3.5, 7.5, 3.5], [7.5, 3.5, 3.5], [7.5, 7.5, 7.5]];
    const want: Record<LeanCache, { cold: number[]; warm: number[] }> = {
      // leaf: 8 values + 8 words per walk; the x-fastest tap order alternates leaves across an x face (8 walks).
      leaf: { cold: [16, 24, 40, 72, 72], warm: [16, 24, 40, 72, 72] },
      // lower: 3 words per tap, + 6 for the walk to the lower node when it is not the cached one.
      lower: { cold: [30, 30, 30, 30, 30], warm: [24, 24, 24, 24, 24] },
      // lowerLeaf: 8 values + 2 per leaf change (+ 6 cold).
      lowerLeaf: { cold: [16, 18, 22, 30, 30], warm: [10, 12, 16, 24, 24] },
    };
    for (const cache of CACHES) {
      const cold: number[] = [];
      const warm: number[] = [];
      const distinct: number[] = [];
      for (const p of points) {
        const c = new LeanReadCounter(image, { cache });
        const fresh = c.accessor();
        c.reset();
        c.sample(fresh, p);
        cold.push(words(c));
        // Warm: the accessor last read a far leaf of the same lower node.
        const acc = c.accessor();
        c.readValue(acc, [25, 25, 25]);
        c.reset();
        c.sample(acc, p);
        warm.push(words(c));
        distinct.push(c.counts.distinct);
      }
      expect({ cold, warm }, cache).toEqual({ cold: want[cache].cold, warm: want[cache].warm });
      // Fewer different words than loads wherever taps share a leaf: the child mask word and table entry repeat.
      distinct.forEach((d, k) => expect(d, `${cache} point ${k}`).toBeLessThanOrEqual(warm[k]!));
      if (cache !== "leaf") expect(distinct[0], cache).toBe(10);
    }
  });
});
