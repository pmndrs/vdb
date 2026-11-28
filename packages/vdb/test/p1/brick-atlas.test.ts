/**
 * P1.12, the optional "B" path: `vdbBrickAtlas(image)` builds pmndrs/pathtracer's V3.2 brick atlas + indirection from a
 * NanoVDB grid's leaves, and must equal its `buildBrickAtlas(resolution, dense)` bit for bit on `vdb-smoke` and cloud256.
 *
 * Its own function is the oracle when a pathtracer checkout with it sits beside this repo (`PMNDRS_PATHTRACER_DIR`, or
 * `../pathtracer` / `../pmndrs-pathtracer` next to the repo root; read-only, imported at test time, nothing copied); the
 * port `pathtracerBuildBrickAtlas` (examples/src/harness/p1-smoke.ts) otherwise, and the port must equal its function
 * where both exist. The dense inputs: `vdb-smoke` rebuilt from fixtures/vdb-samples/smoke.vdb (P1.1, bit-equal to its
 * `vdb-smoke.f32`) and cloud256 from the port of its `cloudDensity(256)` remap (bit-equal to its `cloud256.f32` when
 * the checkout has the generated file).
 */
import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { describe, expect, it } from "vitest";
import { parseVdb, vdbBrickAtlas, vdbBuildFromDense, type VDBBrickAtlas } from "../../src/tools/index.js";
import { pathtracerBuildBrickAtlas, pathtracerCloud256, rng, smokeDense, toXMajor } from "../../../../examples/src/harness/p1-smoke.js";

type Atlas = Pick<VDBBrickAtlas, "resolution" | "cells" | "bricks" | "dims" | "data" | "indirection" | "occupied">;
type BuildBrickAtlas = (resolution: readonly [number, number, number], data: ArrayLike<number>) => Atlas;

const here = path.dirname(fileURLToPath(import.meta.url));
const repoParent = path.resolve(here, "../../../../..");
const candidates = [process.env.PMNDRS_PATHTRACER_DIR, path.join(repoParent, "pathtracer"), path.join(repoParent, "pmndrs-pathtracer"), path.resolve(here, "../../../../../../../../pathtracer")].filter(
  (p): p is string => !!p,
);
/** The first checkout whose volume.ts has `buildBrickAtlas` (V3.2). */
const ptDir = candidates.find((d) => {
  const f = path.join(d, "packages/pathtracer/src/volume/volume.ts");
  return existsSync(f) && readFileSync(f, "utf8").includes("export function buildBrickAtlas(");
});
async function theirs(): Promise<BuildBrickAtlas | null> {
  if (!ptDir) return null;
  const mod = (await import(/* @vite-ignore */ pathToFileURL(path.join(ptDir, "packages/pathtracer/src/volume/volume.ts")).href)) as { buildBrickAtlas: BuildBrickAtlas };
  return mod.buildBrickAtlas;
}

describe.skipIf(!ptDir)("P1.12 oracle: its own buildBrickAtlas from a sibling checkout", () => {
  it("imports and equals the port on a small random field", async () => {
    const fn = (await theirs())!;
    const res: [number, number, number] = [13, 20, 9];
    const r = rng(5);
    const d = Float32Array.from({ length: res[0] * res[1] * res[2] }, () => (r() < 0.6 ? 0 : Math.fround(r())));
    expectSameAtlas(fn(res, d), pathtracerBuildBrickAtlas(res, d));
  });
});

/** Field-by-field equality; data and indirection compared on their bits. */
function expectSameAtlas(ours: Atlas, want: Atlas): void {
  expect(ours.resolution).toEqual([...want.resolution]);
  expect(ours.cells).toEqual([...want.cells]);
  expect(ours.bricks).toEqual([...want.bricks]);
  expect(ours.dims).toEqual([...want.dims]);
  expect(ours.occupied).toBe(want.occupied);
  expect(ours.indirection.length).toBe(want.indirection.length);
  let ind = 0;
  for (let i = 0; i < want.indirection.length; i++) if (ours.indirection[i] !== want.indirection[i]) ind++;
  expect(ind).toBe(0);
  const a = new Uint32Array(ours.data.buffer, ours.data.byteOffset, ours.data.length);
  const b = new Uint32Array(want.data.buffer, want.data.byteOffset, want.data.length);
  expect(a.length).toBe(b.length);
  let diff = 0;
  for (let i = 0; i < b.length; i++) if (a[i] !== b[i]) diff++;
  expect(diff).toBe(0);
}

const SMOKE = fileURLToPath(new URL("../../../../fixtures/vdb-samples/smoke.vdb", import.meta.url));

describe.skipIf(!existsSync(SMOKE))("P1.12 vdbBrickAtlas = its buildBrickAtlas on vdb-smoke", () => {
  const buf = existsSync(SMOKE) ? readFileSync(SMOKE) : Buffer.alloc(0);
  const dense = existsSync(SMOKE) ? smokeDense(parseVdb(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength))) : null;

  it("bit-identical to the port, and to its own function when the checkout has it", async () => {
    const { resolution: res, density } = dense!;
    const image = vdbBuildFromDense(toXMajor(density, res), res);
    const ours = vdbBrickAtlas(image, { resolution: res });
    const port = pathtracerBuildBrickAtlas(res, density);
    expect(ours.occupied).toBeGreaterThan(100);
    expect(ours.occupied).toBeLessThan(ours.indirection.length);
    expectSameAtlas(ours, port);
    const fn = await theirs();
    if (fn) expectSameAtlas(ours, fn(res, density));
  });

  it("fail-before: the grid one voxel off, or the default resolution of a bordered grid, gives another atlas", () => {
    const { resolution: res, density } = dense!;
    const port = pathtracerBuildBrickAtlas(res, density);
    const shifted = vdbBuildFromDense(toXMajor(density, res), res, { origin: [1, 0, 0] });
    const a = vdbBrickAtlas(shifted, { resolution: [res[0] + 1, res[1], res[2]] });
    expect(() => expectSameAtlas(a, port)).toThrow();
    // Without `resolution` the cells end at the bbox (the 2-voxel zero border is cut): a different brick grid.
    const image = vdbBuildFromDense(toXMajor(density, res), res);
    expect(() => expectSameAtlas(vdbBrickAtlas(image), port)).toThrow();
  });
});

describe("P1.12 vdbBrickAtlas = its buildBrickAtlas on cloud256", () => {
  it("the port of its cloudDensity(256) remap equals its generated cloud256.f32 (when the checkout has it)", () => {
    const f32 = ptDir ? path.join(ptDir, "bench/assets/generated/volumes/cloud256.f32") : "";
    if (!f32 || !existsSync(f32)) return;
    const b = readFileSync(f32);
    const file = new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
    const port = pathtracerCloud256();
    expect(file.length).toBe(port.length);
    let diff = 0;
    for (let i = 0; i < file.length; i++) if (!Object.is(file[i], port[i])) diff++;
    expect(diff).toBe(0);
  }, 120_000);

  it("bit-identical to the port, and to its own function when the checkout has it", async () => {
    const res: [number, number, number] = [256, 256, 256];
    const density = pathtracerCloud256();
    const image = vdbBuildFromDense(toXMajor(density, res), res);
    const ours = vdbBrickAtlas(image, { resolution: res });
    // Its V3.2 row: about 23 % of the bricks occupied.
    expect(ours.occupied / ours.indirection.length).toBeGreaterThan(0.15);
    expect(ours.occupied / ours.indirection.length).toBeLessThan(0.35);
    expectSameAtlas(ours, pathtracerBuildBrickAtlas(res, density));
    const fn = await theirs();
    if (fn) expectSameAtlas(ours, fn(res, density));
  }, 300_000);
});

describe("P1.12 vdbBrickAtlas on other trees", () => {
  it("a block touching every face, tiles (collapse) and a non-zero background equal the port of the same field", () => {
    const res: [number, number, number] = [19, 9, 24];
    const r = rng(99);
    const density = Float32Array.from({ length: res[0] * res[1] * res[2] }, () => Math.fround(0.05 + r()));
    expectSameAtlas(vdbBrickAtlas(vdbBuildFromDense(toXMajor(density, res), res), { resolution: res }), pathtracerBuildBrickAtlas(res, density));
    // A uniform 40³ block collapses to tiles; inside a larger resolution (an empty border of bricks).
    const big: [number, number, number] = [40, 40, 40];
    const uniform = new Float32Array(40 * 40 * 40).fill(0.5);
    const tiled = vdbBuildFromDense(toXMajor(uniform, big), big, { origin: [3, 2, 1] });
    const res2: [number, number, number] = [50, 47, 44];
    const dense2 = new Float32Array(res2[0] * res2[1] * res2[2]);
    for (let z = 1; z < 41; z++) for (let y = 2; y < 42; y++) for (let x = 3; x < 43; x++) dense2[x + res2[0] * (y + res2[1] * z)] = 0.5;
    expectSameAtlas(vdbBrickAtlas(tiled, { resolution: res2 }), pathtracerBuildBrickAtlas(res2, dense2));
    // Background 0.25 (inactive voxels read it, inside the bbox): the dense field holds 0.25 there.
    const sparse = new Float32Array(16 * 16 * 16).fill(0.25);
    sparse[(3 * 16 + 4) * 16 + 5] = 1;
    sparse[(12 * 16 + 11) * 16 + 10] = 2;
    const bg = vdbBuildFromDense(sparse, [16, 16, 16], { background: 0.25 });
    const res3: [number, number, number] = [16, 16, 16];
    const dense3 = new Float32Array(16 * 16 * 16);
    for (let z = 5; z <= 10; z++) for (let y = 4; y <= 11; y++) for (let x = 3; x <= 12; x++) dense3[x + 16 * (y + 16 * z)] = 0.25;
    dense3[3 + 16 * (4 + 16 * 5)] = 1;
    dense3[12 + 16 * (11 + 16 * 10)] = 2;
    expectSameAtlas(vdbBrickAtlas(bg, { resolution: res3 }), pathtracerBuildBrickAtlas(res3, dense3));
  });

  it("checks its options", () => {
    const res: [number, number, number] = [8, 8, 8];
    const image = vdbBuildFromDense(new Float32Array(512).fill(1), res, { origin: [-2, 0, 0] });
    expect(() => vdbBrickAtlas(image)).toThrow(/vdbBrickAtlas: align 'pathtracer' needs the grid's bbox/);
    expect(() => vdbBrickAtlas(vdbBuildFromDense(new Float32Array(512).fill(1), res), { resolution: [0, 8, 8] as never })).toThrow(/vdbBrickAtlas: resolution/);
  });
});
