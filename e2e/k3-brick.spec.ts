import { expect, test, type Page } from "@playwright/test";

// K3.2f: the core sparse source's brick cache (examples/src/harness/k3-brick.ts) on raw WebGPU. Per format ('f32',
// 'f16') and LOD strategy, a cached source and a tree source over the same four volumes (the CC0 cloud, a blob at a
// negative origin, its Fp8 and FpN quantizations) run N fixed-seed density samples after the cache is warm:
// f32 bit-identical to the tree, f16 within vdbBrickHalfBound (and the twin's weight term), every resident brick equal
// to the fill twin (f32 within 1 ulp; f16 bits, a small share at 1 ulp, none further), most level-0 samples hitting a
// brick. A 48-brick cache fed two halves in turn evicts and refills and stays identical; a `pool.replace` drops the
// changed image's bricks. Each WGSL mutation must fail. Committed and synthetic grids only: no fixtures, no skips.
const PAGE_URL = "/src/harness/k3-brick.html";

interface Counters {
  resident: number;
  evictions: number;
  misses: number;
  overflow: number;
  fills: number;
  dropped: number;
  capacity: number;
}

interface Case {
  name: string;
  mode: "f32" | "f16";
  lod: string;
  samples: number;
  hits: number;
  mismatches: number;
  over: number;
  maxRatio: number;
  twinOver: number;
  twinMaxRatio: number;
  atlas: { bricks: number; texels: number; off1: number; offMore: number };
  warmRounds: number;
  counters: Counters;
}

interface KernelCase {
  mode: string;
  kernels: string;
  stats: boolean;
  want: { gather: number; grid: number; union: number; policy: number };
  counters: Counters & { marked: number; kernelMarks: Record<string, unknown> | null };
  gridHits: number;
  gridTreeSamples: number;
  pass: boolean;
  why: string[];
}

interface Result {
  done: boolean;
  error?: string;
  adapter?: string;
  cases: Case[];
  kernels?: KernelCase[];
  eviction?: { mode: string; rounds: { half: number; mismatches: number; over: number; hits: number; counters: Counters }[] }[];
  imageChange?: { mode: string; mismatches: number; over: number; hits: number; dropped: number }[];
  admission?: { mode: string; pages: Record<number, number>; capacity: number; denied: number; windows: number; bad: number; deniedOffTree: number; deniedSamples: number; hits: number; counters: { admission: Record<string, unknown> }; pass: boolean; why: string[] }[];
  warnings: string[];
  uncaptured: string[];
}

async function run(page: Page, query: string, timeout = 900_000): Promise<Result> {
  await page.goto(`${PAGE_URL}${query}`);
  await page.waitForFunction(() => (window as { __VDB_K3_BRICK__?: { done: boolean } }).__VDB_K3_BRICK__?.done === true, undefined, { timeout });
  return (await page.evaluate(() => (window as { __VDB_K3_BRICK__?: unknown }).__VDB_K3_BRICK__)) as Result;
}

/** The probe's gates on one case. */
function passes(c: Case): boolean {
  const atlasOk = c.atlas.offMore === 0 && (c.mode === "f32" || c.atlas.off1 <= 0.002 * c.atlas.texels);
  return c.mismatches === 0 && c.over === 0 && c.twinOver === 0 && atlasOk;
}

test.describe.configure({ mode: "serial", timeout: 1_000_000 });

test("K3.2f brick cache: f32 = tree bit for bit, f16 within its bound, atlas = fill twin, eviction and image change", async ({ page }) => {
  const r = await run(page, "");
  const detail = JSON.stringify(r, null, 2);
  expect(r.error, detail).toBeUndefined();
  expect(r.uncaptured, detail).toEqual([]);
  expect(r.warnings, detail).toEqual([]);
  console.log(
    `k3-brick (${r.adapter}):\n  ` +
      r.cases
        .map((c) => `${c.name}: hits ${c.hits}/${c.samples}, mismatches ${c.mismatches}, over ${c.over} (max ratio ${c.maxRatio.toFixed(4)}), twin over ${c.twinOver} (max ${c.twinMaxRatio.toFixed(4)}), atlas ${c.atlas.bricks} bricks off1 ${c.atlas.off1} offMore ${c.atlas.offMore}, warm ${c.warmRounds}, resident ${c.counters.resident}, MiB ${(c.counters.capacity * 729 * (c.mode === "f32" ? 4 : 2) / 2 ** 20).toFixed(2)}`)
        .join("\n  ") +
      `\n  eviction: ${JSON.stringify(r.eviction?.map((e) => ({ mode: e.mode, rounds: e.rounds.map((x) => ({ half: x.half, mismatches: x.mismatches, over: x.over, hits: x.hits, evictions: x.counters.evictions, resident: x.counters.resident, overflow: x.counters.overflow })) })))}` +
      `\n  image change: ${JSON.stringify(r.imageChange)}`,
  );
  expect(r.cases.map((c) => `${c.mode} ${c.lod}`), detail).toEqual(["f32 none", "f32 coarse-pyramid", "f32 node-average", "f16 none", "f16 coarse-pyramid", "f16 node-average"]);
  for (const c of r.cases) {
    expect(passes(c), `${c.name}\n${detail}`).toBe(true);
    // The probe exercised the cache: most samples read level 0 from a brick, no miss left, bricks checked.
    expect(c.hits, `${c.name} hits\n${detail}`).toBeGreaterThan(0.5 * c.samples);
    expect(c.counters.misses, `${c.name} misses\n${detail}`).toBe(0);
    expect(c.atlas.bricks, `${c.name} atlas\n${detail}`).toBeGreaterThan(50);
  }
  for (const e of r.eviction!) {
    expect(e.rounds.length, detail).toBe(3);
    for (const round of e.rounds) {
      expect(round.mismatches + round.over, `eviction ${e.mode}\n${detail}`).toBe(0);
      expect(round.hits, `eviction ${e.mode} hits\n${detail}`).toBeGreaterThan(0);
    }
    // The second half evicted the first's bricks, the third round refilled them.
    expect(e.rounds[1]!.counters.evictions, detail).toBeGreaterThan(0);
    expect(e.rounds[2]!.counters.evictions, detail).toBeGreaterThan(e.rounds[1]!.counters.evictions);
    expect(e.rounds.every((x) => x.counters.resident <= 48), detail).toBe(true);
  }
  for (const c of r.imageChange!) {
    expect(c.mismatches + c.over, `image change ${c.mode}\n${detail}`).toBe(0);
    expect(c.dropped, detail).toBeGreaterThan(0);
    expect(c.hits, detail).toBeGreaterThan(0);
  }
});

test("K3.2f-d constant pages: f32 = tree bit for bit with constant pages out of the atlas, words = twin", async ({ page }) => {
  const r = await run(page, "?constant=1&mode=f32");
  const detail = JSON.stringify({ error: r.error, uncaptured: r.uncaptured, cases: r.cases.map((c) => ({ name: c.name, hits: c.hits, mismatches: c.mismatches, over: c.over, atlas: c.atlas, counters: c.counters })) }, null, 2);
  expect(r.error, detail).toBeUndefined();
  expect(r.uncaptured, detail).toEqual([]);
  console.log(
    `k3-brick constant (${r.adapter}):\n  ` +
      r.cases.map((c) => `${c.name}: hits ${c.hits}/${c.samples}, mismatches ${c.mismatches}, atlas ${c.atlas.bricks} bricks + ${(c.atlas as { constant?: number }).constant} constant pages, offMore ${c.atlas.offMore}, resident ${c.counters.resident}`).join("\n  "),
  );
  expect(r.cases.length, detail).toBe(3);
  for (const c of r.cases) {
    expect(passes(c), `${c.name}\n${detail}`).toBe(true);
    expect(c.hits, `${c.name} hits\n${detail}`).toBeGreaterThan(0.5 * c.samples);
    expect((c.atlas as { constant?: number }).constant, `${c.name} constant pages\n${detail}`).toBeGreaterThan(0);
  }
});

for (const mutate of ["wgsl-brick-constant-decode", "wgsl-brick-constant-test"]) {
  test(`K3.2f-d fail-before: mutation '${mutate}' fails the constant probe`, async ({ page }) => {
    const r = await run(page, `?constant=1&mutate=${mutate}&mode=f32&n=1024`);
    const detail = JSON.stringify({ error: r.error, cases: r.cases.map((c) => ({ name: c.name, hits: c.hits, mismatches: c.mismatches, atlas: c.atlas })) }, null, 2);
    expect(r.error, detail).toBeUndefined();
    expect(r.cases.some((c) => !passes(c)), detail).toBe(true);
  });
}

// Each mutation must fail the probe (the mode it touches; the others run both formats).
const MUTATIONS: [string, string][] = [
  ["wgsl-brick-apron", "f32"],
  ["wgsl-brick-slot", "f32"],
  ["wgsl-brick-page", "f32"],
  ["wgsl-brick-mark", "f32"],
  ["wgsl-brick-fill-f32", "f32"],
  ["wgsl-brick-fill-f16", "f16"],
  ["wgsl-brick-half", "f16"],
  ["wgsl-brick-centre", "f16"],
];
for (const [mutate, mode] of MUTATIONS) {
  test(`K3.2f fail-before: mutation '${mutate}' fails the probe`, async ({ page }) => {
    const r = await run(page, `?mutate=${mutate}&mode=${mode}&n=1024`);
    const detail = JSON.stringify({ error: r.error, cases: r.cases.map((c) => ({ name: c.name, hits: c.hits, mismatches: c.mismatches, over: c.over, twinOver: c.twinOver, atlas: c.atlas })) }, null, 2);
    expect(r.error, detail).toBeUndefined();
    expect(r.cases.length, detail).toBe(3);
    // A mark that never lands leaves the cache empty: no sample hits a brick (the gate above needs most to).
    expect(r.cases.some((c) => !passes(c) || c.hits === 0), detail).toBe(true);
  });
}

// K3.2f-e: which kernels read and mark the cache (brickKernels 'all' | 'gather-marks' | 'gather-only', with and without
// the per-kernel mark sections of brickMarkStats). A gather probe and a grid probe (the source's WGSL for each kernel)
// read two sample sets in one window: per-kernel marks = the twin's pages, residency = the policy's pages, values f32
// bit-identical to the tree, f16 within the bound, and the grid's samples off its brick path bit-identical to the tree.
test("K3.2f-e brick kernels: per-kernel marks = twin, residency follows brickKernels, values exact", async ({ page }) => {
  const r = await run(page, "?phase=kernels");
  const detail = JSON.stringify({ error: r.error, kernels: r.kernels }, null, 2);
  expect(r.error, detail).toBeUndefined();
  expect(r.uncaptured, detail).toEqual([]);
  console.log(
    `k3-brick kernels (${r.adapter}):\n  ` +
      r.kernels!.map((k) => `${k.mode} ${k.kernels}${k.stats ? " stats" : ""}: want ${JSON.stringify(k.want)}, marked ${k.counters.marked}, resident ${k.counters.resident}, grid hits ${k.gridHits}, grid tree ${k.gridTreeSamples}, ${k.pass ? "ok" : k.why.join("; ")}`).join("\n  "),
  );
  expect(r.kernels!.length, detail).toBe(12);
  for (const k of r.kernels!) expect(k.pass, `${k.mode} ${k.kernels} stats=${k.stats}: ${k.why.join("; ")}\n${detail}`).toBe(true);
  // The sets overlap but differ: the variants are told apart.
  const w = r.kernels![0]!.want;
  expect(w.union, detail).toBeGreaterThan(w.gather);
  expect(w.gather + w.grid, detail).toBeGreaterThan(w.union);
});

test("K3.2f-e fail-before: mutation 'wgsl-brick-section' (the grid marks the gather's section) fails the kernels probe", async ({ page }) => {
  const r = await run(page, "?phase=kernels&mode=f32&mutate=wgsl-brick-section");
  const detail = JSON.stringify({ error: r.error, kernels: r.kernels?.map((k) => ({ kernels: k.kernels, stats: k.stats, pass: k.pass, why: k.why })) }, null, 2);
  expect(r.error, detail).toBeUndefined();
  expect(r.kernels!.length, detail).toBe(6);
  expect(r.kernels!.filter((k) => k.stats).every((k) => !k.pass), detail).toBe(true);
});

// K3.2f-e1: per-volume admission. An atlas sized to every volume's lod-0 working set but the largest's: the largest is
// denied (header closed, it marks nothing), the others stay warm; every window exact (the denied volume's samples are
// the tree's bits in f32 AND f16), through its probe and second denial.
test("K3.2f-e1 brick admission: an overflowing volume reads the tree and marks nothing, the others keep the cache, values exact", async ({ page }) => {
  const r = await run(page, "?phase=admission");
  const detail = JSON.stringify({ error: r.error, admission: r.admission }, null, 2);
  expect(r.error, detail).toBeUndefined();
  expect(r.uncaptured, detail).toEqual([]);
  console.log(
    `k3-brick admission (${r.adapter}):\n  ` +
      r.admission!.map((a) => `${a.mode}: pages ${JSON.stringify(a.pages)}, capacity ${a.capacity}, denied v${a.denied}, windows ${a.windows}, bad ${a.bad}, denied samples ${a.deniedSamples} (off tree ${a.deniedOffTree}), hits ${a.hits}, ${JSON.stringify(a.counters.admission)}, ${a.pass ? "ok" : a.why.join("; ")}`).join("\n  "),
  );
  expect(r.admission!.length, detail).toBe(2);
  for (const a of r.admission!) expect(a.pass, `${a.mode}: ${a.why.join("; ")}\n${detail}`).toBe(true);
});

test("K3.2f-e1 fail-before: mutation 'wgsl-brick-header' (the sampler ignores a closed header) fails the admission probe", async ({ page }) => {
  const r = await run(page, "?phase=admission&mode=f32&mutate=wgsl-brick-header");
  const detail = JSON.stringify({ error: r.error, admission: r.admission?.map((a) => ({ pass: a.pass, why: a.why })) }, null, 2);
  expect(r.error, detail).toBeUndefined();
  expect(r.admission!.length, detail).toBe(1);
  expect(r.admission![0]!.pass, detail).toBe(false);
});
