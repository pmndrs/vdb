import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { expect, test, type Page } from "@playwright/test";
// @ts-expect-error -- plain .mjs helpers shared with scripts/k3/compare.mjs (no type declarations)
import { encodePng } from "../scripts/k3/png.mjs";

// K3.7 (R1 §6 Step 7): level-set surfaces traced on the sparse pool (VDBLevelSetMaterial) and point grids
// (VDBPoints), examples/src/harness/k3-levelset.ts. Gates without his captures: the GPU trace against the CPU
// twin (silhouette IoU >= 0.99, hit distance, normal angle), the sphere against its analytic normal, the
// points' drawn count and coverage, the colour attribute, determinism (in page and across loads).
// PNGs go to artifacts/k3/ours-step7/ (scripts/k3/compare-step7.mjs compares them with his Step 7 captures).
const PAGE_URL = "/src/harness/k3-levelset.html";
const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const OURS = path.join(repoRoot, "artifacts", "k3", "ours-step7");
const has = (rel: string) => existsSync(path.join(repoRoot, "fixtures", rel));

interface Stats {
  pixels: number;
  gpuHits: number;
  cpuHits: number;
  both: number;
  iou: number;
  hitMeanVoxels: number;
  hitMaxVoxels: number;
  normalMeanDeg: number;
  normalP99Deg: number;
  normalMaxDeg: number;
  normalInteriorMaxDeg: number;
  analytic?: { meanDeg: number; maxDeg: number; radiusSpreadVoxels: number };
  twinMs: number;
  avgSamples: number;
}

interface Result {
  done: boolean;
  error?: string;
  adapter?: string;
  width?: number;
  height?: number;
  rgba?: string;
  inPageIdentical?: boolean;
  nonBackground?: number;
  twin?: Stats;
  points?: { count: number; totalCount: number; covered: number; centresCovered: number; centresTotal: number; stray: number; drawn?: number };
  colors?: { checked: number; bad: number; firstBad?: unknown };
  timing?: { medianMs: number };
  warnings: string[];
  uncaptured: string[];
  [k: string]: unknown;
}

async function run(page: Page, query: string, timeout = 400_000): Promise<Result> {
  await page.goto(`${PAGE_URL}${query}`);
  await page.waitForFunction(() => (window as { __VDB_K3_LEVELSET__?: { done: boolean } }).__VDB_K3_LEVELSET__?.done === true, undefined, {
    timeout,
  });
  return (await page.evaluate(() => (window as { __VDB_K3_LEVELSET__?: unknown }).__VDB_K3_LEVELSET__)) as Result;
}

const detailOf = (r: Result) => JSON.stringify({ ...r, rgba: r.rgba ? `${r.rgba.length} b64 chars` : undefined }, null, 2);

function save(name: string, r: Result): Buffer {
  const png = Buffer.from(encodePng({ width: r.width!, height: r.height!, data: new Uint8Array(Buffer.from(r.rgba!, "base64")) }) as Uint8Array);
  mkdirSync(OURS, { recursive: true });
  writeFileSync(path.join(OURS, `${name}.png`), png);
  return png;
}

test("K3.7 level set: the GPU trace of the teapot matches the CPU twin (IoU, hits, normals) and is deterministic", async ({ page }) => {
  test.skip(!has("vdb-samples/utahteapot.vdb"), "fixtures/vdb-samples/utahteapot.vdb missing (pnpm fixtures:vdb-samples)");
  test.setTimeout(600_000);
  const first = await run(page, "?scene=teapot&twin=1");
  const detail = detailOf(first);
  expect(first.error, detail).toBeUndefined();
  expect(first.uncaptured, detail).toEqual([]);
  expect(first.inPageIdentical, detail).toBe(true);
  const t = first.twin!;
  // His camera and placement: the teapot covers ~6,000 px of the 384x216 frame.
  expect(t.gpuHits, detail).toBeGreaterThan(5_000);
  expect(t.iou, detail).toBeGreaterThanOrEqual(0.99);
  // GPU f32 vs the f32 twin on the same pixel rays: the same walk, so the roots agree to the noise of the sample
  // positions (SwiftShader and Apple M5 Pro: IoU 1, max 0.002 voxels, normals within 0.004 degrees). Without the
  // bisection the hits move 0.016 voxels; rays from interpolated box positions (his positionViewDirection) 4 voxels.
  expect(t.hitMaxVoxels, detail).toBeLessThan(0.01);
  expect(t.normalP99Deg, detail).toBeLessThan(0.01);
  expect(t.normalInteriorMaxDeg, detail).toBeLessThan(0.1);

  const second = await run(page, "?scene=teapot");
  expect(second.error).toBeUndefined();
  const a = save("k3-levelset-teapot-run1", first);
  const b = save("k3-levelset-teapot-run2", second);
  expect(a.equals(b), "two page loads render byte-identical images").toBe(true);
  console.log(
    `[k3-levelset] ${first.adapter}: teapot IoU ${t.iou.toFixed(5)} (${t.gpuHits} GPU / ${t.cpuHits} CPU px), hit max ${t.hitMaxVoxels.toExponential(2)} voxels, normal mean ${t.normalMeanDeg.toFixed(3)}° p99 ${t.normalP99Deg.toFixed(3)}° max ${t.normalMaxDeg.toFixed(2)}° (interior ${t.normalInteriorMaxDeg.toFixed(2)}°), twin ${t.avgSamples.toFixed(1)} samples/px`,
  );
});

test("K3.7 level set: the sphere's traced normals match the analytic normal; its hits lie on one radius", async ({ page }) => {
  test.skip(!has("vdb-samples/sphere.vdb"), "fixtures/vdb-samples/sphere.vdb missing (pnpm fixtures:vdb-samples)");
  test.setTimeout(300_000);
  const r = await run(page, "?scene=sphere&twin=1");
  const detail = detailOf(r);
  expect(r.error, detail).toBeUndefined();
  expect(r.uncaptured, detail).toEqual([]);
  const t = r.twin!;
  expect(t.gpuHits, detail).toBeGreaterThan(10_000);
  expect(t.iou, detail).toBeGreaterThanOrEqual(0.99);
  expect(t.normalP99Deg, detail).toBeLessThan(0.1);
  // A sampled level set of radius ~59 voxels: the zero crossings sit on one sphere and the normals point away from
  // its centre (SwiftShader: spread 0.004 voxels, normals within 0.013 degrees).
  expect(t.analytic!.meanDeg, detail).toBeLessThan(0.1);
  expect(t.analytic!.maxDeg, detail).toBeLessThan(1);
  expect(t.analytic!.radiusSpreadVoxels, detail).toBeLessThan(0.1);
  save("k3-levelset-sphere", r);
  console.log(`[k3-levelset] sphere: analytic normal mean ${t.analytic!.meanDeg.toFixed(3)}° max ${t.analytic!.maxDeg.toFixed(3)}°, radius spread ${t.analytic!.radiusSpreadVoxels.toFixed(3)} voxels; twin IoU ${t.iou.toFixed(5)}`);
});

test("K3.7 level set: under a rotated, non-uniformly scaled instance the normals follow W^T (twin and analytic)", async ({ page }) => {
  test.skip(!has("vdb-samples/sphere.vdb"), "fixtures/vdb-samples/sphere.vdb missing (pnpm fixtures:vdb-samples)");
  test.setTimeout(300_000);
  const r = await run(page, "?scene=sphere&twin=1&aniso=1&w=192&h=108");
  const detail = detailOf(r);
  expect(r.error, detail).toBeUndefined();
  expect(r.uncaptured, detail).toEqual([]);
  const t = r.twin!;
  expect(t.gpuHits, detail).toBeGreaterThan(2_000);
  expect(t.iou, detail).toBeGreaterThanOrEqual(0.99);
  expect(t.normalP99Deg, detail).toBeLessThan(0.1);
  expect(t.analytic!.meanDeg, detail).toBeLessThan(0.1);
  expect(t.analytic!.maxDeg, detail).toBeLessThan(1);
  console.log(`[k3-levelset] sphere, anisotropic instance: analytic W^T normal mean ${t.analytic!.meanDeg.toFixed(3)}° max ${t.analytic!.maxDeg.toFixed(3)}°; twin IoU ${t.iou.toFixed(5)}`);
});

// G13c-a: `normalStep: 0` is the exact gradient of the trilinear cell at the hit (`vdbLevelSetGradient` with h <= 0).
// GPU vs the CPU twin through three's material and through the core's raw pass. `K3_LS_MUTATE=wgsl-ls-cell` (the
// gradient spans two cells, a plausible normal) must fail both.
for (const backend of ["three", "core"] as const) {
  test(`G13c-a level set: normalStep 0 (the trilinear cell's exact gradient) matches the CPU twin (${backend})`, async ({ page }) => {
    test.skip(!has("vdb-samples/utahteapot.vdb"), "fixtures/vdb-samples/utahteapot.vdb missing (pnpm fixtures:vdb-samples)");
    test.setTimeout(600_000);
    const r = await run(page, `?scene=teapot&twin=1&normalStep=0${backend === "core" ? "&backend=core" : ""}${process.env.K3_LS_MUTATE ? `&mutate=${process.env.K3_LS_MUTATE}` : ""}`);
    const detail = detailOf(r);
    expect(r.error, detail).toBeUndefined();
    expect(r.uncaptured, detail).toEqual([]);
    const t = r.twin!;
    expect(t.gpuHits, detail).toBeGreaterThan(5_000);
    expect(t.iou, detail).toBeGreaterThanOrEqual(0.99);
    expect(t.hitMaxVoxels, detail).toBeLessThan(0.01);
    // Same bars as the central difference's (SwiftShader: mean 0.0000°, p99 0.0002°, max 0.00° on both paths). The
    // cell gradient jumps across cell faces, so a hit a few 1e-3 voxels off could land in the next cell: gate p99.
    expect(t.normalMeanDeg, detail).toBeLessThan(0.01);
    expect(t.normalP99Deg, detail).toBeLessThan(0.01);
    console.log(
      `[k3-levelset] G13c-a normalStep 0 (${backend}): twin IoU ${t.iou.toFixed(5)}, normal mean ${t.normalMeanDeg.toFixed(4)}° p99 ${t.normalP99Deg.toFixed(4)}° max ${t.normalMaxDeg.toFixed(2)}°`,
    );
  });
}

// Fail-before runs: K3_LS_MUTATE=<name> appends `&mutate=<name>` to the G13a / K3.7b queries below (each must fail).
const MUTATE_QUERY = process.env.K3_LS_MUTATE ? `&mutate=${process.env.K3_LS_MUTATE}` : "";
// G13c bars (set from the SwiftShader runs recorded in docs/archive/handoffs/G13c-K3-7c-K3-9.md).
const G13C_TINT_MAX = 0.01;
const G13C_BEHIND_MEAN = 0.005;
const G13C_BEHIND_P99 = 0.03;
const G13C_SPARKLE_RMS = 0.5;
const G13C_SPARKLE_PEAK = 0.1;
const G13C_SPARKLE_DISPLAY = 1.1;

test("G13a physical material: transmission + clearcoat trace the same surface; the refraction starts at the hit", async ({ page }) => {
  test.skip(!has("vdb-samples/sphere.vdb"), "fixtures/vdb-samples/sphere.vdb missing (pnpm fixtures:vdb-samples)");
  test.setTimeout(600_000);
  const r = await run(page, `?scene=sphere&twin=1&material=physical&refraction=1&vsStandard=1${MUTATE_QUERY}`);
  const detail = detailOf(r);
  expect(r.error, detail).toBeUndefined();
  expect(r.uncaptured, detail).toEqual([]);
  const t = r.twin!;
  // The probe drawn by VDBLevelSetPhysicalMaterial (transmission 1, clearcoat 1): the same gates as the standard one.
  expect(t.gpuHits, detail).toBeGreaterThan(10_000);
  expect(t.iou, detail).toBeGreaterThanOrEqual(0.99);
  expect(t.hitMaxVoxels, detail).toBeLessThan(0.01);
  expect(t.normalP99Deg, detail).toBeLessThan(0.1);
  // Mask and depth: physical (transmission on, drawn in three's transparent pass) = standard, over a cutting plane.
  const v = r.vsStandard as { differing: number; maxDiff: number; planePixels: number };
  expect(v.planePixels, detail).toBeGreaterThan(1_000);
  // Only depth ties on the plane/surface intersection may differ (SwiftShader: 2 px): the physical material draws in
  // three's transparent pass, after the plane, so an equal depth keeps the later fragment. A depth from the box
  // (?mutate=physical-depth) differs on thousands.
  expect(v.differing, detail).toBeLessThanOrEqual(8);
  // The refracted backdrop uv vs refract() from the CPU twin's hit and normal (three's model starts at the box's
  // back face instead: tens of pixels off).
  const f = r.refraction as { pixels: number; meanPx: number; p99Px: number; maxPx: number };
  expect(f.pixels, detail).toBeGreaterThan(5_000);
  expect(f.p99Px, detail).toBeLessThan(0.5);
  expect(f.maxPx, detail).toBeLessThan(1.5);
  console.log(
    `[k3-levelset] G13a physical: twin IoU ${t.iou.toFixed(5)}, hit max ${t.hitMaxVoxels.toExponential(2)} voxels; vs standard ${v.differing} px differ (plane ${v.planePixels} px); refraction ${f.pixels} px mean ${f.meanPx.toFixed(3)} p99 ${f.p99Px.toFixed(3)} max ${f.maxPx.toFixed(3)} px`,
  );
});

for (const [mode, query] of [
  ["fp8", "quantize=fp8"],
  ["fpn", "quantize=fpn&tol=0.02"],
] as const) {
  test(`K3.7b level set: an ${mode} teapot traces as the CPU twin traces the same quantized image`, async ({ page }) => {
    test.skip(!has("vdb-samples/utahteapot.vdb"), "fixtures/vdb-samples/utahteapot.vdb missing (pnpm fixtures:vdb-samples)");
    test.setTimeout(600_000);
    const r = await run(page, `?scene=teapot&twin=1&${query}${MUTATE_QUERY}`);
    const detail = detailOf(r);
    expect(r.error, detail).toBeUndefined();
    expect(r.uncaptured, detail).toEqual([]);
    const q = r.quantized as { mode: string; imageBytes: number; floatImageBytes: number };
    expect(q.mode).toBe(mode);
    expect(q.imageBytes, detail).toBeLessThan(q.floatImageBytes);
    const t = r.twin!;
    expect(t.gpuHits, detail).toBeGreaterThan(5_000);
    expect(t.iou, detail).toBeGreaterThanOrEqual(0.99);
    expect(t.hitMaxVoxels, detail).toBeLessThan(0.01);
    expect(t.normalP99Deg, detail).toBeLessThan(0.01);
    console.log(
      `[k3-levelset] ${mode} teapot: ${(q.imageBytes / 1048576).toFixed(1)} MiB (float ${(q.floatImageBytes / 1048576).toFixed(1)} MiB), twin IoU ${t.iou.toFixed(5)}, hit max ${t.hitMaxVoxels.toExponential(2)} voxels, normal p99 ${t.normalP99Deg.toFixed(4)}°`,
    );
  });
}

test("K3.7b level set: a directional light's shadow map traces the surface (orthographic rays) onto a ground plane", async ({ page }) => {
  test.skip(!has("vdb-samples/sphere.vdb"), "fixtures/vdb-samples/sphere.vdb missing (pnpm fixtures:vdb-samples)");
  test.setTimeout(600_000);
  const r = await run(page, `?scene=sphere&shadow=1${MUTATE_QUERY}`);
  const detail = detailOf(r);
  expect(r.error, detail).toBeUndefined();
  expect(r.uncaptured, detail).toEqual([]);
  save(`k3-levelset-shadow${process.env.K3_LS_MUTATE ? `-${process.env.K3_LS_MUTATE}` : ""}`, r);
  const s = r.shadow as { planePixels: number; gpuShadow: number; cpuShadow: number; iou: number; mismatched: number; offEdge: number };
  expect(s.cpuShadow, detail).toBeGreaterThan(1_500);
  expect(s.iou, detail).toBeGreaterThanOrEqual(0.97);
  // Every disagreement sits on the CPU shadow's edge (map texels and pixel centres straddle it).
  expect(s.offEdge, detail).toBe(0);
  console.log(`[k3-levelset] shadow map: ${s.gpuShadow} GPU / ${s.cpuShadow} CPU shadow px of ${s.planePixels}, IoU ${s.iou.toFixed(4)}, ${s.mismatched} mismatched (${s.offEdge} off the edge)`);
});

test("G13c glass shadow: with shadowMap.transmitted a glass level set casts its transmission tint, not black", async ({ page }) => {
  test.skip(!has("vdb-samples/sphere.vdb"), "fixtures/vdb-samples/sphere.vdb missing (pnpm fixtures:vdb-samples)");
  test.setTimeout(600_000);
  const r = await run(page, `?scene=sphere&shadow=1&glass=1${MUTATE_QUERY}`);
  const detail = detailOf(r);
  expect(r.error, detail).toBeUndefined();
  expect(r.uncaptured, detail).toEqual([]);
  save(`g13c-glass-shadow${process.env.K3_LS_MUTATE ? `-${process.env.K3_LS_MUTATE}` : ""}`, r);
  const s = r.shadow as { cpuShadow: number; iou: number; offEdge: number };
  const t = r.shadowTint as { expected: number[]; pixels: number; meanRatio: number[]; maxAbsError: number; litPixels: number; litMaxAbsError: number };
  // The shadow's shape is the opaque one's (the depth map is the same); its colour is the tint.
  expect(s.iou, detail).toBeGreaterThanOrEqual(0.97);
  expect(t.pixels, detail).toBeGreaterThan(1_000);
  expect(t.litPixels, detail).toBeGreaterThan(1_000);
  expect(t.maxAbsError, detail).toBeLessThan(G13C_TINT_MAX);
  expect(t.litMaxAbsError, detail).toBeLessThan(G13C_TINT_MAX);
  console.log(`[k3-levelset] G13c glass shadow: ${t.pixels} px, ratio ${t.meanRatio.map((v) => v.toFixed(4))} vs tint ${t.expected.map((v) => v.toFixed(4))}, max |err| ${t.maxAbsError.toFixed(4)}; lit ${t.litPixels} px max ${t.litMaxAbsError.toFixed(4)}`);
});

test("G13c glass behind glass: backdrop 'object' lets a glass level set see the glass drawn before it", async ({ page }) => {
  test.skip(!has("vdb-samples/sphere.vdb"), "fixtures/vdb-samples/sphere.vdb missing (pnpm fixtures:vdb-samples)");
  test.setTimeout(600_000);
  const r = await run(page, `?scene=sphere&glassBehind=1${MUTATE_QUERY}`);
  const detail = detailOf(r);
  expect(r.error, detail).toBeUndefined();
  expect(r.uncaptured, detail).toEqual([]);
  save(`g13c-glass-behind${process.env.K3_LS_MUTATE ? `-${process.env.K3_LS_MUTATE}` : ""}`, r);
  const g = r.glassBehind as { backdrop: string; pixels: number; meanRelError: number; p99RelError: number; maxRelError: number };
  expect(g.pixels, detail).toBeGreaterThan(500);
  expect(g.meanRelError, detail).toBeLessThan(G13C_BEHIND_MEAN);
  expect(g.p99RelError, detail).toBeLessThan(G13C_BEHIND_P99);
  console.log(`[k3-levelset] G13c glass behind glass (${g.backdrop}): ${g.pixels} px, |R - Rf*Rb|/(Rf*Rb) mean ${g.meanRelError.toFixed(4)}, p99 ${g.p99RelError.toFixed(4)}, max ${g.maxRelError.toFixed(4)}`);
});

test("G13c specular antialiasing: the clearcoat's 1x linear image is closer to a supersampled one, its extreme pixels gone", async ({ page }) => {
  test.skip(!has("vdb-samples/utahteapot.vdb"), "fixtures/vdb-samples/utahteapot.vdb missing (pnpm fixtures:vdb-samples)");
  test.setTimeout(900_000);
  // ~350 s on a CI runner: the default 400 s page wait timed out on slower runners (three tries pushed shard 4 past 90 min).
  const r = await run(page, `?scene=teapot&sparkle=4${MUTATE_QUERY}`, 850_000);
  const detail = detailOf(r);
  expect(r.error, detail).toBeUndefined();
  expect(r.uncaptured, detail).toEqual([]);
  save(`g13c-sparkle${process.env.K3_LS_MUTATE ? `-${process.env.K3_LS_MUTATE}` : ""}`, r);
  const k = r.sparkle as { pixels: number; flickerOn: number; flickerOff: number; fireflyOn: number; fireflyOff: number; maxFlickerOn: number; maxFlickerOff: number; rmsOn: number; rmsOff: number; dotsOn: number; dotsOff: number; dotsRef: number };
  console.log(
    `[k3-levelset] G13c sparkle: ${k.pixels} px, flicker (display-luminance std over 8 sub-pixel offsets) mean ${k.flickerOn.toFixed(4)} (AA) / ${k.flickerOff.toFixed(4)} (none), > 0.1 ${k.fireflyOn} / ${k.fireflyOff}, max linear std ${k.maxFlickerOn.toFixed(3)} / ${k.maxFlickerOff.toFixed(3)}; RMS vs 4x4 SS ${k.rmsOn.toFixed(4)} / ${k.rmsOff.toFixed(4)}; isolated bright pixels ${k.dotsOn} / ${k.dotsOff} (SS ${k.dotsRef})`,
  );
  expect(k.pixels, detail).toBeGreaterThan(2_000);
  // Linear colour: closer to the pixel integral, and no pixel centre catching the near-mirror lobe's peak.
  expect(k.rmsOn, detail).toBeLessThan(G13C_SPARKLE_RMS * k.rmsOff);
  expect(k.maxFlickerOn, detail).toBeLessThan(G13C_SPARKLE_PEAK * k.maxFlickerOff);
  // Tone-mapped: no worse (it barely moves: the residual bright pixels are the supersampled frame's too).
  expect(k.flickerOn, detail).toBeLessThan(G13C_SPARKLE_DISPLAY * k.flickerOff);
  expect(k.dotsOn, detail).toBeLessThanOrEqual(k.dotsOff + 2);
});

// G13c-a: the lid-sparkle A/B of candidate arms (`K3_LS_SPARKLE_ARMS=base,aa,h0,h2_aa,…`; tokens joined by `_`). Writes
// artifacts/k3/g13c-a/arms.json and the arms' ACES frames; no gate (an exploration run, see docs/archive/handoffs/G13c-a.md).
test("G13c-a sparkle arms: lid-sparkle numbers of candidate normals and roughness terms (exploration)", async ({ page }) => {
  test.skip(!process.env.K3_LS_SPARKLE_ARMS, "set K3_LS_SPARKLE_ARMS=<arm,arm,...> to run the exploration");
  test.skip(!has("vdb-samples/utahteapot.vdb"), "fixtures/vdb-samples/utahteapot.vdb missing (pnpm fixtures:vdb-samples)");
  test.setTimeout(14_400_000);
  const extra = process.env.K3_LS_SPARKLE_QUERY ?? "";
  // An environment (`&sparkleEnv=`) makes each SwiftShader frame much slower: allow hours.
  const r = await run(page, `?scene=teapot&sparkle=4&sparkleArms=${process.env.K3_LS_SPARKLE_ARMS}&sparkleImages=1${extra}${MUTATE_QUERY}`, 14_000_000);
  const detail = detailOf({ ...r, sparkleImages: undefined });
  expect(r.error, detail).toBeUndefined();
  expect(r.uncaptured, detail).toEqual([]);
  const out = path.join(repoRoot, "artifacts", "k3", "g13c-a", process.env.K3_LS_SPARKLE_OUT ?? "run");
  mkdirSync(out, { recursive: true });
  writeFileSync(path.join(out, "arms.json"), JSON.stringify({ query: extra, adapter: r.adapter, ...(r.sparkleArms as object) }, null, 2));
  for (const [name, b64] of Object.entries((r.sparkleImages ?? {}) as Record<string, string>)) {
    writeFileSync(path.join(out, `${name}.png`), Buffer.from(encodePng({ width: r.width!, height: r.height!, data: new Uint8Array(Buffer.from(b64, "base64")) }) as Uint8Array));
  }
  const k = r.sparkleArms as { pixels: number; ref: { dotsReinhard: number; dotsAces: number }; arms: Record<string, number | string | Record<string, number>>[] };
  const f = (v: unknown, d = 4) => (typeof v === "number" ? v.toFixed(d) : String(v));
  const lines = k.arms.map((a) => {
    const own = a.own as Record<string, number> | undefined;
    return `${String(a.name).padEnd(14)} flickR ${f(a.flickerReinhard)} flickA ${f(a.flickerAces)} >0.1 R/A ${a.fireflyReinhard}/${a.fireflyAces} maxLin ${f(a.maxFlickerLinear, 2)} rmsLin ${f(a.rmsLinear)} rmsA ${f(a.rmsAces)} E ${f(a.energy, 3)} dots R/A/dark ${a.dotsReinhard}/${a.dotsAces}/${a.darkDotsAces} holes ${a.holes}/${a.holesFlicker}${own ? ` | own rmsLin ${f(own.rmsLinear)} rmsA ${f(own.rmsAces)} E ${f(own.energy, 3)} dots R/A/dark ${own.dotsReinhard}/${own.dotsAces}/${own.darkDotsAces}` : ""}`;
  });
  console.log(`[k3-levelset] G13c-a sparkle arms (${r.adapter}), ${k.pixels} px; SS ref dots R/A/dark ${k.ref.dotsReinhard}/${k.ref.dotsAces}/${(k.ref as { darkDotsAces?: number }).darkDotsAces}\n${lines.join("\n")}`);
});

// G13c-a1: demo 13's jittered rest accumulation (examples/src/demos/jitter-accumulator.ts), on the lid-sparkle scene.
// 16 frames on the 4×4 grid are the 4×4 supersampled frame (box-averaged) up to f16 rounding, and 4 frames on the 2×2
// grid the `x2` arm's frame. `K3_LS_MUTATE=jitter-shift` (the pattern a quarter pixel off) and `jitter-off` (every sample
// at the pixel centre) fail it.
const G13C_A1_RMS_LINEAR = 0.01;
const G13C_A1_RMS_ACES = 0.0005;
test("G13c-a1 jitter accumulation: 16 jittered frames are the 4x4 supersampled frame, 4 the 2x2 one", async ({ page }) => {
  test.skip(!has("vdb-samples/utahteapot.vdb"), "fixtures/vdb-samples/utahteapot.vdb missing (pnpm fixtures:vdb-samples)");
  test.setTimeout(1_800_000);
  const r = await run(page, `?scene=teapot&sparkle=4&sparkleArms=base,x2,j4,j16&sparkleOffsets=1${MUTATE_QUERY}`, 1_700_000);
  const detail = detailOf({ ...r, sparkleImages: undefined });
  expect(r.error, detail).toBeUndefined();
  expect(r.uncaptured, detail).toEqual([]);
  type Arm = { name: string; rmsLinear: number; rmsAces: number; energy: number; dotsAces: number; darkDotsAces: number };
  const k = r.sparkleArms as { pixels: number; ref: { dotsAces: number; darkDotsAces: number }; arms: Arm[] };
  const arm = (name: string) => k.arms.find((a) => a.name === name)!;
  const [base, x2, j4, j16] = ["base", "x2", "j4", "j16"].map(arm) as [Arm, Arm, Arm, Arm];
  const line = (a: Arm) => `${a.name} rmsLin ${a.rmsLinear.toFixed(4)} rmsA ${a.rmsAces.toFixed(5)} E ${a.energy.toFixed(4)} dots/dark ${a.dotsAces}/${a.darkDotsAces}`;
  console.log(`[k3-levelset] G13c-a1 jitter accumulation (${r.adapter}), ${k.pixels} px; ref dots/dark ${k.ref.dotsAces}/${k.ref.darkDotsAces}\n${[base, x2, j4, j16].map(line).join("\n")}`);
  expect(k.pixels, detail).toBeGreaterThan(2_000);
  // The converged mean is the supersampled frame: far below the plain frame's error, its specks the reference's.
  expect(j16.rmsLinear, detail).toBeLessThan(G13C_A1_RMS_LINEAR);
  expect(j16.rmsAces, detail).toBeLessThan(G13C_A1_RMS_ACES);
  expect(j16.darkDotsAces, detail).toBe(k.ref.darkDotsAces);
  expect(j16.dotsAces, detail).toBe(k.ref.dotsAces);
  expect(base.rmsAces, detail).toBeGreaterThan(20 * G13C_A1_RMS_ACES);
  // Four samples: the 2x2 resolve.
  expect(Math.abs(j4.rmsAces - x2.rmsAces), detail).toBeLessThan(G13C_A1_RMS_ACES);
  expect(j4.darkDotsAces, detail).toBe(x2.darkDotsAces);
});

// G13c-a1a (#54): demo 13's antialiasing in motion: `@pmndrs/upscaler` at ratio 1 with the traced hit's velocity
// (the library's `VDBLevelSetVelocityNode` since G13c-a1b; the upscaler's wiring is
// examples/src/demos/hit-velocity-upscaler.ts). The camera orbits the lid by 0.1 degrees per frame (2.5x the demo's
// sway) and the 16th frame, at the still pose, is compared with the 4x4 supersampled frame of that pose: with the hit's
// velocity it is closer than the plain frame; with three's velocity (the proxy box's: what stock TRAA sees) the history
// lands on the wrong surface point and it is far worse. `K3_LS_MUTATE=velocity-proxy` (the `u` arm takes three's
// velocity) fails it. Metal (2026-11-30): base 0.0206, hit 0.0142, proxy 0.0494; dark specks 95 / 30 / 17 (ref 37).
// G13c-a1b: the same node feeds three's own TRAA (`t16_v_m10`; `t16_m10` is stock TRAA on three's velocity): the hit's
// velocity must not be worse there either.
test("G13c-a1a upscaler in motion: the hit's velocity keeps a moving frame closer to the supersampled one than the plain frame, the proxy's does not", async ({ page }) => {
  test.skip(!has("vdb-samples/utahteapot.vdb"), "fixtures/vdb-samples/utahteapot.vdb missing (pnpm fixtures:vdb-samples)");
  // 25 min on a CI runner (2026-12-08), over 28 min on a slower one (2026-12-11: two timeouts, shard past 90 min).
  test.setTimeout(3_000_000);
  const r = await run(page, `?scene=teapot&sparkle=4&sparkleArms=base,u16_m10,u16_p_m10,t16_m10,t16_v_m10&sparkleOffsets=1${MUTATE_QUERY}`, 2_900_000);
  const detail = detailOf({ ...r, sparkleImages: undefined });
  expect(r.error, detail).toBeUndefined();
  expect(r.uncaptured, detail).toEqual([]);
  type Arm = { name: string; rmsLinear: number; rmsAces: number; dotsAces: number; darkDotsAces: number };
  const k = r.sparkleArms as { pixels: number; ref: { dotsAces: number; darkDotsAces: number }; arms: Arm[] };
  const arm = (name: string) => k.arms.find((a) => a.name === name)!;
  const [base, hit, proxy] = ["base", "u16_m10", "u16_p_m10"].map(arm) as [Arm, Arm, Arm];
  const line = (a: Arm) => `${a.name} rmsLin ${a.rmsLinear.toFixed(4)} rmsA ${a.rmsAces.toFixed(5)} dots/dark ${a.dotsAces}/${a.darkDotsAces}`;
  const [traaStock, traaHit] = ["t16_m10", "t16_v_m10"].map(arm) as [Arm, Arm];
  console.log(`[k3-levelset] G13c-a1a upscaler in motion (${r.adapter}), ${k.pixels} px; ref dots/dark ${k.ref.dotsAces}/${k.ref.darkDotsAces}\n${[base, hit, proxy, traaStock, traaHit].map(line).join("\n")}`);
  expect(k.pixels, detail).toBeGreaterThan(2_000);
  expect(hit.rmsAces, detail).toBeLessThan(0.8 * base.rmsAces);
  expect(hit.darkDotsAces, detail).toBeLessThan(0.6 * base.darkDotsAces);
  expect(proxy.rmsAces, detail).toBeGreaterThan(2 * hit.rmsAces);
  // SwiftShader (2026-11-30): stock TRAA 0.0309, TRAA with the hit's velocity 0.0125.
  expect(traaHit.rmsAces, detail).toBeLessThan(0.6 * traaStock.rmsAces);
});

// G13c-a1b (D42 (3)): the library's `VDBLevelSetVelocityNode` in the renderer's MRT against its CPU twin, per pixel
// (`&velocity=1`: two level sets of the sphere, one of them moving, and a plain quad on three's own velocity). Frames:
// the first (zero), a camera move, an object move with the camera still, both, both under a sub-pixel jitter with the
// clean projection given to the node, a cut after `reset()` (zero). Fail-before: `K3_LS_MUTATE=velocity-proxy` (three's
// velocity for every material), `velocity-no-motion` (the grid's placement not tracked), `velocity-jitter` (the node
// not given the clean projection).
// SwiftShader (2026-11-30): at most 0.0014 px on the level sets and 0.0023 px on the mesh, over motions of 1 to 2.6 px.
const VELOCITY_MAX_PX = 0.01;
test("G13c-a1b hit velocity: the MRT velocity of traced level sets equals its CPU twin for a camera move, an object move, under jitter and after a reset", async ({ page }) => {
  test.skip(!has("vdb-samples/sphere.vdb"), "fixtures/vdb-samples/sphere.vdb missing (pnpm fixtures:vdb-samples)");
  test.setTimeout(900_000);
  const r = await run(page, `?scene=sphere&velocity=1&w=192&h=108${MUTATE_QUERY}`, 850_000);
  const detail = detailOf(r);
  expect(r.error, detail).toBeUndefined();
  expect(r.uncaptured, detail).toEqual([]);
  type Per = { still: number; moving: number; mesh: number };
  type Frame = { name: string; pixels: Per; maskMismatch: number; motionPx: Per; maxErrPx: number; meanErrPx: number; meshMaxErrPx: number };
  const frames = (r.velocity as { frames: Frame[] }).frames;
  const px = (p: Per) => `${p.still.toFixed(2)}/${p.moving.toFixed(2)}/${p.mesh.toFixed(2)}`;
  console.log(
    `[k3-levelset] G13c-a1b hit velocity (${r.adapter}); per frame: pixels still/moving/mesh, twin motion px, |GPU - twin| px max (mean), mesh max\n` +
      frames
        .map((f) => `${f.name}: ${f.pixels.still}/${f.pixels.moving}/${f.pixels.mesh}, ${px(f.motionPx)}, ${f.maxErrPx.toFixed(4)} (${f.meanErrPx.toFixed(5)}), ${f.meshMaxErrPx.toFixed(4)}; mask ${f.maskMismatch}`)
        .join("\n"),
  );
  const frame = (name: string) => frames.find((f) => f.name === name)!;
  for (const f of frames) {
    expect(f.pixels.still, `${f.name} ${detail}`).toBeGreaterThan(1_000);
    expect(f.pixels.moving, `${f.name} ${detail}`).toBeGreaterThan(200);
    expect(f.pixels.mesh, `${f.name} ${detail}`).toBeGreaterThan(100);
    expect(f.maskMismatch, `${f.name} ${detail}`).toBeLessThanOrEqual(2);
    expect(f.maxErrPx, `${f.name} ${detail}`).toBeLessThan(VELOCITY_MAX_PX);
    // three's own velocity on the plain mesh (not reset by the node's `reset()`: the cut frame is skipped).
    if (f.name !== "cut") expect(f.meshMaxErrPx, `${f.name} ${detail}`).toBeLessThan(VELOCITY_MAX_PX);
  }
  // The paths move enough for a wrong velocity to show: several pixels of camera motion, and the object's own.
  for (const name of ["first", "cut"]) for (const k of ["still", "moving"] as const) expect(frame(name).motionPx[k], detail).toBe(0);
  for (const name of ["camera", "both", "jitter"]) expect(frame(name).motionPx.still, detail).toBeGreaterThan(1);
  expect(frame("object").motionPx.still, detail).toBe(0);
  for (const name of ["object", "both", "jitter"]) expect(frame(name).motionPx.moving, detail).toBeGreaterThan(0.5);
});

test("K3.7b points: a .wvdb points grid streamed LOD by LOD into VDBPoints draws as the whole list at each count", async ({ page }) => {
  test.skip(!has("vdb-samples/sphere_points.vdb"), "fixtures/vdb-samples/sphere_points.vdb missing (pnpm fixtures:vdb-samples)");
  test.setTimeout(300_000);
  const r = await run(page, `?scene=points-wvdb${MUTATE_QUERY}`);
  const detail = detailOf(r);
  expect(r.error, detail).toBeUndefined();
  expect(r.uncaptured, detail).toEqual([]);
  const w = r.wvdb as { points: number; lods: number; events: number; drawn: number[]; identical: number; differing: number[] };
  expect(w.points, detail).toBe(9802);
  // LOD 0 (every 64th point), LODs 0-1 (every 8th), all: each drawn as it arrives.
  expect(w.drawn, detail).toContain(Math.ceil(9802 / 64));
  expect(w.drawn[w.drawn.length - 1], detail).toBe(9802);
  expect(w.identical, detail).toBe(w.events);
  save("k3-points-wvdb-stream", r);
  console.log(`[k3-levelset] points-wvdb: ${w.events} events, drawn ${w.drawn.join(" → ")}, ${w.identical}/${w.events} frames identical to the whole list`);
});

test("K3.7 points: sphere_points draws every point where it projects, nothing else; deterministic", async ({ page }) => {
  test.skip(!has("vdb-samples/sphere_points.vdb"), "fixtures/vdb-samples/sphere_points.vdb missing (pnpm fixtures:vdb-samples)");
  test.setTimeout(300_000);
  const r = await run(page, "?scene=points");
  const detail = detailOf(r);
  expect(r.error, detail).toBeUndefined();
  expect(r.uncaptured, detail).toEqual([]);
  expect(r.inPageIdentical, detail).toBe(true);
  const p = r.points!;
  expect(p.totalCount, detail).toBe(9802);
  expect(p.count, detail).toBe(9802);
  expect(p.drawn, detail).toBe(9802);
  expect(p.centresTotal, detail).toBeGreaterThan(9000);
  expect(p.centresCovered, detail).toBe(p.centresTotal);
  expect(p.stray, detail).toBe(0);
  const again = await run(page, "?scene=points");
  expect(save("k3-points-sphere-run1", r).equals(save("k3-points-sphere-run2", again))).toBe(true);
  console.log(`[k3-levelset] points: ${p.count} drawn, ${p.centresCovered}/${p.centresTotal} centres covered, ${p.covered} px covered, ${p.stray} stray`);
});

test("K3.7 points: the Cd colour attribute reaches each point's pixels", async ({ page }) => {
  test.setTimeout(120_000);
  const r = await run(page, "?scene=points-color");
  const detail = detailOf(r);
  expect(r.error, detail).toBeUndefined();
  expect(r.uncaptured, detail).toEqual([]);
  expect(r.colors!.checked, detail).toBe(64);
  expect(r.colors!.bad, detail).toBe(0);
});

// His Step 7 parity scenes (capture-reference.mjs `step7-*`): 1280x720, slow on SwiftShader. Opt in with
// K3_FRAME_PARITY=1; scripts/k3/compare-step7.mjs compares the PNGs with fixtures/k3-reference/75e7345/.
const PARITY_SCENES = [
  "step7-utah-teapot-surface-normals",
  "step7-venus-statue-surface-normals",
  "step7-sphere-points-isolated",
  "step7-utah-teapot-surface-asis",
  "step7-venus-statue-surface-asis",
  "step7-utah-teapot-mesh-asis",
  "step7-sphere-points-asis",
];
for (const scene of PARITY_SCENES) {
  test(`K3.7 parity render: ${scene}`, async ({ page }) => {
    test.skip(process.env.K3_FRAME_PARITY !== "1", "set K3_FRAME_PARITY=1");
    test.skip(scene.includes("venus") && !has("k3/venusstatue.vdb"), "fixtures/k3/venusstatue.vdb missing (copy src/docs/examples/public/assets/venusstatue.vdb from his clone)");
    test.skip(!scene.includes("venus") && !has(scene.includes("points") ? "vdb-samples/sphere_points.vdb" : "vdb-samples/utahteapot.vdb"), "fixture missing");
    test.setTimeout(1_200_000);
    const r = await run(page, `?scene=${scene}`);
    expect(r.error, detailOf(r)).toBeUndefined();
    expect(r.uncaptured).toEqual([]);
    expect(r.inPageIdentical).toBe(true);
    save(scene, r);
    writeFileSync(path.join(OURS, `${scene}.json`), JSON.stringify({ ...r, rgba: undefined }, null, 2));
  });
}
