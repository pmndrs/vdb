import { expect, test } from "@playwright/test";

// EX1f-b: GPU parity of the majorant profile's opt-in helpers (vdbMajorantInitWorld, vdbMajorantInitGlobal,
// vdbDeltaTrack, vdbRatioTrack) against the public CPU twins of @pmndrs/vdb/tools. The page compares and publishes
// per-row counts; see examples/src/harness/p1-track.ts for the method and the tolerances.
const PAGE_URL = "/src/harness/p1-track.html";
const PROBE = "/fixtures/primitives/sphere_fog_float.nvdb";

interface Row {
  total: number;
  failed: number;
  maxDelta: number;
}
interface P1Track {
  done: boolean;
  error?: string;
  adapter?: string;
  missing?: string[];
  modules: { id: string; bytes: number; compileErrors: string[] }[];
  rows: Record<string, Row>;
  failures: string[];
  info: Record<string, unknown>;
  validationError?: string;
}

/** Walk rows: every ray must agree. */
const WALKS = ["walk-index", "walk-world", "walk-global"];
/**
 * Track rows: a track agrees when every discrete outcome does (hit, truncated, segments, lookups, the random
 * generator's final state). A GPU's `log` and trilinear sample sit a few ulps from the twin's, so one accept test in
 * very many may flip; the gate is the share of agreeing tracks. `<row>-values` then holds `t`, the density and the
 * transmittance of the agreeing tracks, which must all be within tolerance.
 */
const TRACKS = ["delta", "ratio", "ratio-spectral", "delta-capped", "ratio-capped"].flatMap((t) => ["index", "world", "global"].map((i) => `${t}-${i}`));
const AGREE = 0.99;

async function load(page: import("@playwright/test").Page, query: string, consoleErrors: string[]): Promise<P1Track> {
  const probe = await page.request.get(PROBE);
  test.skip(!probe.ok(), `fixtures missing (${PROBE} -> ${probe.status()})`);
  page.on("console", (msg) => {
    if (msg.type() === "error") consoleErrors.push(msg.text());
  });
  await page.goto(`${PAGE_URL}${query}`);
  await page.waitForFunction(() => (window as { __P1_TRACK__?: { done: boolean } }).__P1_TRACK__?.done === true, undefined, { timeout: 540_000 });
  return (await page.evaluate(() => (window as { __P1_TRACK__?: unknown }).__P1_TRACK__)) as P1Track;
}

const share = (r: Row | undefined): number => (r && r.total > 0 ? (r.total - r.failed) / r.total : 0);

// Fail-before: each WGSL mutation must break the rows of the helper it changes. A track row: over a tenth of the tracks
// diverge (rays that never meet a tentative collision agree whatever the tracker does), where the gate allows 1 %.
const MUTATIONS: Record<string, { tracks?: string[]; values?: string[]; walks?: string[] }> = {
  "wgsl-track-accept": { tracks: ["delta-index", "delta-world", "delta-global"] },
  "wgsl-track-distance": { tracks: ["delta-index", "ratio-index", "ratio-spectral-world"] },
  "wgsl-track-weight": { values: ["ratio-spectral-index-values", "ratio-spectral-world-values"] },
  "wgsl-track-roulette": { values: ["ratio-spectral-index-values", "ratio-spectral-world-values"] },
  "wgsl-track-cap": { tracks: ["delta-capped-index", "ratio-capped-index", "ratio-capped-world"] },
  "wgsl-world-dir": { walks: ["walk-world"], tracks: ["delta-world", "ratio-world"] },
  "wgsl-global-init": { walks: ["walk-global"], tracks: ["delta-global", "ratio-global"] },
};

test.describe("P1 tracking helpers fail-before", () => {
  for (const [mutate, rows] of Object.entries(MUTATIONS)) {
    test(`${mutate} fails ${[...(rows.walks ?? []), ...(rows.tracks ?? []), ...(rows.values ?? [])].join(", ")}`, async ({ page }) => {
      test.setTimeout(600_000);
      const r = await load(page, `?mutate=${mutate}`, []);
      const detail = JSON.stringify({ error: r.error, rows: r.rows }, null, 2);
      expect(r.error, detail).toBeUndefined();
      for (const row of rows.walks ?? []) expect(r.rows[row]?.failed ?? 0, `${mutate}: ${row} must fail\n${detail}`).toBeGreaterThan(0);
      for (const row of rows.tracks ?? []) expect(share(r.rows[row]), `${mutate}: ${row} must fail\n${detail}`).toBeLessThan(0.9);
      for (const row of rows.values ?? []) expect(r.rows[row]?.failed ?? 0, `${mutate}: ${row} must fail\n${detail}`).toBeGreaterThan(0);
    });
  }
});

// P1.16: the same comparison with the lean module's lower-node accessor caches (the values do not change, so the
// tracks must agree as with the default leaf cache).
for (const cache of ["leaf", "lower", "lowerLeaf"]) test(`P1 tracking helpers${cache === "leaf" ? "" : ` (lean cache '${cache}')`}: world and global inits, delta and ratio tracking vs the tools' twins`, async ({ page }) => {
  test.setTimeout(600_000);
  const consoleErrors: string[] = [];
  const r = await load(page, cache === "leaf" ? "" : `?cache=${cache}`, consoleErrors);
  expect(r.info.cache, JSON.stringify(r.info)).toBe(cache);
  const detail = JSON.stringify({ error: r.error, missing: r.missing, validationError: r.validationError, consoleErrors, failures: r.failures.slice(0, 20), info: r.info, rows: r.rows }, null, 2);

  expect(r.error, detail).toBeUndefined();
  expect(r.missing, detail).toBeUndefined();
  expect(r.validationError, detail).toBeUndefined();
  expect(r.modules.map((m) => m.id), detail).toEqual(["brick/zero/lean", "brick+minima/zero", "global/background", "nodeMax/zero"]);
  expect(r.modules.flatMap((m) => m.compileErrors), detail).toEqual([]);
  console.log(`adapter: ${r.adapter}`);
  console.log(
    Object.entries(r.rows)
      .map(([k, s]) => `${k}: ${s.total - s.failed}/${s.total} max ${s.maxDelta.toExponential(2)}`)
      .join("\n"),
  );
  for (const row of WALKS) {
    expect(r.rows[row]?.total ?? 0, `${row} ran\n${detail}`).toBeGreaterThan(50);
    expect(r.rows[row]!.failed, `${row}\n${detail}`).toBe(0);
  }
  for (const row of TRACKS) {
    expect(r.rows[row]?.total ?? 0, `${row} ran\n${detail}`).toBeGreaterThan(15);
    expect(share(r.rows[row]), `${row}: share of tracks that agree\n${detail}`).toBeGreaterThanOrEqual(AGREE);
    expect(r.rows[`${row}-values`]?.total ?? 0, `${row}-values ran\n${detail}`).toBeGreaterThan(15);
    expect(r.rows[`${row}-values`]!.failed, `${row}-values\n${detail}`).toBe(0);
  }
  // A dead grid id walks nothing, collides with nothing and lets everything through, without a draw.
  for (const row of ["walk-dead-index", "delta-dead-index", "ratio-dead-index"]) {
    if (row === "walk-dead-index") continue; // counted in walk-index
    expect(r.rows[row]?.failed, `${row}\n${detail}`).toBe(0);
    expect(r.rows[`${row}-values`]?.failed, `${row}-values\n${detail}`).toBe(0);
  }
  expect(consoleErrors, detail).toEqual([]);
});
