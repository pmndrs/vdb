#!/usr/bin/env node
// G14b: bake the point data samples to `.wvdb` (points grids, the §3.5 LOD order) for demo 14's streamed source.
//
//   pnpm build && pnpm fixtures:points-wvdb [--max-points=<n>]
//
// Reads fixtures/vdb-samples/{sphere_points,waterfall_points}.vdb (whichever exist; both git-ignored) and writes
// fixtures/generated/<name>.wvdb with `vdbToWvdb` (his CLI defaults: 3 LODs, maxPoints 4,000,000, so the 9.5 M-point
// waterfall keeps every 3rd point). Local only: the samples are CC BY-SA 4.0 and the waterfall never ships.

import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";

import { readWvdbHeader, vdbToWvdb } from "../packages/vdb/dist/tools/index.js";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const SAMPLES = path.join(ROOT, "fixtures", "vdb-samples");
const OUT = path.join(ROOT, "fixtures", "generated");
const maxArg = process.argv.find((a) => a.startsWith("--max-points="));
const maxPoints = maxArg ? Number(maxArg.split("=")[1]) : undefined;

mkdirSync(OUT, { recursive: true });
let baked = 0;
for (const name of ["sphere_points", "waterfall_points"]) {
  const src = path.join(SAMPLES, `${name}.vdb`);
  if (!existsSync(src)) {
    console.error(`• ${name}.vdb missing, skipped`);
    continue;
  }
  const bytes = new Uint8Array(readFileSync(src));
  const { bytes: wvdb, header } = vdbToWvdb(bytes, { fileName: `${name}.vdb`, ...(maxPoints ? { maxPoints } : {}) });
  const out = path.join(OUT, `${name}.wvdb`);
  writeFileSync(out, wvdb);
  readWvdbHeader(wvdb); // fails loudly on a malformed file
  for (const g of header.grids) {
    if (g.type !== "points") continue;
    const lods = g.lods.map((l) => l.points).join(" + ");
    console.error(`✓ ${path.relative(ROOT, out)}: "${g.name}" ${g.count.toLocaleString()} of ${g.sourceCount.toLocaleString()} points (${lods}), ${(wvdb.length / 1048576).toFixed(2)} MiB`);
  }
  baked++;
}
if (baked === 0) {
  console.error("✗ no point samples in fixtures/vdb-samples (sphere_points.vdb, waterfall_points.vdb)");
  process.exitCode = 1;
}
