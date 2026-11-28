#!/usr/bin/env node
// K7.14b: fetch the two openvdb.org samples the native-parity `vec3` and `points` sections (and
// native-probes.test.ts) read: explosion.vdb (its vec3s grid `v`) and waterfall_points.vdb (149 MB).
// Source: openvdb.org's download links, pinned to an openvdb-website commit (scripts/lib/vdb-samples.mjs);
// sizes and SHA-256 are enforced, so the bytes are the ones the committed native-probe sidecars measure.
//
// Test-only: the assets are CC BY-SA 4.0 (openvdb.org sample-model collection); waterfall_points.vdb never
// ships on the examples site (examples/assets.manifest.json "excluded"). Not part of `pnpm fixtures`.
//
// Usage:
//   node scripts/fetch-parity-samples.mjs      # → fixtures/vdb-samples/{explosion,waterfall_points}.vdb

import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { download, verifyFile } from "./lib/download.mjs";
import { VDB_PARITY_SAMPLES, VDB_PARITY_SAMPLES_BASE, VDB_PARITY_SAMPLES_COMMIT } from "./lib/vdb-samples.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const FIXTURES = path.join(ROOT, "fixtures", "vdb-samples");

console.error("Native-parity samples (openvdb.org download links; assets CC BY-SA 4.0, test-only)");
console.error(`  pinned openvdb-website commit: ${VDB_PARITY_SAMPLES_COMMIT}`);

let failures = 0;
for (const [name, expected] of Object.entries(VDB_PARITY_SAMPLES)) {
  const dest = path.join(FIXTURES, name);
  try {
    await download(`${VDB_PARITY_SAMPLES_BASE}/${name}`, dest, { expectedBytes: expected.bytes, expectedSha256: expected.sha256 });
    const verified = await verifyFile(dest, { expectedBytes: expected.bytes, expectedSha256: expected.sha256 });
    if (!verified.ok) throw new Error(`post-download integrity check failed for ${name}`);
    console.error(`    sha256 ${verified.actualSha256}`);
  } catch (err) {
    failures++;
    console.error(`  ✗ failed to fetch ${name}: ${err.message}`);
  }
}

if (failures > 0) {
  console.error(
    [
      "",
      "  Manual fallback: download the file(s) from https://www.openvdb.org/download/ (or",
      `    ${VDB_PARITY_SAMPLES_BASE}/<name>.vdb)`,
      `  and save under ${path.relative(ROOT, FIXTURES)}/.`,
    ].join("\n"),
  );
  process.exit(1);
}

console.error(`  ✓ done — ${Object.keys(VDB_PARITY_SAMPLES).length} verified file(s) in fixtures/vdb-samples/`);
