#!/usr/bin/env node
// K6.R2: fetch NVIDIA FLIP's published LDR test images into fixtures/flip/ (TEST-ONLY, never committed): their reference
// and test renders and the magma LDR-FLIP error map their C++ tool gives (`src/tests/test.py`: mean 0.159693 at 67 ppd).
// They validate our port of LDR-FLIP (scripts/k6/flip.mjs) in packages/vdb/test/scripts/k6-flip.test.mjs, which skips
// without them. BSD 3-Clause, Copyright (c) 2020-2025 NVIDIA CORPORATION & AFFILIATES (THIRD_PARTY.md).
//
// Usage:
//   node scripts/fetch-flip-test-images.mjs          # → fixtures/flip/{reference,test,correct_ldrflip_cpp}.png (SHA-256 verified)
//   FLIP_BASE_URL=https://... node scripts/fetch-flip-test-images.mjs

import { rm } from "node:fs/promises";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { download, exists, verifyFile } from "./lib/download.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const DIR = path.join(ROOT, "fixtures", "flip");
const COMMIT = "d3ab02a4425eb167d8a4021b382a2bafc6e6c838";
const BASE = process.env.FLIP_BASE_URL ?? `https://raw.githubusercontent.com/NVlabs/flip/${COMMIT}`;
const FILES = [
  { name: "reference.png", from: "images/reference.png", bytes: 4006079, sha256: "2ef97595be5d17ea33bddb272afcf67b76842d91c625611c249e455072d4d653" },
  { name: "test.png", from: "images/test.png", bytes: 5512135, sha256: "554504b6c0183d66fb931a5f61b204ed805dfa81d3d5f28921cfcf38514243a3" },
  { name: "correct_ldrflip_cpp.png", from: "src/tests/correct_ldrflip_cpp.png", bytes: 5912985, sha256: "ab3cd035de828d571c455bb8a4cd235fa1258aa8f7bd418f92a88e56f85823a7" },
];

console.error(`NVIDIA FLIP test images (BSD 3-Clause, NVlabs/flip @ ${COMMIT.slice(0, 7)}) — test-only fixture`);
let failed = false;
for (const f of FILES) {
  const dest = path.join(DIR, f.name);
  if ((await exists(dest)) && (await verifyFile(dest, { expectedBytes: f.bytes, expectedSha256: f.sha256 })).ok) {
    console.error(`  ✓ already present, SHA-256 verified: ${path.relative(ROOT, dest)}`);
    continue;
  }
  await rm(dest, { force: true });
  const url = `${BASE}/${f.from}`;
  try {
    await download(url, dest);
  } catch (err) {
    console.error(`  ✗ download failed: ${err.message}`);
    console.error(`  Manual fallback: save ${url} as ${path.relative(ROOT, dest)} and re-run (the SHA-256 is checked).`);
    failed = true;
    continue;
  }
  const v = await verifyFile(dest, { expectedBytes: f.bytes, expectedSha256: f.sha256 });
  if (!v.ok) {
    await rm(dest, { force: true });
    console.error(`  ✗ ${f.name}: ${v.actualBytes} bytes, SHA-256 ${v.actualSha256} (expected ${f.bytes}, ${f.sha256}; file removed)`);
    failed = true;
    continue;
  }
  console.error(`  ✓ ${path.relative(ROOT, dest)} (SHA-256 ${f.sha256.slice(0, 12)}…)`);
}
process.exit(failed ? 1 : 0);
