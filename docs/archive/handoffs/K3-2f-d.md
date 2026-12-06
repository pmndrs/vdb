# K3.2f-d handoff: constant pages take no brick

Issue #22. Gate: K3.2f-a (TIMING-2026-12 §1) showed WDAS overflowing the atlas (213,444 pages, 17,152 f32 bricks
resident, ~586 MiB of f32 bricks in the working set).

## 1. Census (CPU, no GPU)

`node scripts/k3/brick-constant-census.mjs [smoke,bunny,wdas]` (after `pnpm build`; reads the git-ignored fixtures).
For every page of the grid's index box (the sparse source's default layout) it reads the page's 9³ brick (block +
+x/+y/+z apron) with `vdbReadValueF32Cpu` and asks whether all 729 values have one f32 bit pattern.

| asset | pages | constant | of which zero | other constants | time |
|---|---:|---:|---:|---:|---:|
| WDAS quarter (fp8 `.nvdb`) | 213,444 | **171,473 (80.3 %)** | 156,292 (73.2 %) | 15,181 (7.1 %, all 0.5) | 7.6 s |
| smoke.vdb | 5,880 | 2,671 (45.4 %) | 2,671 | 0 | 0.1 s |
| bunny_cloud (dense texture box) | 4,096 | 2,468 (60.3 %) | 2,468 | 0 | 0.1 s |

No page mixed +0 and -0. K3.2f-e measured that the WDAS gather marks 210,703 of the 213,444 pages, so at least
(171,473 − 2,741) / 210,703 = 80 % of the working set is constant. The pages left need at most 41,971 f32 bricks
(117 MiB), against ~586 MiB before. That is still more than today's atlas (17,152 bricks, so ~59 % of the remaining
pages would still overflow), but the overflowing share drops from ~92 %. Build it: well over the 20 % bar.

## 2. What was built (internal, default off)

- **`brickConstant: true`** (core `VDBSparseSourceInternalOptions`; f32 only, not with `partial`; both throw
  `VDB_BAD_OPTION`). Off, the source WGSL, the fill kernel and the jobs are the K3.2f ones byte for byte (tests).
- **Page word**: 0 = not resident, `slot + 1` (< 2³¹) = a brick, `0x80000000 | (bits >>> 1)` = constant `bits`
  (`tools` `VDB_BRICK_CONSTANT_FLAG`, `vdbBrickConstantWord`, `vdbBrickConstantWordOf`, `vdbBrickConstantValue`). It
  is exact only for an even low mantissa bit, so odd-bit constants keep their brick. -0 keeps its brick too (the
  tree's lerp gives +0), and so do infinities and NaNs. The sampler adds one branch: `if (e & 0x80000000u) != 0u {
  return bitcast<f32>(e << 1u); }`.
- **Detection on the GPU**: a third fill kernel (`vdbBrickFillWgsl(mode, types, false, true)`, its own pipeline key
  `:constant`) also compares every texel with the origin's bits (a workgroup atomic) and writes one result word per job
  (binding 2, buffer `… bricks constants`). The next update copies the results into a MAP_READ buffer (before its own
  fill reuses the buffer) and maps it (tracked in `settled()`). Once the results have landed, a page that still holds the
  slot it was filled into, with no drop or layout change since (`#constantGen`), leaves the residency (its slot is free
  again), and its page word takes the constant. Until then the page reads its brick, so it is exact the whole time.
- **Residency**: constant pages are filtered out of the marked pages before `observe`, so they take no brick (the
  sampler still marks them; the marks cost is unchanged). An image change (`#dropRegion`) clears the region's constant
  pages. A layout change clears all of them (the table is rebuilt from the residency), and marked again they refill
  and are found constant again.
- **Counters**: `constant` (pages reading their word now) and `constantFreed` (slots given back, total).

## 3. Tests

- `test/tools/brick-cache.test.ts` "constant pages (K3.2f-d)": the word round-trips the bits; odd low bit, -0, ±∞,
  NaN and mixed bricks give 0. On a grid with a 0.5 region, an empty region and varying voxels, every constant page's
  value equals `vdbSampleTrilinearCpu` at random points in its block.
- `test/core/brick-cache.test.ts` "constant pages (K3.2f-d)": off = K3.2f text; the option's checks. On the fake
  device: after the fill, the test writes the results buffer as the GPU would. The constant page's slot comes back
  (resident 1, `constant` 1), its page word is the flag word, and marked again it takes no fill. An image change
  zeroes it, and results that land after an image change are dropped.
- `e2e/k3-brick.spec.ts` "K3.2f-d constant pages" (`?constant=1&mode=f32`, SwiftShader, 24 s): bit-identical to the
  tree source in the three LOD cases, plus the eviction and image-change phases. 271 / 234 / 205 bricks and 291 / 293 /
  289 constant pages, and every constant word equals the twin's (`checkAtlas`). WGSL mutations
  `wgsl-brick-constant-decode` (sampler: `bitcast<f32>(e)`) and `wgsl-brick-constant-test` (fill test) fail it (both
  checked). The probe's constant pages are all ZERO (cloud and blob have no non-zero plateau): a decode mutation that
  maps 0 to 0 (`e << 2u`) passed. Non-zero constants are covered by the unit twins only; a harness grid with a
  plateau (WDAS's 0.5) would close that.
- Unit fail-before (`scratchpad` script, file restored after each): constant pages still taking bricks, the drop
  keeping constants, the sampler's decode, the twin accepting -0: all fail a test. Dropping the `#constantGen` check
  alone passes: the slot check already rejects these stale results. The generation guards only the case where a
  dropped page refills into the same slot before the stale result lands, which the fake cannot order.

## 4. Not done / follow-ups

- **No timings, no default change.** Time WDAS with and without `brickConstant` (and with #50's `brickAdmission`,
  merged meanwhile) in one ABBA session (D44); the fill is a little dearer (one compare per texel, one readback per fill).
- Constant pages are found only after a first fill, so warm-up still fills every page once (the budget, 1,024 per
  update). Next step: flag constant pages without a fill, with a GPU census pass per image change (one word per page)
  or the node structure (a page inside one tile).
- Keep constant pages across a layout change (remap them as the residency's pages are remapped).
- f16 (an exact constant would beat the f16 brick; it is a different bound) and partial sources (their fallback changes
  drop the region anyway) are not supported.
