# K3.2f-e handoff: the brick cache's working set is the gather's, not the grid density pass's

Branch `worktree-agent-a970099924bb6484b`, from `main` at `93dc57c`. Owner: T3 (Opus). Date: 2026-11-29. Issue #19.
**Counters only, no timings** (D38; load average 50–230 during the session). Every default is unchanged.

## The question

K3.2f found that in 'frame' lighting the WDAS quarter frame marked 210,703 of its 213,444 brick pages, far past the
64 MiB atlas, and guessed that the 'frame' grid density pass and the gather's fine froxels shared the blame. This task
measures which frame kernel marks which pages, builds a variant in which only the gather marks, and sizes the default
capacity from the measured working sets.

## What was built (all internal)

- **`brickKernels: 'all' | 'gather-marks' | 'gather-only'`** (core `VDBSparseSourceInternalOptions`; `./three`
  `VDBThreeSparseSourceInternalOptions` passes it through, with `brickMarkStats`, `brickCapacity`, `brickBudget`).
  `'all'` (default) is K3.2f: every kernel reads the cache and marks; its WGSL is the K3.2f text byte for byte (unit
  test). `'gather-marks'`: every kernel reads through the cache (a hit reads the brick, a miss the tree), only the gather
  marks, so only the gather's pages take bricks. `'gather-only'`: the grid density and emission direction passes read
  the tree (their `vdbSrcBrickLevel0` is `return vdbSrcLevel0(g, p);`).
- **`brickMarkStats: true`**: the marks buffer holds one section per kernel (gather, grid, emission; the WGSL addresses
  `section · arrayLength / 3 + page / 32`), and `vdbSparseBrickCacheInfo(source).kernelMarks` counts per kernel: pages
  marked in the last applied window, the peak over all windows (`markedPeak`: the grid and emission passes run only
  when their grids are redrawn), misses (no brick when the window was applied), pages no other kernel marked, fills.
  The residency still follows `brickKernels` (the union under `'all'`, the gather's section otherwise), so the images
  are those without stats.
- **Kernel names.** The frame specs ask the source for its WGSL with an internal `brickKernel`
  (`VDBSparseSourceWgslInternalOptions`): `'gather'` (both lightings' gathers; also any caller that names none:
  probes, the reference renderer), `'grid'` (`vdbFrameGridDensitySpec`), `'emission'` (`vdbFrameEmissionDirectionSpec`).
  A dense source ignores it; with the cache off it changes nothing (the K6.7 text).
- **Twins and policy** in `tools/frame/brick-cache.ts`: `VDB_BRICK_KERNELS`, `vdbBrickKernelUse` (read / mark /
  section per kernel and variant), `vdbBrickMarkWordCpu` (the WGSL's mark address), `vdbBrickMarkSections` (a readback
  split into sections), `vdbBrickPolicyPages` (the pages that take bricks).
- **Harness query** (k3-frame, k3-timing, k6-scene, k3-frame-shadows through `brick-query.ts`): `?brickKernels=`,
  `?brickStats=1`, `?brickCapacity=N`, `?brickBudget=N`; k3-timing gained `?jitter=1` (its 'frame' grid is then
  redrawn every frame). `node scripts/k3/brick-working-set.mjs <vite base> [--scenes=…] [--lightings=…]
  [--kernels=…] [--extra=a=b&c=d] [--out=x.jsonl]` prints one row per scene × lighting × variant.

## Evidence

### Which kernel marks which pages (SwiftShader, f32, `?brickWarm=8`, `brickMarkStats`)

Pages are 8³ blocks of the density index box. "G / R / E" are the pages the gather, the grid density pass and the
emission direction pass marked in the last applied window (peaks in brackets where they differ); resident and misses
are the variant's after the warm frames.

| scene (harness) | lighting | pages | G | R | E | resident `'all'` / `'gather-marks'` | f32 bricks for G |
|---|---|---:|---:|---:|---:|---|---:|
| CC0 smoke (k3-frame 320 × 192, 160 × 96 froxels) | frame | 1,056 | 1,038 | 0 | 0 | 1,038 / 1,038 | 3.0 MiB |
| CC0 smoke | volume | 1,056 | 1,048 | 0 | 0 | 1,048 / 1,048 | 3.0 MiB |
| his Step 3 bunny (k3-frame) | frame | 4,096 | 4,096 | 0 | 0 | 3,072 / 3,072 ¹ | 11.4 MiB |
| his Step 3 bunny | volume | 4,096 | 4,096 | 0 | 0 | 3,072 / 3,072 ¹ | 11.4 MiB |
| smoke + hemisphere (k6-scene 640 × 360) | frame | 5,880 | 5,813 | 0 | 0 | 3,072 / 3,072 ¹ | 16.2 MiB |
| smoke + hemisphere | volume | 5,880 | 5,838 | 0 | 0 | 3,072 / 3,072 ¹ | 16.2 MiB |
| WDAS quarter (k3-timing 1280 × 720, 512² × 24 froxels) | frame | 213,444 | 210,703 | 0 | 0 | 4,096 / 4,096 ² | 586 MiB |
| WDAS quarter | volume | 213,444 | 210,792 | 0 | 0 | 4,096 / 4,096 ² | 586 MiB |
| sparse emitter (k3-frame-shadows `?case=emission&source=sparse`) | both | 4,096 | 0 | 0 | 0 (peak 693) | 693 / 0 | — |
| every 'frame' row above with `?jitter=1` | frame | | same ³ | 0 | 0 | same | |

¹ Not yet warm after 8 frames: the fill budget (1,024 f32 bricks per applied observation, one every other update)
filled 3 observations' worth; the window's misses are the rest. ² WDAS cannot be warm: its working set is 3.6× the
largest atlas the device allows (below). ³ WDAS jittered: 210,754 (the sub-step jitter moves a few samples).

Peaks (`markedPeak`, every window since the first frame, a second run with the peak counters): the grid pass's peak is
**0** on the smoke, the bunny, the smoke + hemisphere and WDAS in both lightings at the default `shadowResolution` 64; the
union's peak equals the gather's. With a fine grid (`?shadowRes=256&jitter=1`, 'frame' lighting) the grid pass reads
level 0 when it draws (first frames only, here): smoke 1,056 pages (all; union peak 1,056 vs the gather's 1,038), bunny
4,096 (all), WDAS 208,593 (union peak 211,503 vs the gather's 210,754). So a fine grid reads nearly the whole box, almost
all of it inside the gather's set (it adds 18 / 0 / 749 pages); `'all'` then keeps 13 extra bricks on the smoke
(resident 1,051 vs 1,038 under `'gather-marks'`).

**Finding.** In every scene the working set is the **gather's**: it marks 98.3–100 % of the pages, alone. The 'frame'
grid density pass marks **nothing** at the default `shadowResolution` (64), in any window, jittered or not:
it reads each cell at the cell's lod (`vdbFrameLod(voxel / size, maxTexels)`), and with 64 cells over the casters' box
(32 across after the cascade fit's power-of-two snap, K6.Q1b trap) a cell is ≥ 2^L0 voxels, so the coarse-pyramid
source reads the pyramid, never level 0. It also runs only when the grid is redrawn (his skip: the grid version; in these
harness runs only the first frames, `?jitter=1` included), so in a still frame it reads nothing at all. The emission direction pass marks its pages only when the probes are redrawn
(693 pages once on the emitter scene, whose gather reads nothing: there `'all'` keeps 693 bricks for a pass that ran
once, `'gather-marks'` keeps none). So K3.2f's guess is wrong for the grid pass: the WDAS working set comes from the
gather's level-0 band. With `lod: 'coarse-pyramid'` a froxel whose lod is below the pyramid base L₀ reads level 0
(blended toward the base by l / L₀), and at 512² froxels over 1280 × 720 every froxel of the WDAS view is below L₀ (3):
the gather reads level 0 wherever it marches.

**The gather-only-marks variant** therefore changes nothing at the defaults: `'gather-marks'` and `'gather-only'` give
the same marks, the same residency and the same images as `'all'` in all 8 static scenes (the rows above), and differ
only where the grid or emission passes read level 0 (a fine grid: `shadowResolution` 256 above; the emitter's probes),
where they keep the atlas for the gather (smoke at 256: 13 bricks; the emitter: 693).

### The variants are exact (the cache must be exact)

- **GPU probe** (`e2e/k3-brick.spec.ts` "K3.2f-e brick kernels", `?phase=kernels`): a gather probe (the source's WGSL
  for the gather) reads set A (half of the volumes' x range) and a grid probe (the WGSL for the grid density pass) set B
  (anywhere) in one window, per variant, with and without `brickMarkStats`, f32 and f16 (12 cases, SwiftShader):
  per-kernel marks = the twin's pages (`vdbBrickPageCpu`; e.g. 295 / 364, union 530), residency = the policy's (530
  under `'all'`, 303 / 299 = A's otherwise), no miss left for the gather; f32 values of both probes bit-identical to the
  tree source; f16 within `vdbBrickHalfBound`; the grid probe's samples off its brick path (`'gather-only'`: all 1,024;
  `'gather-marks'`: 562 on pages the gather did not mark) **bit-identical to the tree, also in f16**; `'gather-marks'`
  grid hits on the gather's pages (462). Without stats the one section holds only the gather's marks under
  `'gather-*'` (the grid WGSL has no `atomicOr`): 303 marked, not 532.
- **Why a non-marking read is still exact:** a page is resident only once its brick was filled from the current image
  (K3.2f), so a kernel that reads it without marking reads the same 9³ values; a page it needs that the gather did not
  mark is a miss and reads the tree, which is what the brick holds. In f32 every path is bit-identical to the tree; in
  f16 a non-marking hit is within V198's bound, a miss is the tree.
- **k6-frames** (SwiftShader, 93 frames / 110 images, every run from a frozen copy with its own Vite):

| comparison (`K6_FRAMES_MAX=0` for f32: byte for byte) | result |
|---|---|
| this branch, defaults (cache off), vs `main` 93dc57c | **110 / 110 identical** |
| `brickWarm=6&brick=f32&brickKernels=gather-marks` vs `main` with `brickWarm=6` (off) | **110 / 110 identical** |
| `brickWarm=6&brick=f32&brickKernels=gather-only` vs `main` with `brickWarm=6` (off) | **110 / 110 identical** |
| smoke-frame-sparse with `shadowRes=256&brickWarm=6` (the grid pass reads level 0 there), each variant × f32 / f16 with `brickStats=1`, vs the same frame off | f32: identical (all three variants); f16: max 1/255, 0 % of pixels over 1/255 (all three) |

The full runs serve a frozen copy without the `markedPeak` counters (CPU-side counters added afterwards; no WGSL or
residency change); the k3-brick spec and the peak measurements ran from a copy with them. An f16 full run was not
repeated: K3.2f's f16 `'all'` run (4 frames at 1/255) and the fine-grid frames above bound it.

### Tests and fail-before mutations

- Unit: `test/tools/brick-cache.test.ts` (+3: the kernel-use table, the section split at the WGSL address, the policy
  pages) and `test/core/brick-cache.test.ts` (+3: `'all'` = the K3.2f text for every kernel and spec; `'gather-*'`
  WGSL per kernel and spec; stats sections, per-kernel counters, peaks, the policy's residency).
- CPU mutations (each run, then restored; `scratchpad/K3.2f-e/mutations-cpu.log`): policy always the union, the grid
  marking under `'gather-marks'`, `'gather-only'` reading bricks, every kernel in section 0, the grid spec named
  `'gather'`, the emission spec named `'gather'`, the "only" count, a one-section marks buffer with stats, per-kernel
  misses taken after the fills, the WGSL section stride without `/ sections`: **10 / 10 fail** a test.
- GPU mutation `wgsl-brick-section` (the grid's section index 1 → 0): the kernels probe fails (every stats case).

### Capacity (sized from the working sets; no default changed)

f32 bricks are 9³ × 4 B = 2,916 B (texture), f16 1,458 B. The default atlas (64 MiB of Dawn's zero-fill) holds 17,152
f32 / 25,856 f16 bricks; the device's largest is 227 layers of 256 (`maxTextureDimension3D` 2048 / 9) = 58,112 bricks
(162 MiB f32 / 81 MiB f16).

| working set | pages | default f32 (17,152) | default f16 (25,856) | largest atlas (58,112) |
|---|---:|---|---|---|
| CC0 smoke | 1,048 | fits, 16× headroom | fits | fits |
| his bunny | 4,096 | fits, 4.2× | fits | fits |
| smoke + hemisphere | 5,838 | fits, 2.9× | fits, 4.4× | fits |
| WDAS quarter, his froxels | 210,792 | 8 % | 12 % | 28 % |

The default covers every medium cloud we have with ≥ 2.9× headroom (two such volumes at once, or a closer camera);
nothing short of a 600 MiB atlas covers WDAS at his froxel density, and the device cannot make one. So the default
stays; what WDAS needs is a smaller working set or no cache (owner questions 2 and 3).

## For the owner (the K3.2f-a timing)

1. **Which variant to time.** Suggested: **`'all'` only** (the K3.2f default). At the defaults `'gather-marks'` and
   `'gather-only'` produce the same marks, residency and images as `'all'` (the grid density pass reads the pyramid),
   so timing them would measure noise. Pros: one variant fewer in the quiet-machine window. Cons: a fine shadow grid or
   an emitter would favour `'gather-marks'` (it keeps their pages out of the atlas); neither is a K3.2f-a scene. Test
   that would settle it: `brick-working-set.mjs --extra=jitter=1&shadowRes=256` on the timing scenes (counters);
   time `'gather-marks'` only if a scene's grid or emission peak is > 10 % of its gather set.
2. **Capacity numbers for the timing.** Suggested: keep the 64 MiB default (17,152 f32 / 25,856 f16 bricks) and time
   the medium clouds warm: `--only=brick` with `brickWarm` ≥ 12 (the bunny and the smoke + hemisphere need 3–6 applied
   observations at the 1,024-brick budget; 8 frames left them at 3,072 resident) and check `misses` 0 in the report.
   Time WDAS as the **overflow case** at the default capacity (8 % of its pages resident: most samples read the tree,
   with hit/miss SIMD divergence) against the cache off. Pros: the numbers decide whether the cache may stay on for a
   volume it cannot hold. Cons: none for the default; the f16 atlas could be cut to the f32 brick count (17,152 bricks
   = 24 MiB) without losing a measured scene, but that is a memory, not a timing, decision.
3. **WDAS.** If K3.2f-a shows the overflow case slower than the tree (likely: a miss costs the page lookup and the mark
   on top of the tree walk), two follow-ups (TASKS): **K3.2f-e1** per-volume admission (a volume whose window marks
   exceed what the atlas can give it stops marking and reads the tree: no divergence, no wasted fills) and **K3.2f-e2**
   a narrower level-0 band for 'coarse-pyramid' (read level 0 only below lod 1, the base above; a quality change to be
   judged against the K6.R reference, which shrinks WDAS's level-0 set by roughly the share of froxels in 1 ≤ lod < L₀).
   Suggested: K3.2f-e1 first (exact, no image change); K3.2f-e2 only with a reference-report A/B.

## Follow-ups (TASKS)

- K3.2f-e1: per-volume brick admission (overflowing volumes read the tree). Issue: TODO (lead).
- K3.2f-e2: a narrower coarse-pyramid level-0 band (shrinks the gather's working set; image change, reference A/B).
  Issue: TODO (lead).

## Gates

- `pnpm typecheck` green; `pnpm wgsl:size` 464 variants unchanged (no snapshot moved: the `'all'` WGSL is K3.2f's);
  `pnpm docs:check` 54 blocks.
- `pnpm test` (`--testTimeout 120000`, load 100–230): 2,881 passed, 22 failed in 5 files none of this task touches
  (points-hostile's 200 ms budgets, the Mie table's 30 s, `compute.test.ts`'s own 30 s, two fixture readers' explicit
  timeouts); those 5 files rerun at load 50: 107 / 107 passed.
- e2e: `k3-brick.spec.ts` 11 / 11 (SwiftShader, 7 min; the 9 K3.2f tests and the 2 K3.2f-e ones); k6-frames above.
- No new DIVERGES row: the variants read the same values as K3.2f's cache (V198 covers the f16 atlas; a non-marking
  read is a K3.2f read), and no source is departed from.
