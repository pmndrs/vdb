# K3.2f-c handoff: a moving-camera timing scene for the brick cache (k3-timing `?orbit=`)

Branch `worktree-agent-a9badc914b9f3650b`, from `main` at `5b176cf`. Owner: T2. Date: 2026-11-29. Issue #18. **No timings**
(D38): this builds and checks the scene that K3.2f-a (issue #7) will time on a quiet machine. Nothing in the cache
changed (K3.2f-e, issue #19, is changing its marking in parallel); the edits are the timing harness, its script, a pure
orbit module, a unit test and an e2e spec.

## What the owner gets

The K3.2f handoff ("For the owner" 3) asked for a moving camera: the cache is exact but a page read in frame k is only
resident from about frame k + 3, so a moving camera has frames whose SIMD groups mix brick hits and tree misses (both paths
run, Traps). `node scripts/k3/time-hardware.mjs --only=brick --quiet` now times that too:

| run | what it shows |
|---|---|
| `<asset>/<lighting>/<variant>` (as before) | still camera, 'coarse-pyramid', HDDA off: dense, tree (`fastcache`), brick f32, brick f16 |
| `<asset>/<lighting>/orbit1`, `orbit4` | `--brick-warm=6` still frames, then the camera orbits 1 or 4 °/frame: `--warmup` orbit frames, then `--frames` measured ones. Steady-state cost of new pages entering at that speed |
| `<asset>/<lighting>/cold` | a still camera through the orbit loop from the first frame, no warm frames: the warm-up curve (frames 1…N while the cache fills) |

Each orbit configuration runs tree, f32 and f16 back to back on the same frames. The report's section "K3.2f-c moving
camera" gives per configuration the median core-update GPU ms over the measured frames (tree, f32, f16, ratios), the wall
ms, misses and fills per frame, the frames whose observation had misses (the hit / miss mixes), overflow, pages and
resident bricks; then a per-frame series (`n core tree/f32/f16 (misses f32/f16)`), so the warm-up and the miss frames are
visible frame by frame. A row whose three runs did not draw the same angles is flagged **UNPAIRED**.

Options: `--orbit-speeds=1,4` (°/frame), `--orbit-dist=0.75` (camera distance / box diagonal: the still runs' camera),
`--brick-warm=6`, `--orbit-cold=0`, `--orbit=0` (no orbit runs), and the existing `--frames`, `--warmup`,
`--sampling-assets=`, `--sampling-variants=`. One orbit page by hand:

```
k3-timing.html?asset=wdas&source=sparse&lod=pyramid&hdda=0&lighting=volume&fast=1&cache=1&brick=f32&brickWarm=6&orbit=4&warmup=10&frames=30
```

## The scene (`examples/src/harness/k3-orbit.ts`, k3-timing)

- **Path.** The pose is a function of the orbit frame number n only: the still camera's offset from the box centre turned
  about world +y by `start + deg · min(n, move)` (`?orbit=deg`, `?orbitMove=`, `?orbitStart=`); distance and height stay.
  The two shader-build frames and the `?brickWarm=` frames are n = 0. Never wall time.
- **Loop.** One frame per orbit frame (the still loop's held-froxel and scene-only frames would add core updates that do
  nothing for the cache). After each frame: `queue.onSubmittedWorkDone()` (wall ms stop here), then the core sources'
  `settled()` (the marks readback lands before the next update in every run, so residency is the same in every run),
  then the pass timer, then the counters.
- **Per frame** (`result.orbit.frames`): n, angle, measured, core GPU ms, three's render-pass ms, wall ms, updates, and
  the brick counters: `marked`, `misses`, `overflow` of the last applied observation, `fills` of this frame's update,
  `resident`, `capacity`, `pages`, totals, and `applied` (an observation was applied in this frame's update; one every
  other frame). `result.orbit.measured`: medians of the times over the measured frames; fills and misses per frame,
  overflow max, frames with misses. `result.orbit.before`: the counters before the orbit.
- **Check mode** `?orbitCheck=1`: no timer; `?orbitImages=a,b,…|last` frames read back as display RGBA8.

How to read the counters: the observation applied in frame a holds the marks of frames a − 4 and a − 3 (copy at one update,
map at the next, apply at the one after). Its `misses` are the pages those frames read from the tree; with a budget and
capacity to spare `fills = misses`. So a miss frame in the counters points 3–4 frames back to the frames that ran the
tree path.

## Evidence (SwiftShader; counters, bits and image bytes only)

e2e `e2e/k3-orbit.spec.ts` (5 tests, port 5471: 5419 was held by K3.2f-e's Vite), the committed CC0 cloud (`cloud04`,
1,056 pages), sparse `lod=none`, 'volume' lighting, 160 × 90, froxels 64 × 64 × 16, camera at 0.3 of the diagonal,
`brickWarm=8`, 10 °/frame for 6 frames then held, 4 + 10 frames:

| check | result |
|---|---|
| path (tree, f32, f16) | frames 1…14 at 10°·min(n, 6), measured from frame 5, in all three runs |
| brick f32 vs tree | **byte-identical** at frames 1, 6 and 14 (also during the warm-up: f32 is exact) |
| brick f16 vs tree | max 1/255 (74–96 of 57,600 bytes), V198's SwiftShader bound |
| still camera at 60° vs orbit frames 6 and 14 (tree) | byte-identical: a frame does not depend on the path before it |
| counters before the orbit | 576 resident, misses 0 |
| misses per applied observation (f32 and f16 alike) | frames 2: 0, 4: 11, 6: 31, 8: 24, 10: 3, 12 and 14: 0. The first move (frame 1) shows at frame 4 (k + 3); the last moving frame (6) at frame 10; none after |
| fills | Σ fills = growth of the fills total (69); resident 576 → 645; every applied miss filled (no overflow) |
| timed path (`orbit=5`, no check) | one core update and a GPU time per frame (SwiftShader has timestamp-query; its numbers are not timings) |

Fail-before (each fails the gate it targets): `?mutate=orbit-still` (no miss spike: "the move's misses show at frame
undefined"), `?mutate=counters-lag` (each frame reports the counters read before its update: "misses after the camera held,
at frames 11"), `?mutate=orbit-wall` (the angle from wall time: 14 path and 3 image failures against the tree run).

Unit test `examples/test/k3-orbit.test.ts` (4): query parsing, the angle per frame with the hold, the rotation (+90° takes
+x to −z, distance and height kept), the image list.

Script: `--only=brick --allow-swiftshader --small --sampling-assets=cloud04 --frames=4 --warmup=2 --orbit-speeds=4`
against this worktree's Vite (SwiftShader; not a timing) ran its 20 runs and wrote the new section. At that size (64 × 64
× 16 froxels) 'coarse-pyramid' at distance 0.75 reads no level-0 density at all (0 pages marked, still or orbiting): the
cache is idle there, which says nothing about 1080p with 512 × 512 froxels (K3.2f: the CC0 scene marks its 1,056 pages
there). A second smoke with `--orbit-dist=0.3 --orbit-speeds=10` (variants fastcache, brick32) showed the misses per
frame (12.5 / 11.8, three miss frames out of six) and the per-frame series; a row whose present runs drew different
angles is flagged UNPAIRED (absent variants are skipped).

## Fixed on the way (the script's brick report)

The `--only=brick` report printed "—" in every pass column and `undefined` counters: since K6.8 the timer brackets the
whole core update (`passesMs` has only `core`), and `result.brick` is `{ mode, warm, sources: [counters] }`. The sampling
table now falls back to `passesMs.core`, and the per-run counters read `sources[0]` (pages added).

## For the owner

1. **Run** (K3.2f-a, issue #7): `node scripts/k3/time-hardware.mjs --only=brick --quiet` on the quiet machine. The orbit
   rows add 3 variants × (2 speeds + cold) × 2 lightings per asset (72 pages for 4 assets) to the 32 still ones.
2. **Speeds.** Suggested: keep 1 and 4 °/frame at the still camera's distance (0.75) and read the misses per frame in the
   report; if the 'frame' rows show ~0 misses (that lighting marks nearly every page anyway, K3.2f-e) or 'volume' shows
   few (or `pages, resident` shows 0 resident: no level-0 reads at all), add `--orbit-dist=0.3` (the camera inside the box: much of the volume enters and leaves the view). Pros: the
   numbers say how many pages entered per frame, so the cost per page is readable. Cons: a WDAS orbit may overflow the
   64 MiB atlas (overflow > 0: those reads stay on the tree in every frame, which is the WDAS steady state anyway).
3. **The settle.** The orbit loop waits for the marks readback after each frame (deterministic, paired). A real app does
   not wait, so its residency can lag a frame or two more; the measured cost per miss frame is the same, only the number
   of miss frames differs. Suggested: keep it (pairing first); a no-wait variant would need its own A/B.

## Gates

`pnpm typecheck` green; `pnpm docs:check` 54 blocks; `pnpm wgsl:size` 464 variants unchanged (no package source changed);
`pnpm test`: the new unit test passes; the failures are tools tests this change does not reach, under load 80–130
(`points-hostile`'s 200 ms rejects, the teapot / explosion / Mie / neural-trainer timeouts); rerun with
`--testTimeout 120000` only `points-hostile` still fails (its own time budgets). e2e `k3-orbit.spec.ts` 5/5 (5.8 min).
DIVERGES: no row (a harness scene, no departure from a source).

## Follow-ups

None new. K3.2f-a (owner) now includes the orbit; K3.2f-e may change which kernels mark pages, and the orbit report shows
the effect (misses per frame) without changes here.
