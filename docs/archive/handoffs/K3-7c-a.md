# K3.7c-a handoff: level-set mesher follow-ups (welding, relaxation, chunks, tiles, lighter teapot test)

Branch `worktree-agent-ab0b44f0899175225` from `main` at c5c14fd. Issue #10. Tools only (no WGSL, so no GPU twin
and no Playwright run); unit tests on the CPU. No timings: the machine ran at load 60–210 throughout.

## What landed

| Item | Where | What |
|---|---|---|
| Refactor | `packages/vdb/src/tools/cpu/surface-nets.ts` | `prepare` (validation, leaf map, tile shells, keys, block cache) and `meshBlocks` (pass 1 per block with a cell region, pass 2 collects oriented quads, then triangulates them). The default mesh is byte-identical to K3.7c: SHA-256 of positions, indices and normals equal before and after on 9 meshes (sphere world / index / normals / iso / clip, torus Fp8, sphere Half, teapot index + normals, teapot world). Two output-neutral speedups: a block whose cells all fall outside the clip box or region is skipped before its corners are read, and the block cache is LRU (it was FIFO). |
| Welding | measured, no option | Surface nets give each cell one vertex (`vertexOf` per cell key), so a one-shot mesh has nothing to weld: 0 duplicate positions, 0 unreferenced vertices and 0 degenerate triangles on the sphere, an axis-aligned box SDF with exact zeros on lattice voxels, torus Fp8 and the whole teapot. Duplicates exist only at chunk seams, by design; the join welds on equal positions. A `weld` option would do nothing, so there is none. |
| `project: boolean` | same | After any relaxation, up to 8 Newton steps per vertex on the cell's trilinear field (`p -= (f - iso) ∇f / \|∇f\|²`, clamped to the cell). Normals then come from the gradient at the moved point. |
| `relax: number` | same | Gibson 1998 constrained relaxation (V275): Jacobi iterations, each vertex to the mean of its linked neighbours (the face-adjacent cells it shares a quad side with), clamped to its cell; neighbours summed in the fixed order −x, +x, −y, +y, −z, +z. Triangles are split on the shorter diagonal after the move. |
| `tiles: boolean` | same | V276. A second tree walk collects the tiles on the far side of `isoValue` from the background; each tile's shell blocks (with a constant neighbour block outside the tile on the other side) join the visit list, and the leaf pass's per-block code meshes them (a constant centre block reads like a leaf block). Completeness: a crossing cell with no leaf corner has a corner on the far side, and that corner is in a far-side tile, so its shell covers the cell. With `tiles`, any `isoValue` is allowed unless every tile and the background are ±background (a clamped band): then `VDB_BAD_OPTION` "clamped band". Without `tiles`, the K3.7c rule and throw are unchanged (the message now names `tiles: true`). |
| `vdbLevelSetMeshChunks(image, { chunkSize = 256, ...meshOptions })` | same, `src/tools/index.ts` | Public, with types `VDBLevelSetMeshChunk` (a mesh + `bbox` of owned cells) and `VDBLevelSetMeshChunkOptions`. Validates when called (not lazily), then returns an iterator. Each visited block goes into the buckets of the chunks its cells (grown by the halo) touch; chunks run in x, y, z order. A chunk meshes the cells in its box grown by `relax + 1`, keeps the quads whose lattice edge starts in its box, and drops the vertices no triangle uses. Seam vertices come from the same eight corner values and (with `relax`) the same neighbourhood, so they are bit-identical in both chunks. |
| Teapot test | `packages/vdb/test/tools/surface-nets.test.ts` | The whole-teapot test (1.68 M vertices) runs only with `VDB_MESH_FULL_TEAPOT=1`. In its place: a clipped box `[-480, -80, -48]..[-420, 72, 48]` (33,472 vertices, 66,096 triangles) that holds all 11 non-manifold saddle edges of the whole mesh (located with a scratch run). It checks exactly 11 non-manifold edges, 0 degenerate, every boundary edge in the clip box's face cells (872), field error < 0.5 voxel, winding vs normals; plus the clipped teapot in chunks of 32 with `relax: 1, project: true` against the one-shot mesh. |
| Docs | `docs/site/three/level-sets-and-points.mdx`, `docs/snippets/tools/level-set-mesh.ts` (+ region `level-set-mesh-chunks`), CHANGELOG, TASKS (K3.7c-a ✅, K3.7c-b new), PHASES K3 note, DIVERGES V275–V276, CLAUDE.md Traps | |

API surface (`-u` on purpose): tools `+vdbLevelSetMeshChunks`, `+type VDBLevelSetMeshChunk`,
`+type VDBLevelSetMeshChunkOptions`. New members of `VDBLevelSetMeshOptions`: `tiles`, `relax`, `project`.

## Evidence (`packages/vdb/test/tools/surface-nets.test.ts`, 44 tests + 1 env-gated)

Sphere R 21.5 voxels (8,714 vertices), errors in voxels; "true" is against the analytic sphere:

| Options | field max / mean | true max / rms | smallest angle |
|---|---|---|---|
| default | 0.0056 / 0.0016 | 0.0172 / 0.0113 | 7.8° (8 triangles < 10°) |
| `project` | 0 / 0 | 0.0116 / 0.0094 | 7.8° |
| `relax: 1` | 0.069 / 0.019 | 0.073 / 0.028 | 32.0° |
| `relax: 3` | 0.093 / 0.049 | 0.096 / 0.059 | 30.4° |
| `relax: 10` | 0.232 / 0.136 | 0.244 / 0.149 | 28.5° |
| `relax: 3, project` | 0.0146 / 0.0001 | 0.0193 / 0.0093 | 30.3° |

Torus: true max 0.043 → 0.029 with `project`. Binary sphere (values ±0.5 voxel, Gibson's case): true rms 0.144 (default),
0.083 (`relax: 3`), 0.157 (`relax: 10`, shrinks), 0.174 (`project`: snaps back to the staircase). Clipped teapot (66 k
triangles): `relax: 3, project` raises the 1st-percentile smallest angle 27.4° → 32.4°, but the smallest stays ~1° near
sharp features, and the triangles whose face normal disagrees with their vertex normals go 1 → 16 (`project` alone: 20;
these sit at thin and saddle features).

Tiles: a fog grid of a 128³ upper-node tile and an 8³ lower-node tile of density 1 in background 0, with a leaf ramp,
meshed at 0.5 with `tiles: true` (98,622 vertices), equals the same values written as 4,098 leaves (default mesher)
triangle for triangle and normal for normal; closed, Euler 2, |volume| / 128³ in (1, 1.01). Default (leaves only) on the
tiled grid: < 1,000 triangles, open. `tiles: true` on the narrow-band sphere and on the whole teapot equals the default
byte for byte. A level set with interior tiles at −2·background meshes at −1.5·background with `tiles` (closed); the
clamped sphere throws at ±background, 2·background and 1 with and without `tiles`.

Chunks (joined on equal positions = one-shot: same sorted triangle list, same vertex count, same normal per position):
sphere at chunk 8, 21 and 16 (world), `relax: 2, project` at 16, a clipped sphere at 16, torus Fp8 `relax: 1` at 12, the
tiled fog with `tiles` at 48, the clipped teapot (`relax: 1, project`) at 32. Whole teapot (scratch run): chunk 128 → 100
chunks, 3,366,728 triangles (= one-shot), 1,712,808 chunk vertices welding to 1,683,353 (= one-shot), largest chunk
43,016 vertices / 84,904 triangles; chunk 256 → 24 chunks, largest 150,754 vertices.

Mutations (a node script in the session scratchpad, `K3.7c-a/mutate.mjs`: patch `surface-nets.ts`, run the filtered
test file, restore), each failing tests:

| Mutation | Tests failed |
|---|---|
| chunk halo `max(1, relax)` instead of `relax + 1` | 3 (the relax chunk joins) |
| owned box exclusive at max x | 8 (every chunk join) |
| tile shell: skip the far z face of interior rows | 1 (tiled fog = leaves) |
| tile's own side inverted in the shell prefilter | 1 |
| tile prefilter inverted (neighbours inside the tile) | 1 |
| relaxation without the cell clamp | 1 (vertices stay in their cells) |
| projection with the wrong sign | 3 |
| in-place (Gauss-Seidel) relaxation | 2 (relax chunk joins) |

A ninth, "tiles from the background's side", does not fail: it makes the mesher visit the shells of all 32 k
background-valued 128³ slots of the fog grid's upper node (about 10⁹ lookups) in one synchronous loop, which vitest cannot
time out. Killed after 30 min. The real side rule is the reason the option is affordable.

Acceptance (load 60–210): `pnpm typecheck` ✓, `pnpm docs:check` ✓ (55 blocks), `pnpm wgsl:size` ✓ (464 variants,
unchanged; no WGSL moved). `pnpm test`: 129 files, 2,894 passed, 23 failed, 29 skipped; all 23 failures sit in files
that don't import the mesher. Rerun with `--testTimeout 120000`, 5 were left: `compute.test.ts` "stages the
transformed image with replace" (its own 30 s timeout, the CLAUDE.md trap at load 70+), `vdb-samples-k42` waterfall
(its own 60 s timeout), and 3 `points-hostile` wall-clock budgets (< 200 / 400 ms; a different set fails on each run).
`surface-nets.test.ts` 44 passed + 1 env-gated (passed with `VDB_MESH_FULL_TEAPOT=1`). No e2e spec touches the mesher.

## Owner questions

1. **`project` by default?** Suggest no for 0.2: the default mesh is already within 0.006 voxel of the trilinear zero
   set, and the defaults stay byte-stable. Pro of yes: vertices exactly on the surface, 17–33 % lower true error,
   identical triangle shapes on smooth data. Con: on the teapot clip, faces whose winding disagrees with their vertex
   normals go 1 → 20 (thin and saddle features), and the output moves for every user. Settles it: count folded
   triangles (face normal vs the field gradient at the centroid) on the whole teapot and WDAS-size level sets, both
   ways; switch if folds don't grow.
2. **Decimation (K3.7c-b): ours or an external simplifier?** Suggest ours in `tools` (quadric collapses with a
   field-error bound: every surviving vertex within ε of the trilinear zero set, seam vertices locked for chunks). Pros:
   no dependency (tools stays dependency-free), the bound uses the grid itself, chunk-aware. Cons: real work (a
   half-edge structure, link-condition checks around the saddle edges), where meshoptimizer's `simplify` is mature and
   fast. Settles it: K3.7c-b prototype vs meshoptimizer on the teapot at ε = 0.1 voxel, comparing triangle count, max
   field error and non-manifold edges.

## Follow-ups (TASKS)

K3.7c-b (decimation; Issue: TODO (lead)).
