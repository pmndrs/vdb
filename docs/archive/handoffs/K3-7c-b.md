# K3.7c-b handoff: decimating level-set meshes (ours against meshoptimizer), and the `project` fold counts

Branch `worktree-agent-afd0831130cd06a3f` from `main` at a87981c. Issues #47 (K3.7c-b) and #48 (K3.7c-a1). Tools
only (no WGSL, so no GPU twin and no Playwright run); unit tests on the CPU. No timings: the machine ran at load
80–235 throughout.

> K3.7c-b2 (issue #56) followed this: [K3-7c-b2.md](./K3-7c-b2.md). The function is public since K3.7c-b1; the
> tables below still hold (the default output is the same bytes), with one correction: on a 0.05-voxel lattice the
> sampled bound reads up to 9 % over between sample points (box edges; Fp8 torus 7 %), not the 5.3 % measured here
> on a 0.2 lattice. The follow-ups (a)–(d) at the end are answered there.

## What landed

| Item | Where | What |
|---|---|---|
| `vdbLevelSetMeshDecimate(image, mesh, { error = 0.1, isoValue = 0, targetTriangles = 0 })` | `packages/vdb/src/tools/cpu/mesh-decimate.ts`, exported from `src/tools/internal.ts` | **Internal, not public** (see "Public or internal"). Edge collapses in quadric-error order (Garland and Heckbert 1997; DIVERGES V290), accepted or rejected by the grid. Takes a `vdbLevelSetMesh` result or one chunk of `vdbLevelSetMeshChunks` (world or index space, mirrored maps too) and returns the same shape: a subset of the input's vertices (positions and normals bit for bit, input order), the surviving triangles in input order, extra fields (a chunk's `bbox`) carried over. Deterministic. Errors are `VDBToolsError` (`VDB_BAD_IMAGE`, `VDB_BAD_OPTION`). |
| Measurement helpers | `packages/vdb/test/tools/mesh-measure.ts` | Independent of the mesher and the decimator beyond `vdbReadValueF32Cpu`: Newton distance to the trilinear zero set on a lattice over every triangle (`meshError`), edge counts (`topology`), the chunk join (`weld`), boundary edges by position, fine-vertices → mesh distance (`pointsToMesh`), fold counts. |
| Tests | `packages/vdb/test/tools/mesh-decimate.test.ts` (16) | See "Evidence". |
| Measurement runs | `packages/vdb/test/tools/mesh-decimate-compare.test.ts` (skipped unless a variable is set) | `VDB_MESH_COMPARE=1` (ours against meshoptimizer; `VDB_MESH_FULL_TEAPOT=1` adds the whole teapot in chunks), `VDB_MESH_PROJECT_FOLDS=1` (#48). Add `--reporter=default` to see the rows; `VDB_MESH_OUT=<file>` writes them as JSON. |
| meshoptimizer 1.3.0 | `packages/vdb/package.json` devDependencies, `pnpm-lock.yaml` | Used only by the comparison run. Nothing under `src` imports it (`test/boundaries.test.ts` green). three already pulls meshoptimizer 1.1.1 transitively. |
| Docs | TASKS (K3.7c-b ✅, K3.7c-b1 / b2 new, K3.7c-a1 numbers), PHASES K3 note, DIVERGES V290, CLAUDE.md Traps | No docs/site section and no CHANGELOG entry: nothing public was added. `surface-nets.ts` is untouched, so every default mesh is byte-identical. |

### The rules of a collapse

A vertex moves onto a neighbour (no new positions). The quadric (area-weighted plane quadrics, plus 1e-4 · length² as
a tie-break) only orders the candidates. A collapse happens when all of these hold:

1. **Topology:** the vertex is not on a boundary edge (a clip box or a chunk seam), not on a non-manifold edge and has
   one closed triangle fan; the edge has two triangles and its ends share exactly two neighbours (the link condition);
   no moved triangle lands on one that is already there.
2. **The bound:** every point of a barycentric lattice (spacing ≤ 0.25 voxel, at most 48 divisions) on each changed
   triangle lies within `error` voxels of the trilinear iso surface: `|f − iso| / |∇f|`, plus what is left after one
   Newton step once that passes half the bound. A flat field (outside the narrow band) counts as infinitely far.
3. **No fold:** each changed triangle's normal agrees with the field gradient at every lattice point and stays within
   acos 0.2 of the triangle it replaces.
4. **No new needle:** 2 · area / longest² ≥ 0.1, unless the replaced triangle was thinner.

It stops when nothing passes, or at `targetTriangles`.

## Evidence (`mesh-decimate.test.ts`, 16 tests)

Errors are distances to the trilinear zero set in voxels, measured by `meshError` on a 0.2-voxel lattice (finer than
the decimator's and not aligned with it), vertices included.

| Mesh | Triangles in → out | Max in → out | Rms in → out | Smallest angle in → out |
|---|---|---|---|---|
| Sphere R 21.5 | 17,424 → 1,874 (10.8 %) | 0.026 → 0.1002 | 0.009 → 0.050 | 7.8° → 10.8° |
| Torus 16 / 5.5 | 10,064 → 1,698 (16.9 %) | 0.066 → 0.1021 | 0.019 → 0.045 | 13.3° → 7.0° |
| Box (sharp edges) | 7,004 → 1,612 (23 %) | 0.215 → 0.215 | 0.027 → 0.026 | |
| Teapot clip (11 saddle edges, 872 boundary edges) | 66,096 → 2,940 (4.4 %) | 0.031 → 0.0998 (0.25 lattice) | 0.0035 → 0.035 | 0.10° → 0.17° |

- Sphere and torus stay closed oriented 2-manifolds (Euler 2 / 0, no boundary, non-manifold, duplicate or degenerate
  triangle), 0 folded triangles (against the gradient and against the vertex normals), volume within 1 %, fine
  vertices within 0.1 voxel of the decimated mesh (the other direction), sphere vertices within 0.05 voxel of the
  analytic sphere.
- Bound sweep on the sphere: 0.02 → 12,196 triangles (the input's own edges are already 0.026 off: the floor), 0.1 →
  1,874, 0.5 → 360 (max 0.496).
- **Between lattice points the measured distance exceeds the bound by up to 2 % on float grids and 5.3 % on the Fp8
  torus** (0.1053). The tests allow 6 % (`SLACK`); the option's doc says so. A hard guarantee would need an interval
  bound on the trilinear field per cell, not samples.
- The input's own triangles can be farther than the bound (the mesher's triangles across a sharp crease: box 0.215,
  whole teapot 0.141 in 2 of 100 chunks). They are kept as they are, so the result is within max(`error`, the
  input's own) and creases keep their vertices (the box keeps 23 %).
- `isoValue` 0.5 voxel: bound holds at that level; decimating the same mesh against level 0 collapses nothing.
- World space with a rotated anisotropic map and a mirrored map: bound in voxels, winding outward, no folds.
- `targetTriangles` stops within one collapse of the target; a target at or above the count returns the arrays byte
  for byte (new arrays). Two runs are byte-identical; the input and the mesher's output are untouched.
- Open boundaries: a clipped sphere keeps exactly its boundary edges (by position). Chunks (sphere 16 and 21 world,
  torus `relax 1 + project` 24): each decimated chunk has exactly its seam edges, the chunks joined on equal positions
  are a closed manifold with the right Euler number (sphere chunk 16: 38 chunks, 17,424 → 3,548 triangles with 1,133
  seam vertices kept; chunk 21: → 2,966).
- Thin shapes at bounds of 1 and 2.5 voxels (small sphere, thin torus, one-voxel blob, dumbbell with a thin neck, a
  wire torus whose input has 24 saddle edges): closed, same Euler number, the same non-manifold edges, no duplicates.
- Clipped teapot (asset): 11 saddle edges and all 872 boundary edges stay, folded triangles 16 → 16 (none added).

### Fail-before mutations (`mutate.mjs` in the session scratchpad: patch the source, run the 16 tests, restore)

| Mutation | Tests failed |
|---|---|
| Bound off (points only checked for their side) | 12 |
| Bound checked at the centroid only (no lattice) | 12 |
| Boundary vertices free (edge class and fan check) | 5 (clip boundary, 3 chunk joins, teapot) |
| Link condition dropped | 2 (thin shapes, teapot) |
| `isoValue` ignored | 1 |
| Fold checks dropped (turn and gradient side) | 3 (2 chunk joins, teapot) |
| Needle rule off | 2 (sphere 4.7°, torus 3.0° smallest angle) |
| Non-manifold edges not classified | 0: equivalent (the fan check and the two-triangle rule still keep those vertices) |
| "Lands on an existing triangle" check dropped | 0: on every test mesh the fold checks reject those collapses first. Kept as a guard for meshes that did not come from the mesher |

## Ours against meshoptimizer (`VDB_MESH_COMPARE=1`)

meshoptimizer 1.3.0 `MeshoptSimplifier.simplify(indices, positions, 3, target, error, ['ErrorAbsolute'])` on the same
index-space mesh (positions in voxels, so its `target_error` is in voxels), `LockBorder` added for open meshes and
chunks. "Max / rms" is mesh → zero set as above; "back" is the fine mesh's vertices → the decimated mesh; "folded" is
winding against the field gradient at the centroid.

| Mesh | Method | Triangles | Max | Rms | Back max | Folded | Non-manifold edges | Smallest angle |
|---|---|---|---|---|---|---|---|---|
| Sphere | input | 17,424 | 0.026 | 0.009 | | 0 | 0 | 7.8° |
| | ours, error 0.1 | 1,874 | 0.100 | 0.050 | 0.099 | 0 | 0 | 10.8° |
| | meshoptimizer, target_error 0.1 | 1,736 | 0.188 | 0.062 | 0.172 | 0 | 0 | 2.2° |
| | meshoptimizer, our triangle count | 1,874 | 0.175 | 0.058 | 0.156 | 0 | 0 | 6.7° |
| | meshoptimizer, target_error 0.05 (first to measure within the bound) | 3,416 | 0.105 | 0.031 | 0.087 | 0 | 0 | 1.8° |
| Torus | input | 10,064 | 0.066 | 0.019 | | 0 | 0 | 13.3° |
| | ours, error 0.1 | 1,698 | 0.102 | 0.045 | 0.094 | 0 | 0 | 7.0° |
| | meshoptimizer, target_error 0.1 | 1,574 | 0.200 | 0.053 | 0.154 | 0 | 0 | 1.9° |
| | meshoptimizer, our triangle count | 1,698 | 0.199 | 0.051 | 0.149 | 0 | 0 | 1.5° |
| | meshoptimizer, target_error 0.035 (first within the bound) | 4,542 | 0.090 | 0.026 | 0.052 | 0 | 0 | 2.1° |
| Teapot clip | input | 66,096 | 0.031 | 0.0035 | | 16 | 11 | 0.10° |
| | ours, error 0.1 | 2,940 | 0.100 | 0.035 | 0.099 | 16 | 11 | 0.17° |
| | meshoptimizer, target_error 0.1 | 2,540 | 0.229 | 0.044 | 0.222 | 0 | 0 | 0.23° |
| | meshoptimizer, our triangle count | 2,940 | 0.193 | 0.036 | 0.177 | 0 | 0 | 0.13° |
| | meshoptimizer, target_error 0.025 (first within the bound) | 9,796 | 0.086 | 0.013 | 0.078 | 0 | 0 | 0.05° |
| Whole teapot, 100 chunks of 128, joined | input | 3,366,728 | 0.141 | 0.0032 | | 16 | 11 | |
| | ours, error 0.1 | 107,850 (3.2 %) | 0.107 | 0.037 | 0.102 | 16 | 11 | 0.17° |
| | meshoptimizer, target_error 0.1, LockBorder | 93,772 | 0.417 | 0.027 | 0.275 | 3 | 0 | 0.002° |
| | meshoptimizer, our count per chunk, LockBorder | 107,850 | 0.230 | 0.027 | 0.211 | 4 | 0 | 0.002° |
| | meshoptimizer, target_error 0.025, LockBorder | 286,778 | 0.141 | 0.0085 | 0.116 | 18 | 1 (+ 1 duplicate triangle) | 0.0002° |

Whole-teapot rows: 0.5-voxel lattice, "back" from every 5th fine vertex; every joined mesh is closed (0 boundary
edges). The sweep tried target_error 0.07, 0.05, 0.035, 0.025, … and took the first whose measured max is within
max(0.1, the input's) · 1.1.

Seams (each chunk decimated on its own, then joined on equal positions):

| Mesh | Method | Triangles | Chunks with the seam intact | Open edges in the join |
|---|---|---|---|---|
| Sphere, 38 chunks of 16 | ours | 3,548 | 38 / 38 | 0 |
| | meshoptimizer, LockBorder | 3,470 | 38 / 38 | 0 |
| | meshoptimizer, no lock | 2,408 | 1 / 38 | 190 |
| Torus, 8 chunks of 24 | ours | 2,240 | 8 / 8 | 0 |
| | meshoptimizer, LockBorder | 2,158 | 8 / 8 | 0 |
| | meshoptimizer, no lock | 1,607 | 0 / 8 | 91 |
| Teapot clip, 40 chunks of 32 | ours | 7,408 | 40 / 40 | 872 (= the clip boundary) |
| | meshoptimizer, LockBorder | 6,498 | 40 / 40 | 872 |
| | meshoptimizer, no lock | 4,106 | 0 / 40 | 698 (the clip boundary moved) |

What the tables say:

- **At the same setting (0.1) meshoptimizer leaves 7–14 % fewer triangles, and its measured distance to the surface is
  1.9–2.3× the setting** (0.19–0.23 voxel; 0.42 on the whole teapot). Its `target_error` is its own quadric measure,
  not a distance to the level set. That is the expected trade, not a defect.
- **At the same triangle count ours has about half the maximum error** (0.100–0.107 vs 0.175–0.23) and a 2–12 % lower rms on
  the sphere, torus and clip; on the whole teapot meshoptimizer's rms is lower (0.027 vs 0.037) while its max is 2×.
  Ours spends the whole budget everywhere (uniformly at the bound); meshoptimizer is tighter on average and looser
  at its worst.
- **To measure within 0.1 voxel, meshoptimizer needs 1.8× (sphere), 2.7× (torus), 3.3× (teapot clip) our triangles, and 2.7× on the whole
  teapot to get down to the input's own worst triangle (0.141; ours reads 0.107)**, found by sweeping its setting and measuring with our tools: so the bound still comes from
  us, as a loop around it.
- **Seams:** both keep them with borders locked (meshoptimizer needs the flag; without it 91–190 open edges).
- **Topology:** ours keeps the mesher's 11 saddle edges and 16 gradient-folded triangles (it adds none and removes
  none). meshoptimizer collapsed them away on the clip (0 and 0), which is a cleaner mesh there; at 0.025 on the whole
  teapot it left 1 non-manifold edge, 1 duplicate triangle and 18 folded triangles.
- **Triangle shape:** ours has no new needles (the rule above); meshoptimizer's smallest angles are 1.5–2.2° on the
  smooth shapes and 0.002° on the whole teapot.
- **Speed:** not measured (loaded machine). meshoptimizer is WebAssembly and visibly much faster; ours samples the
  field for every candidate. Follow-up K3.7c-b2.

### Two things tried and decided here ("build both")

- **Needle rule** (A/B at 0, 0.05, 0.1, 0.2): at 0.1 the sphere went 1,892 → 1,874 triangles with the smallest angle
  4.7° → 10.8°, the torus 1,736 → 1,698 and 3.0° → 7.0°, the teapot clip 2,714 → 2,940 (+8 %) and 0.015° → 0.17°.
  Kept at 0.1.
- **"No worse than the triangles being replaced"** as a second way to pass the bound (so creases, whose input
  triangles are already past it, can merge along the crease): the box went 1,612 → 1,274 triangles, the sphere, torus
  and teapot clip did not move, and a mesh decimated against the wrong `isoValue` (every triangle 0.5 voxel off)
  collapsed to 13 %. Dropped: it makes the bound depend on how bad the input is. The variant is in the session
  scratchpad only (`mesh-decimate.ring.ts`); K3.7c-b2 lists a better way.

## Public or internal

**Internal** (`src/tools/internal.ts`), on purpose. Issue #47 opens with an owner call ("ours, or meshoptimizer?"), and
DECISIONS change only after the A/B: this handoff is that A/B. Promoting it is small: export
`vdbLevelSetMeshDecimate` and `type VDBLevelSetMeshDecimateOptions` from `src/tools/index.ts`, run
`npx vitest run packages/vdb/test/api-surface.test.ts -u`, add a `level-set-mesh-decimate` region to
`docs/snippets/tools/level-set-mesh.ts` and a paragraph to `docs/site/three/level-sets-and-points.mdx`
(`pnpm docs:check`), and a CHANGELOG line. The name follows D32 / D36 (`vdb` prefix, no `Cpu` suffix: it has no GPU
twin). Alternative spelling if the owner prefers one entry point: a `decimate: { error }` option on `vdbLevelSetMesh`
and `vdbLevelSetMeshChunks`; the function is the same.

## #48: folded triangles with `project` off and on (whole level sets)

`VDB_MESH_PROJECT_FOLDS=1`, each grid meshed whole in chunks of 128 (every triangle belongs to one chunk), index space
with normals. "Against normals": the face normal disagrees with the sum of its vertex normals (the issue's measure).
"Against the gradient": it disagrees with the field gradient at the centroid.

| Level set | Triangles | Folded, `project` off (normals / gradient) | Folded, `project` on (normals / gradient) | On, per million |
|---|---|---|---|---|
| icosahedron.vdb | 182,924 | 0 / 0 | 0 / 0 | 0 |
| sphere.vdb | 135,324 | 0 / 0 | 0 / 0 | 0 |
| cube.vdb | 586,092 | 0 / 0 | 0 / 0 | 0 |
| bunny.vdb | 2,679,464 | 0 / 0 | 0 / 0 | 0 |
| utahteapot.vdb | 3,366,728 | 1 / 16 | 20 / 21 | 5.9 |
| venusstatue.vdb | 2,732,684 | 1 / 2 | 4 / 4 | 1.5 |

The teapot's 20 are the same 20 as on the clipped box of K3.7c-a (all at the spout and handle saddles): the whole
mesh adds none. No WDAS-class level set exists among the fixtures (WDAS is a fog volume).

## Acceptance (load 80–235)

- `pnpm typecheck` ✓.
- `npx vitest run packages/vdb/test/tools/mesh-decimate.test.ts packages/vdb/test/tools/mesh-decimate-compare.test.ts
  packages/vdb/test/tools/surface-nets.test.ts packages/vdb/test/api-surface.test.ts packages/vdb/test/boundaries.test.ts
  packages/vdb/test/third-party.test.ts --testTimeout 120000`: 5 files passed, 1 skipped (the measurement runs); 82
  tests passed, 4 skipped (3 measurement runs, the whole-teapot mesher test).
- With the default 5 s timeout `api-surface.test.ts` timed out once on its first module load at load 180 (`pnpm test`
  uses 30 s).
- Not run: the full `pnpm test`, `pnpm docs:check` (no docs/site or snippet change), e2e (nothing here is drawn).

## Owner questions

1. **Ours or meshoptimizer (#47)?** Suggest **ours, made public as `vdbLevelSetMeshDecimate`**, and no meshoptimizer
   dependency. Pros: the bound is a distance to the level set and holds when measured (meshoptimizer needs 1.8–3.3×
   the triangles to match it, and a measuring loop of ours around it); seams, saddle edges and vertex data survive
   without flags; no dependency in `tools`; deterministic bytes. Cons: slower (JavaScript, a field lattice per
   candidate; not timed here), 7–14 % more triangles than meshoptimizer at the same nominal setting, creases keep
   their vertices, and it does not clean up the mesher's saddle edges as meshoptimizer happened to. A user who wants
   meshoptimizer can already run it on our output (`LockBorder` for chunks); a docs line can say so. Settles it: the
   tables above; rerun with `VDB_MESH_COMPARE=1` after any change.
2. **`project: true` as the default (#48)?** The settling test is done: folds stay at 0 on four of six whole level
   sets and reach 20 of 3.37 M (teapot) and 4 of 2.73 M (venus), all at saddles. Suggest **yes at the next version
   that may move mesh bytes (0.2.0 is one), otherwise leave it**: the fold count is no longer a reason against. Pro:
   vertices on the surface, 17–33 % lower true error. Con: every default mesh changes (the K3.7c byte-identity
   records and the docs numbers move), and 19 more folded triangles on the teapot. Settles it: the table above.
3. **Is "within the bound at lattice points, up to 5 % more between them" good enough for a public option?** Suggest
   yes with that sentence in the docs. The alternative (accept at 0.95 · error) hides the same fact.

## Follow-ups (TASKS)

- K3.7c-b1 (owner): questions 1 and 3 above; promotion steps in "Public or internal". Issue: TODO (lead).
- K3.7c-b2: decimation quality and cost. (a) Creases: merge along a sharp crease without loosening the bound (a
  second quadric for the crease line, or vertices placed by a QEF as dual contouring does); the box keeps 23 % today.
  (b) Optionally remove the mesher's saddle (non-manifold) edges and folded triangles before decimating. (c) Cost:
  cache per-candidate results across restamps, sample edges once per pair of triangles, and time it on a quiet
  machine against meshoptimizer. (d) A hard bound from per-cell interval arithmetic on the trilinear field instead of
  samples. Issue: TODO (lead).
