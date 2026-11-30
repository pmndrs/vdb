# Phases

`@pmndrs/vdb` plan v2, set 2026-11-18 and revised the same day (D17–D19). It replaces v1 phases 0–9
([docs/archive/v1/PLAN.md](../archive/v1/PLAN.md), frozen by D15). v1 delivered the parts these phases rearrange: the loader, the
audited WGSL fork, the CPU oracle, the three.js material, the compute tools, the TS parser and serializer, and the
sequence player (see [docs/archive/handoffs/](../archive/handoffs/)). Its on-device gates closed on 2026-07-12
([docs/archive/v1/ON-DEVICE.md](../archive/v1/ON-DEVICE.md)).

**First consumer:** the owner's cloud system. **After our release:** the pmndrs pathtracer (D19).

Status: ⬜ not started · 🟨 in progress · ✅ done. Each phase ends at a machine-checkable **exit gate** plus a
handoff in `docs/archive/handoffs/K<n>.md`. Task IDs (`K1.3`, `R2`) live in [TASKS.md](TASKS.md).

```
K0 re-foundation ──► K1 core ──► K2 three adapter ──► K3 renderer ──► K5 release 0.1 ─┬─► K6 renderer in the core (pure WebGPU)
                                  (v1 parity)       (port + extend)                    ├─► K7 upstream sync (OpenVDB 14, mjurczyk 0.29)
        └──► K4 tools + interop  (CPU only, runs in parallel from K0)                  └─► P1 pathtracer integration
Research: R1 (renderer port plan) runs during K1/K2 and feeds K3.
```

**After 0.1 (planned 2026-11-24).** Three tracks run side by side: K6 moves the renderer out of three.js into the
engine-free core, K7 keeps us current with OpenVDB/NanoVDB and mjurczyk/openvdb (the goal: every file native tools
write opens here), and P1 brings the grid pool into pmndrs/pathtracer. They touch different code: K6 adds renderer
passes to `core`, K7 the tools and the WGSL type table, P1 a `majorant` profile and a lean reader. K7.3 (multi-scale
scattering) lands before K6.3 so it is written once, in the core.

## K0 — Re-foundation ✅

Done 2026-11-18 ([docs/archive/handoffs/K0.md](../archive/handoffs/K0.md)), except the repo move to `pmndrs/vdb` (K0.7, owner). Licence applied: MIT (D13).

Rename to `@pmndrs/vdb` (D17) and reshape the repo into core plus adapters (D8). **No behaviour changes:** this
phase moves code, it does not rewrite it.

- Workspace (D20): one package, `packages/vdb`, with `src/core` (WebGPU/WGSL), `src/tools` (CPU: the loader,
  parser, serializer, CPU oracle; from `vdb-web-tools` plus the CPU half of `nanovdb-wgsl`) and `src/three`
  (from `three-nanovdb`), built by one `tsc`. Published as `@pmndrs/vdb` with subpaths `.`, `./tools`, `./three`.
- A boundary test: `core` never imports `three`; `tools` never imports `core` or `three`.
- Workspace source resolution stays as v1 finished it: published exports point at `dist/` only, and in-repo
  imports resolve to source through tsconfig `paths` and Vite/Vitest aliases. Do **not** reintroduce a
  `development` export condition (a consumer running with `--conditions=development` would resolve to unpublished
  `src/`).
- The v1 unscoped packages (`nanovdb-wgsl`, `three-nanovdb`, `vdb-web-tools`) are **not published**. Tag the
  last v1 commit `v1-final` before the moves.
- Process docs adopted (this set), the license decision applied (D13), and the README rebranded.
- The pathtracer's path import of `packages/vdb-web-tools/dist/index.js` will break. That is accepted (D19);
  note the new path in the handoff.

**Exit gate:** 249 unit tests and 11 e2e specs green under the new layout; goldens byte-identical; `pnpm
pack:dry` shows one tarball with `.`, `./tools` and `./three`; the packed tarball installs into a clean external
consumer and all three subpaths import from `dist/`.

## K1 — Engine-free WebGPU core ✅

Done 2026-11-18 ([docs/archive/handoffs/K1.md](../archive/handoffs/K1.md), K1-4a, K1-6, K1-7): pool, generator (`read`/`sample`/`march`),
size snapshot, GPU parity gate (verified fresh-eyes), raw-WebGPU example. Compile-time column deferred (D25);
K1.7a API polish and K1.8 lean reader open.

Everything a WebGPU host needs to hold and read sparse grids, with no engine (D8, D10).

- `VDBGridPool.create(device, options)`: one packed storage buffer with a grid table and N NanoVDB images,
  `add()` / `remove()`, `update(encoder)`, a `version` counter for re-binding, and `dispose()`.
- `vdbModuleWgsl({ slot, types, profile })` and `vdbModuleEntries()`: generated WGSL, `vdb` prefix, features
  compiled out when off. Profiles, smallest first:
  - `read`: value and active state at an index
  - `sample`: plus world-to-index and trilinear
  - `march`: plus HDDA and stats
  - `majorant`: a majorant DDA for delta tracking — **deferred to after 0.1** (D22); the record keeps its
    fields. Design: [docs/dev/design/K1-core.md](./design/K1-core.md) §5
- A WGSL size table per profile and grid-type set, measured as bytes and as compile time on one reference
  device, and guarded in CI.
- The GPU parity harness moves onto the module generator. A raw-WebGPU example with no engine is the reference
  for the engine contract.

Design inputs, not gates: the pathtracer's published constraints (Apple Chrome allows 10 storage buffers per
stage; its kernels are 41–55 KB of WGSL) are why the contract is one binding and features compile out.

**Exit gate:** the parity suite is green for every profile × {Float, Fp8, FpN} against the CPU twins; the size
snapshot is committed and every variant is within the budgets of K1-core §3.6 (D21; the ≤ 4 KB lean reader is
the optional K1.8); and the raw-WebGPU example renders the smoke.

## K2 — three.js adapter, v1 parity ✅

Done 2026-11-18 ([docs/archive/handoffs/K2.md](../archive/handoffs/K2.md), K2-0, K2-3B): three r187; `getDevice`, `VDBGridNode`,
`vdbSample`/`vdbReadValue`; `VDBVolumeMaterial`, `VDBSequence`, compute on the core; demos 01–07 on the new
adapter with goldens unchanged; v1 binding trick and sandbox workarounds removed (V7, V8 closed).

Rebuild `./three` as a thin layer over K1, in the upscaler, denoiser and bvh style. This phase reaches v1
parity on the new core; the new renderer is K3.

- `getDevice(renderer)` reads the renderer's device, the same helper the other pmndrs tools use.
- `VDBGridNode` binds a `VDBGridPool` buffer into TSL, with a `.module` and `.update()`. `vdbSample()` is the
  lowercase TSL helper.
- The v1 volume material, compute tools (`gridStats`, `valueTransform`, `decodeToAtlas`) and the sequence player
  are re-expressed on the core.
- The `setName` and one-token-rewrite binding trick from v1 is replaced by the slot-based module.
- The sandbox-only workarounds (offscreen blit, storage-buffer atlas, swizzle and keep-alive shims) are dropped
  from the default path; hardware passes without them (R9, DIVERGES V7/V8).

**Exit gate:** demos 01–07 run on the new adapter; the e2e suite is green; goldens are unchanged, or
re-baselined with a DIVERGES entry that says why.

## K3 — Renderer: port and extend ✅

Parity (2026-11-19, captures of his renderer at 75e7345 on the owner's Apple GPU): all 7 gating scenes (Steps 1 and 3,
isolated) pass the strict bar; ours on hardware is bit-identical to his in 6/7 (PSNR ∞), two-bunnies 52.6 dB.
Done 2026-11-19. Parity against his renderer at 75e7345 on the Apple GPU (Chrome, metal-3): all 48 gating scenes
(Steps 1, 3, 4, 5, 6) pass the strict bar; 46/48 bit-identical (white smoke max 1/255; two-bunnies 52.6 dB, his
timer-driven second bunny). Step 7: level-set silhouette IoU 0.994 / 0.996, point count 9,802 = his. Timing gates
deferred (D25); HDDA off (D30/D31). K3.2f (2026-11-29): the sparse brick cache is built and proven (f32 bit-identical, f16
bounded) as an internal option; its default waits for the K6.T timing (K3.2f-a), which also times a moving camera (k3-timing `?orbit=`, K3.2f-c). K3.2f-e (2026-11-29): its working set is the gather's level-0 reads
alone (the grid density pass reads the pyramid); the 64 MiB default fits the medium clouds, WDAS overflows any atlas the
device allows. 2026-11-29 (K3.9, non-timing): named WDAS presets `k3.9-his` / `k3.9-fast`, 1080p
goldens per lighting mode (SwiftShader; Linux x86_64 since K3.9-b, `e2e/k3-9-wdas.spec.ts`, `scripts/e2e-linux-goldens.sh`) and the A/B image record
(`docs/dev/research/k3-9-ab.json`); the ≥ 60 fps 1080p gate waits for a quiet machine (D25). K3.9-a (misc-1129): the
'frame' gap to the reference is the 64³ shadow grid (30.84 dB alone) far more than froxels and steps (38.24 dB). K3.7c: surface-nets mesh
(`vdbLevelSetMesh`); K3.7c-a: `project` / `relax` / `tiles` options and the chunked mesher (`vdbLevelSetMeshChunks`),
K3.7c-b: decimation bounded by the grid (`vdbLevelSetMeshDecimate`, public in tools since K3.7c-b1, #55;
the teapot 3.37 M → 108 k triangles at 0.1 voxel).

Compete on rendering (D18). Bring mjurczyk's renderer (three-openvdb, MIT) in as the basis of our three.js
renderer, re-based on the sparse core, and lift its engine-independent parts into shared foundations that every
adapter uses.

- **Port plan:** [docs/dev/research/notes/R1-renderer-port.md](research/notes/R1-renderer-port.md) (done). His renderer is
  a froxel pipeline written in TSL; density is read in one place (`createVolumeNodes()`), by four materials.
- **Volume source interface:** the renderer reads density through one interface with two sources: the sparse
  `VDBGridPool` (ours) and dense `.wvdb` levels (his format, D14). Users of his renderer keep their assets.
- **Port in order (D24),** each step A/B-tested against his renderer at the pinned commit on the same asset
  (D11): 0 dense-source harness (needs K4.3 `.wvdb`) → 1 froxels with `'volume'` lighting → 2 sparse source +
  LOD A/B → 3 `'frame'` lighting → 4 phase + multiple scattering → 5 spectral → 6 mesh shadows + emission →
  7 level sets + points.
- **Sparse advantages:** HDDA empty-space skipping in the march (deferred since v1), and full-resolution hero
  assets with memory proportional to active voxels. The hard part is LOD: his shadow grid samples prefiltered
  mips, so the sparse source needs a coarse pyramid or node averages (A/B in Step 2).
- **Shared foundations:** the shading WGSL lives in `core` (engine-free), so later adapters (R6) and the
  owner's cloud system reuse it.
- Every ported file carries attribution; every departure gets a DIVERGES row.

**Exit gate** (timing items deferred to a quiet machine, D25): his demo scenes render on our sparse source within an agreed image-diff threshold of his output;
the WDAS quarter cloud runs at ≥ 60 fps at 1080p on the reference desktop **at a named quality preset** (v1's
104 fps used `stepSize=4`, `shadowSteps=4`; its quality preset ran at 16.8 fps); goldens per lighting mode; and
the A/B results are recorded.

## K4 — Tools and interop ✅

Done 2026-11-18 except owner-machine checks (K4.10, K4.15, K4.17: native OpenVDB/NanoVDB oracles; our `.wvdb` in his
`WVDBLoader`). Exit gate met: `bunny_cloud.vdb` parses (Blosc, tiles) and round-trips through the oracle; his `.wvdb`
files decode exactly; coarse-first `.nvdb` first paint 12.3 KiB on smoke (gate 14.8). Also: vector and point grids,
level-set inactive values/tiles, resample bake, collapse, hostile-input hardening throughout. K4.22a (2026-11-29): streamed `.wvdb` pages rebuild no frame kernel; the
sparse partial-grid counterpart is designed (K4.22a-c, after K3.2f-a).

CPU-side breadth, runnable in parallel from K0 since it touches no GPU code. His MIT `.vdb` reader is the
reference for parser coverage.

- Parser coverage: active tiles (fixes `bunny_cloud.vdb`), then vector grids, then point grids, then level-set
  specifics the K3 renderer needs.
- `.wvdb` read and write per spec v0.5 (D14), tracking his spec as it moves (points landed in his v0.25.0).
- A resample-to-resolution bake option.
- Coarse-first delivery for `.nvdb`: a low-resolution preview grid sent first.
- Keep uniform regions as tiles when quantizing, which closes the ~12% Fp8 size gap with `nanovdb_convert`.

**Exit gate:** `bunny_cloud.vdb` parses and round-trips through the CPU oracle; his committed `.wvdb` files
decode exactly per the spec; a `.wvdb` we write loads in his `WVDBLoader`; and the first paint of a streamed
`.nvdb` is no larger than his 14 KiB smoke preview.

## K5 — Release 0.1 ✅

`@pmndrs/vdb@0.1.0` published 2026-11-24 (manual first publish from 5328b27, tag `v0.1.0`; trusted publishing set up
for later releases). Docs live at https://pmndrs.github.io/vdb/ since 2026-11-24 (Pages deploys on every push to
`main`), linked both ways with the examples (K5.7 close-out). Exit gate met 2026-11-26: the examples are live at
https://pmndrs.github.io/vdb/examples/ (asset release `examples-assets-v1`, RELEASING §4). K5.3 cloud-system showcase moves
to after 0.1; the owner's release steps left (docs icon, docs.pmnd.rs PR, gallery licences, announce) are in RELEASING.

- Docs in pmndrs/docs MDX format, with compiled snippets (`docs:check`, as in bvh).
- Examples for raw WebGPU and three.js, plus the owner's cloud system as the showcase consumer.
- A CHANGELOG, and a manual release workflow using npm trusted publishing (the bvh and upscaler model).

**Exit gate:** `@pmndrs/vdb@0.1.0` published from `pmndrs/vdb`, with docs live and the examples linked.

## K6 — Renderer in the core (pure WebGPU) ✅

**Status 2026-11-27:** K6.0–K6.8 done (K6.1–K6.7, K6.9, K6.R/R1, K6.Q1, K6.3a, K7.1, K7.3): the core renders 'volume' and
'frame' lighting, environment, shadows both ways, emission, every multiple-scattering mode, spectral media and shadowed
ambient; `./three` is a thin adapter (TSL passes deleted) and the 0.2.0 API is in. **2026-11-27:** exit gate met (K6.10
gate review); the owner's defaults are set ('neural' with our K6.N weights, `ambientOcclusion` on: D35, D36); K6.4a,
K6.Q1a, K6.8a, K6.11, K6.11a, K6.S done. Open follow-ups: K6.Q1b, K6.11b, K6.Na, K6.S2, K6.Sa. **2026-11-29:** K6.Q1d done (D38 (1): `ambientPhase` 'dipole' the 'volume' default; 'frame' lighting's per-voxel dipole behind the internal `ambientPhaseFrame`, its default an owner question, K6.Q1d-a). **2026-11-30:** K6.Q1d-a done (D41: the dipole is the 'frame' default too, its targets allocated only while read; one internal `ambientPhase`). **2026-11-29:** K6.Nb
done ('neural' features at side-64 reaches on any grid, `mlpReach: 'world'`; trainer A/Bs found no better network; D38 (3)'s
WDAS fine-tune research); follow-ups K6.Nb-a/b/c. **2026-11-29:** K6.Nb2 done (K6.Nb-a/b/c: `VDBFrameMlp.extra: 'phase'` and a dual-lobe trainer, no network beats the 9.6 % criterion, the shipped weights stay; training cannot fix the absorbing bunny's overshoot; the WDAS fine-tune on the kernel's own features moves a held-out light by 10–14 points, an owner question); follow-ups K6.Nb2-b … e. K6.Nb2-b done (the absorbing bunny's 'neural' bias decomposed: the isotropic exit +14.5 %, the network's fluence +1 … +2 points, the shadow grid −8 … −23, the gather +2 … +3; no retrain can reach it; owner question K6.Nb2-b-a). K6.Nb2-d done (design note `design/K6-Nb2-d-dipole-neural.md`: an oracle with perfect moments rejects the dipole / one-output 'neural' exit, nothing built; the two-moment variant is an owner question, K6.Nb2-d-a). K6.R2 done (environment NEE + MIS in the reference, converged env / Mie references, LDR-FLIP in the report,
every group rerun after K6.3); follow-ups K6.R2-a (owner) … K6.R2-c; K6.R2-c done (misc-1129: FLIP (rect) is the V80
column, the band only in report.json; `--fromSaved` re-reports a run).
Timing A/Bs are deferred to K6.T (no quiet machine); nothing in K6 gates on speed. Issue #2 (stochastic density
lookups): step 1 in the reference renderer done (K6.S, ≈ 2× to equal error); step 2, the froxel slice march, built behind an A/B setting
(K6.S2; its Jensen bias measures +0.01 % (WDAS) to +0.08 % (smoke) of the image mean and temporal accumulation takes
its noise to 0.25 % rel. RMS; the default changes only after the GPU-time A/B on a quiet machine).

The froxel renderer, level-set tracer and points live in `./three` as TSL today. K6 moves them into the engine-free
core as WebGPU compute on 3D textures: the core takes the host's `GPUDevice`, records into the host's encoder and
allocates its own storage textures; cameras, lights, environment and shadow maps come in as plain data. Fragment
shaders remain only at host seams (the composite, level-set depth, points). `./three` becomes a thin adapter, and
other engines (R6: babylon, pixi) can follow. The goal is the best VDB renderer on the web: mjurczyk's renderer is a
benchmark and collaborator, not the spec.

- Each kernel has a CPU twin and a fail-before mutation (≤ 2 f16 ulp or a justified bound).
- Frames match the TSL path and his K3 captures within tolerance (a regression report); intentional improvements are
  listed in DIVERGES. K3 bit-identity is no longer a gate.
- A brute-force reference renderer (K6.R), later the pathtracer (P1), judges quality choices such as the
  multiple-scattering default.
- Shadows both ways: volumes on meshes (K6.5) and meshes on volumes (K6.5b).

**Exit gate:** a raw-WebGPU demo renders the WDAS cloud with 'frame' lighting, shadows both ways and emission without
importing three; `./three` draws through the core with the gates above and demo goldens explained; every core kernel
has CPU-twin parity; `test/boundaries.test.ts` still holds; the TSL passes are deleted.

## K7 — Upstream sync 🟨

**Status 2026-11-28:** K7.H (NanoVDB Half grids), K7.C (v14 codecs and parser, native v14 fixtures committed), K7.1,
K7.3, K7.5 (reference `PNanoVDB.h` at v14.0.0), K7.6 (upstream watch, not live yet), K7.C1 (`.nvdb` BLOSC writer, frames
byte-identical to native) and K7.H1 (Welford stats, Half sources, native root order) done; K7.2 superseded. Open: K7.4
(issue #1), K7.5a and K7.6a (owner), K7.7, K7.C4.

**Status 2026-11-29 (K7.4):** his v0.30 defaults measured as setting changes against our reference (owner decides K7.4,
[handoff](../archive/handoffs/K7-4.md)); his releases to v0.32.0 reviewed and the four mjurczyk pins bumped to v0.32.0 / 0.32.0
(follow-ups K7.15–K7.17); K7.8 (his PR #112) closed as research. He added an MIT LICENSE file (v0.32.0). Open: K7.4 (owner),
K7.4a–c, K7.12a, K7.13a, K7.14a, K7.14b, K7.15–K7.17. **2026-11-29 (K7.4b, K7.4c):** K7.4b closed (his 1D diffusion rule: no scattered light at albedo ≤ ~0.5, V228); K7.4c
built as the internal `msExit` A/B (V229), default unchanged (owner question K7.4c-b); follow-ups K7.4b-a, K7.4c-a
([handoff](../archive/handoffs/K7-4bc.md)). **2026-11-29 (misc-1129):** K7.17 (`.vdb` strings as UTF-8) and
K7.14b (the native-parity workflow fetches openvdb.org's explosion / waterfall, own cache) done.
**Status 2026-11-29 (K7.4a):** spectral 'neural' / 'mlp' run the network per channel (V232): a grey medium renders the
same with `spectral` on or off (the K7.4 report's 26–66-point spectral cost is gone), his coloured 'dark-smoke' bunny
'neural' −61.9 → +19.5 % bias ([handoff](../archive/handoffs/K7-4a.md)). Open: K7.4a-1 (owner: the spectral default, after
K6.T). **K7.4a-2 (2026-11-29):** the dark-smoke chromatic bias is the per-channel phase g under the isotropic exit
(K7.4c class), not the spectral path (spectral = grey per channel within 0.4 points); internal `msExit: 'hg-chroma'` (V255)
flattens it (7-group rgb spread 12.0 → 3.6 points) but overcorrects haze: owner K7.4a-2a ([handoff](../archive/handoffs/K7-4a-2.md)).
**Status 2026-11-29 (K7.4a-3):** spectral 'multi-scale' runs K7.3's lookup per channel (V260): no spectral mode falls back
to diffusion; grey media render byte-identical with `spectral` on or off; 'dark-smoke' bunny −61.9 → −57.9 % bias
([handoff](../archive/handoffs/K7-4a-3.md)). Also fixed a K7.16 release bug (spectral 'neural' mips re-made every update).
**Status 2026-11-29 (K7.15-16 branch):** K7.15 (the 'frame' sky marches only when read, V220) and K7.16 (frame textures of
turned-off features freed, V221) done; k6-frames byte-identical to main. Open: K7.15a (hardware probe run), K7.16a.
**2026-11-29 (K7.16a):** the froxel textures are freed after 120 updates with no visible volume in view (V245); frames
after re-creation equal a renderer that kept them; k6-frames byte-identical ([handoff](../archive/handoffs/K7-16a.md)).
**Status 2026-11-29 (K7-12-14 branch):** K7.12 (`segments: 'per-grid'`; native index reads verified, default unchanged:
owner question), K7.14 + K7.C4 (`Native parity` workflow, `blosc` and `stats` sections; merged manual-only, the weekly
schedule waits for the owner, K7.14a) and K7.13 (two upstream reports drafted with native repros, not filed) done.

Since 0.1 OpenVDB shipped 13.1, 13.2 and 14.0, and mjurczyk/openvdb 0.27–0.29 (research 2026-11-24, TASKS K7). The
NanoVDB file format and PNanoVDB layout are unchanged, but NanoVDB 13.2 added Half grids, Blosc is on by default in
NanoVDB builds, and v14 tightened point-attribute checks. His releases fixed volume shadows and post-processing and
added `'multi-scale'` multiple scattering; his new defaults stay out for now (issue #1, V67).

**Status 2026-11-30:** the default phase follows his dual-lobe (D39), `segments` stays `'one'` (D40), spectral 'multi-scale' and the 0.32.0 review are in. Against the exit gate: native v14 files read with native parity locally (`pnpm parity:native`) and his post-0.26 fixes are ported with tests; the two workflows that make it continuous have not run on GitHub yet: `Native parity` once by hand (#34) and the first scheduled `upstream-watch` run (Mondays 06:17 UTC). **The phase closes with those two runs.** Moved to 0.3.0: the spectral default (K7.4a-1, #29, after timing), the two upstream bug reports (K7.13a, #33) and the optional beam term (K7.4b-a, #25).

**Exit gate:** files written by native OpenVDB/NanoVDB 14 tools (a Half `.nvdb`, a Blosc `.nvdb`, a HalfGrid `.vdb`)
read and render here with native parity; his post-0.26 fixes ported with tests; an upstream watch opens an issue
when OpenVDB, NanoVDB or mjurczyk/openvdb release.

## P1 — Pathtracer integration ✅

**Status 2026-11-24:** planned from its code; starts when the pathtracer's volume phase closes. Our side first (P1.1–P1.6).

**Status 2026-11-28:** our side P1.1–P1.6 done ([handoff](../archive/handoffs/P1-ours.md)): the point-sample contract
holds on `vdb-smoke` (CPU and GPU), `vdbBrickMajorant` (with the pathtracer's own layout), the `majorant` profile
(`brick`, `global`, `nodeMax`, optional minima) with GPU parity, the lean reader (`read`/Float 3.1 KiB) and several
grids at one binding. Open on our side: the lean reader's timing A/B (P1.5a, owner) and the layout question V176
(P1.14). Next: the pathtracer rows P1.7–P1.9, P1.11, P1.13, then the P1.10 A/B.

**Status 2026-11-29:** the rest of our side done ([handoff](../archive/handoffs/P1-15-12.md)): P1.15, the GPU brick-majorant
builder (`pool.buildMajorant`, bit-equal to `vdbBrickMajorant` on every fixture, rebuilt on `replace`), and P1.12, the
optional B path (`vdbBrickAtlas`, bit-identical to its `buildBrickAtlas` on `vdb-smoke` and cloud256). The handoff carries
a step-by-step guide for the pathtracer rows (P1.7–P1.9, P1.11, P1.13) against its main `06488fa`. Open on our side:
P1.5a and P1.15b (timing). P1.15a done (misc-1129): on Metal the Fp8 / FpN bounds land 1 ulp low (fused decode), gated
at 1 ulp off SwiftShader; everything else bit-equal.

Owner-led on the pathtracer side (D19); our side builds what it needs in the core. Inputs read from pmndrs/pathtracer
on 2026-11-24 (`docs/internal/design/volumes-plan.md`, its V244/V308): its volume phase (V0–V6) is closing; it
renders grids from a dense texture or its own sparse brick atlas, with `global` and 8³ `brick` majorants (with
minima), one grid per kernel, compute only, at most 10 storage buffers per stage on Apple, and a ~50 KB kernel cap
for DXC. It imports only our `parseVdb` today, by path; 0.1.0 breaks nothing.

So NanoVDB has to earn its place in its kernel: several grids at one binding, direct `.nvdb`, Fp8/FpN compression,
multi-level sparsity. Build both (the rule) and A/B: NanoVDB in its kernel against our tools building its atlas.
Prerequisites on our side: the point-sample contract, a brick-majorant builder and the `majorant` profile (D22), and
the lean reader (K1.8), since our 19.8 KB `sample` module would push its media kernels past the DXC cap.

**Status 2026-11-30:** the pathtracer rows P1.7–P1.9 pass their gates in [pmndrs/pathtracer#73](https://github.com/pmndrs/pathtracer/pull/73) (`vol-vdb-smoke` from the NanoVDB asset: 4096 spp relMSE vs pbrt 3.74e-5 global, 3.83e-5 bricks, one storage binding), P1.10's counters are in and the majorant A/B is recorded as D43, P1.16 cut a lean lookup to 11–14 pool words and P1.17 fixed the guide. **The PR merged on 2026-11-30 (`a400163`): the exit gate is met and the phase is closed.** Moved to 0.3.0: the timing half of P1.10 (#42), P1.5a and P1.15b (#7), the npm dependency bump after 0.2.0 is published (P1.11, #43) and the Windows compile check (P1.13, #44).

**Exit gate:** `vol-vdb-smoke` through `@pmndrs/vdb` agrees with the pbrt-v4 reference at the noise floor (4096 spp
relMSE ≤ 4.84e-5) with exactly one storage binding for grid data, behind a setting next to its dense path; the
majorant A/B recorded in DECISIONS.

## Later

- **Other adapters** (R6): babylon, pixi, on the K6 core passes.

## Research track (R)

Work that is not on the critical path. Each item ends in a written note in `research/`, a DECISIONS entry, or a
promotion into a K phase.

| ID | Item | Status | Feeds |
|---|---|---|---|
| R1 | Port plan for mjurczyk's renderer | ✅ 2026-11-18: [docs/dev/research/notes/R1-renderer-port.md](research/notes/R1-renderer-port.md), pinned at `75e7345` (v0.26.0) | K3 |
| R2 | WDAS perf on hardware | ✅ 2026-07-12: 103.96 fps at 1080p with `stepSize=4`, `shadowSteps=4`; table in `docs/archive/handoffs/PHASE-3.md` | K3 gate |
| R3 | `nanovdb_convert` parity on a native machine | ✅ 2026-07-12: strict FLOAT/FP8 parity on all four pinned sources (`pnpm parity:native`) | K4 |
| R4 | The companion service and its browser successors (D6; v1 phases 6b and 9) | ⬜ | later |
| R5 | WASM escalation: not triggered (D3). Keep watch only. | — | — |
| R6 | Other adapters: babylon, pixi (upscaler and bvh precedent) | ⬜ | after K5 |
| R7 | Bindless and texture-table grids, once a portable WebGPU feature exists | ⬜ | pathtracer |
| R8 | PicoVDB: re-evaluate on the D16 triggers | — | — |
| R9 | Retest the v1 sandbox workarounds on hardware | ✅ 2026-07-12: direct presentation, stock 3D texture and no-shim lanes pass (`pnpm hardware:perf`) | K2 |
| R10 | Bring mjurczyk into the project: outreach, the `.nvdb` loader PR offer, the CIE table. He added the LICENSE file himself (v0.32.0). His neural weights are no longer shipped (D36). Message drafted in the [K7.4 handoff](../archive/handoffs/K7-4.md) §5 | ⬜ owner | K3 |
