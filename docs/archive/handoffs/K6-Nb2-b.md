# K6.Nb2-b: the absorbing bunny's 'neural' bias, decomposed (issue #14)

Branch `worktree-agent-a4a4a47b724df13aa`, from main `dd16164`. Research only: no library source, kernel, network or default
changed. No timings (D38 (4)). His bunny (`fixtures/k3/bunny_cloud.wvdb`) is used for EVALUATION ONLY: nothing was trained on
it and nothing derived from it is committed beyond the numbers here (D35 (2)). GPU work (four stack dumps, two report runs) ran
on installed Chrome headless ("apple metal-3") from a frozen copy under the GPU lock, port 5422 (5420, the brief's port, was
held by another agent's Vite); CPU work at 8 workers, machine load 80–165 from other sessions.

**Verdict: the network is not the absorbing bunny's problem.** Against the full medium the shipped network's scattered light
at the voxels the frame reads is +2.2 % (side 64) / +4.0 % (adaptive side 96) on the dual-lobe bunny, +1.1 / +2.1 points of
the frame. The frame's bias is the isotropic exit (+14.5 % with a PERFECT fluence, dual-lobe; +175.8 % HG) minus what the
shadow grid takes away (its box-filtered medium darkens the lit skin: direct −31 % at 64, −12 % at 96), plus a small gather
residual. At 64 the grid hides the exit (−5.3 %); at 96 it shows (+11.6 %). K6-Nb §2 point 3 read the +11.6 % as "the
network's overshoot"; it is the exit's.

## 1. Method

`scripts/k6/neural/bunny-decompose.mjs` (new, ours, research), in three steps:

1. **dump** (Metal, GPU lock): `k6-scene ?dumpFeatures=1` renders the scene once ('frame' lighting, 'neural', AO on) and reads
   back the kernel's last cascade (extinction, absorption), the feature mips and, new in this task, every cascade's box and the
   sun slot's (direct, total) of the grey transmittance stack (`features.cascades`: target 4c + 2 x, target 4c z). The bunny
   gets ONE cascade at 64 (voxel 1 world unit, ~3 texels) and at the adaptive side (`shadowResMax=256` → 96, voxel 0.5).
2. **targets** (CPU): `dipole-oracle.mjs --positions` (new flag: each sample's first-collision point) gives the report
   camera's collisions in the full medium; every stack voxel a trilinear lookup of the gather touches there (the gather's
   cascade pick and edge blend, `vdbFrameSampleShadows`) is traced in the FULL medium with the oracle's tracer: the scattered
   fluence over the voxel's cell (start points ∝ σ, as `scene-finetune.mjs targets`), at its centre, with the training phase
   (HG 0.8), and the exact direct transmittance at the centre. `gridtargets` adds the trainer's own target (`trace.mjs`, ratio
   NEE) in the dumped grid medium with the scene phase and HG 0.8, and the grid medium's direct by trace.mjs's fine quadrature.
   6864 voxels at 64, 23693 at 96; 512 paths per full-medium target, 256 per grid-medium one.
3. **table**: every column is a frame bias in the oracle's sense, Σ (ss + MS) / Σ (ss + α E) − 1 over the 8365 collisions
   (320 × 180 rays, 512 paths each way, seed 1: K6.Nb2-d's records, reproduced to the digit), replacing one term at a time with
   what the frame has: the fluence per voxel interpolated as the gather does, the grid-medium target, its phase, the kernel's
   read-back total − direct, the kernel's direct. The report's frame minus the last column is the residual (the froxel
   gather: its lit point, the view integration, f16).

Checks: the oracle's single-scattering share is the reference's to 0.1 point (59.3 / 59.2 % dual-lobe, 45.6 / 45.5 % HG:
`reference single scattering` row vs MS), so its columns compare directly with report rows; the CPU network on the dumped
inputs (`features.mjs`) equals the kernel's stack within 0.10–0.13 % (scattered) and 0.03–0.04 % (direct), read-weighted; the
grid mass equals the full medium's (20 944 vs 21 003 / 20 930); error bars of the columns from 8 interleaved subsets:
±0.1–0.5 points dual-lobe, ±1–2 HG; independent seed 2 of the oracle: iso +14.1 % (seed 1 +14.5 %).

## 2. The decomposition (frame bias, points; the report's frames from this tree, 1280 × 720)

| term | dual-lobe, 64 | dual-lobe, 96 | HG 0.8, 64 | HG 0.8, 96 |
|---|---|---|---|---|
| **exit**: the isotropic exit with a perfect fluence at x (oracle iso) | **+14.5** | **+14.5** | **+175.8** | **+175.8** |
| grid: the fluence held per stack voxel (full-medium cell targets), the gather's lookup | −6.5 | −2.4 | −21.2 | −8.1 |
| network: the grid medium in its target (scene phase) | +1.8 | +1.5 | +14.3 | +10.2 |
| network: the training phase (HG 0.8) | −0.3 | −2.1 | −0.3 ¹ | +0.3 ¹ |
| network: its fit (the kernel's total − direct vs its own target) | −0.4 | +2.7 | −1.7 | +11.9 |
| **network fluence error** (the three above: kernel vs full-medium targets) | **+1.1** | **+2.1** | **+12.3** | **+22.4** |
| grid: the stack's direct (the march) for the exact single scattering | −16.0 | −5.5 | −12.0 | −4.1 |
| **grid total** (fluence lookup + direct) | **−22.5** | **−7.9** | **−33.2** | **−12.2** |
| **residual** (gather: report frame − the last oracle column) | **+1.7** | **+2.8** | **+12.9** | **+20.3** |
| **the report's frame ('neural', AO on)** | **−5.3** | **+11.6** | **+167.9** | **+206.3** |
| report: frame ms off vs the single-scattering reference | −28.1 | −11.5 | −20.0 | −3.6 |

¹ The scene phase IS the training phase: these two are noise (two random streams of the same estimate).

Reading it:

1. **Dual-lobe, adaptive side: the +11.6 % is the exit.** A perfect fluence through the isotropic exit gives +14.5 %; the
   network adds +2.1 points, the grid takes 7.9, the gather adds 2.8. The statement K6.Nb2-d made for HG ("iso with a perfect
   fluence reproduces the frame") holds for the dual-lobe absorbing bunny at the adaptive side (+14.5 against +11.6) and for HG
   at both sides (+175.8 against +167.9 / +206.3), not for dual-lobe at 64, where the grid hides it.
2. **Side 64: two grid errors cancel the exit.** The shadow grid reads the dense texture box-filtered at ~3 texels a voxel; its
   medium has the full mass but puts extinction in front of the lit skin: the direct at lit voxels is −31 % (grid medium with a
   fine quadrature −31.7 %, the kernel's march −30.1 %: the march is not the cause), so single scattering is −27 % (the
   report's ms-off row: −28.1 %). Interpolating the exact centre transmittance instead would give +5 % (the convex
   exponential between voxel centres). The per-voxel fluence lookup takes another 6.5 points (voxel cells straddle the lit
   skin). At 96 both shrink (direct −12 %, lookup −2.4).
3. **The network fits its own target.** At 64 the kernel is −0.8 % (dual-lobe) / −0.7 % (HG) from the trainer's target at the
   read voxels (read-weighted). At 96 it is +5.2 / +5.1 %, all of it on the lit face (+10.3 / +10.4 %; deeper voxels −2 … −19 %):
   the 'world' reach feeds side-64 features to voxels half the size, and the lit-face voxel centres sit closer to the surface
   than any side-64 voxel did. That is the one network term that grows with the side (+2.7 points dual-lobe, +11.9 HG).
4. **The grid-medium target is above the full medium at the lit face** (+7.1 / +3.7 % at 64 / 96 dual-lobe; +12.6 / +5.6 % HG):
   the trainer's own target, not the fit, carries this part; a network trained on finer media would not see it on the bunny.
5. **Training-side fixes cannot reach the bias**: removing the network's whole error moves the dual-lobe frame by 1–2 points
   (K6.Nb-b's four retrains moved it by 1–3, in both directions). The exit (K6.Nb2-d-a's two-moment fit gives +0.1 % on this
   scene in the oracle; K7.4c's 'hg' model −4.8 %; the frame's 'hg' exit row −12.9 % at 96) and the grid's side are the levers.

## 3. Per voxel (the kernel's total − direct vs the full-medium cell target, read-weighted)

Dual-lobe (HG in the logs; same shape):

| class (τ the exact direct depth at the centre) | read share 64 / 96 % | bias 64 % | bias 96 % | median rel. err 64 / 96 % | fit vs own target 64 / 96 % |
|---|---|---|---|---|---|
| all | 100 / 100 | +2.2 | +4.0 | −0.6 / +4.8 | −0.8 / +5.2 |
| τ < 1 (lit face) | 57.0 / 57.6 | +2.2 | +2.8 | −2.5 / +3.8 | +0.5 / +10.3 |
| 1 ≤ τ < 3 | 25.5 / 28.4 | +5.9 | +6.9 | +6.7 / +7.4 | −2.4 / −2.1 |
| 3 ≤ τ < 6 | 10.5 / 9.5 | −10.5 | +4.0 | −1.3 / +4.9 | −7.0 / −6.7 |
| τ ≥ 6 (the march limit) | 7.0 / 4.5 | −25.6 | −12.3 | +0.6 / +6.1 | −21.0 / −16.6 |
| empty cell | 0.5 / 0.8 | +23.8 | +32.9 | +2.9 / +24.2 | +8.5 / +51.5 |

The bunny's albedo is 0.5 everywhere it has density (one albedo class: the network's albedo input is √0.5 wherever mip 1 has
extinction). Per-voxel target noise is 14–25 % (512 paths), unbiased; the class biases average thousands of voxels. The
full-medium HG 0.8 field is −10 % / +6 … +20 % against the dual-lobe one at the lit face / in depth (HG pushes light
deeper); at the lit face the network sits +13.5 % over that HG field and +2.2 % over the dual-lobe truth (the phase's and the
grid medium's terms of §2 nearly cancel).

## 4. Owner question (K6.Nb2-b-a)

**Judge 'neural' networks against the perfect-fluence baseline, not against 0, on groups the exit dominates?** Suggestion:
yes for the gate's dense / forward-peaked groups (the absorbing bunny, the HG groups): report the oracle's 'iso' column beside
each 'neural' row (it is a CPU run per scene, ~1 min on the bunny) and score a network by its distance to that baseline, or
drop those groups from the mean |bias| criterion until the exit (K6.Nb2-d-a) and the phase default (issue #1) are settled.
- Pros: the absorbing bunny groups (+11.6 … +15.5 % at the adaptive side, K6-Nb2 §2) carry a +14.5 % exit error no network can
  remove; four retrains (K6.Nb-b) chased it. The decomposition costs one dump per scene and minutes of CPU.
- Cons: the gate then trusts the oracle's camera and single-collision estimate (validated on these groups only: SS share
  within 0.1 point); WDAS and smoke need their own oracle runs; it hides a real network error that happens to share the
  exit's sign.
- Test that settles it: run the decomposition on the other 'neural' gate groups (WDAS, smoke, the thin bunny; WDAS at its
  adaptive side 80) and check the network term stays within ±3 points everywhere; then the criterion change is safe.

## 5. Files

| piece | where |
|---|---|
| decomposition | `scripts/k6/neural/bunny-decompose.mjs` (new: `dump`, `targets`, `gridtargets`, `table`; reads `packages/vdb/dist`, so `pnpm build` first) |
| oracle positions | `scripts/k6/neural/dipole-oracle.mjs --positions` (each sample's collision point, `<scene>-s<seed>-p<paths>.pos.bin`; records unchanged) |
| harness | `examples/src/harness/k6-scene.ts` `?dumpFeatures=1` also reads every cascade's box and the first slot's (direct, total) (`features.cascades`, grey stacks only); `readPairs` takes the two channels |
| docs | TASKS K6.Nb2-b ✅ and K6.Nb2-b-a (owner, issue TODO); PHASES K6 status; CLAUDE.md Traps (3). No DIVERGES row (nothing departs from a source), no CHANGELOG entry (no library change), no api-surface, size or THIRD_PARTY change |

Artifacts (git-ignored, derived from his asset: never committed): `artifacts/k6-neural/decompose/*-{dump,targets}.json`.

## 6. Gates

| gate | result |
|---|---|
| `pnpm typecheck` | 0 |
| `pnpm docs:check` | 54 blocks match |
| `pnpm wgsl:size` | 464 variants match (nothing moved) |
| `pnpm test` (`npx vitest run --maxWorkers=8`, load ~90) | 114 / 129 files, 2877 passed, 26 failed, 24 skipped, every failure a timeout; the 15 files again with `--testTimeout 120000`: 14 pass, left `vdb-samples-k42` waterfall (9.5 M points) on its own 60 s timeout (92 s alone at load 69). No source under `packages/vdb/src` changed |

No e2e: the harness change is behind `?dumpFeatures=1`, exercised by the four Metal dumps (the report's frames of the same tree
match K6-Nb2's: −5.3 / +11.6 / +167.9 %).

## 7. Reproduce

```
pnpm install --frozen-lockfile --ignore-scripts && pnpm build
O=<scratch>/oracle
node scripts/k6/neural/dipole-oracle.mjs --scenes=bunny-absorbing,bunny-absorbing-hg --size=320x180 --paths=512 --workers=8 --seed=1 --positions --out=$O
# frozen copy, GPU lock, a Vite of its own (examples: npx vite --port <p>):
node scripts/k6/neural/bunny-decompose.mjs dump --base=http://127.0.0.1:<p> --scene=bunny-absorbing --label=bunny-absorbing-64
node scripts/k6/neural/bunny-decompose.mjs dump --base=… --scene=bunny-absorbing --label=bunny-absorbing-a256 --query=shadowResMax=256
#   (and bunny-absorbing-hg → bunny-absorbing-hg-64 / -a256); copy artifacts/k6-neural/decompose/*-dump.json to the worktree
node scripts/k6/neural/bunny-decompose.mjs targets --label=bunny-absorbing-64 --oracle=$O --seed=1 --paths=512 --workers=8
node scripts/k6/neural/bunny-decompose.mjs gridtargets --label=bunny-absorbing-64 --paths=256 --workers=8
node scripts/k6/neural/bunny-decompose.mjs table --label=bunny-absorbing-64 --frame=-5.3
# report rows: reference-report.mjs --headless --groups=bunny-absorbing,k74-bunny-absorbing-hg,k74-bunny-absorbing \
#   --rows='ms (off|neural)' --query='ao=1[&shadowResMax=256]' --reuse   (references seeded from K6.Nb2's refrun)
```

Costs at load 80–165, 8 workers: the oracle ~1 min per scene; targets 4–10 min (64 / 96); grid targets < 1 min; a dump ~1 min.
Logs and tables: `/private/tmp/claude-502/-Users-dex-Developer-WebVDB/4b7267dd-5f7e-441d-93ef-9cafe6e20d24/scratchpad/K6.Nb2-b/`
(`table-*.md`, `reports/`, `oracle/`). Not committed.

## 8. What is left

- K6.Nb2-b-a (owner): the gate against the perfect-fluence baseline (§4).
- The levers for the absorbing bunny are the exit (K6.Nb2-d-a, issue #45) and the phase default (issue #1), and the grid side
  for its single scattering at 64 (K6.Q1b's adaptive grid); not a retrain.
