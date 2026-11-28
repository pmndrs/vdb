# K6.Nb: grid-independent 'neural' features, trainer A/Bs, and the WDAS fine-tune research (D38 (3))

Branch `worktree-agent-a5ff044cd319c22b8`, from main `1623286`. Quality only, no timings (D25, D38 (4)): other agents
kept the machine at load averages 55–225 on 18 cores the whole time, so the trainer runs are smaller than K6.N's (§2).
References and frames: installed Chrome headless on the owner's Mac (adapter "apple metal-3") from a frozen copy
(`scratchpad/K6.Nb/refrun`, port 5354), reusing K6.Na's reference renders (`--target=0.04 --budget=200`; the grey reference
page has not changed since); e2e on SwiftShader (worktree port 5353; before / after copies 5355 / 5356 / 5357).

## 1. Grid-independent features: `mlpReach` (K6-Na §7 option 1)

### What was built

| piece | where | what |
|---|---|---|
| the reach | `tools/frame/mlp.ts` `vdbFrameMlpReach(mode, extent, voxel)` | `'grid'` (his): unit h = the last cascade's largest voxel side, shift 0. `'world'`: unit = the largest voxel side the last cascade WOULD have at side 64 over the same casters' box (`vdbFrameGridCascades`' rule 2^⌈log2(extent / 63)⌉), shift = log2(unit / h), an integer (both voxels are powers of two). |
| the twin | `vdbFrameMlpInputs(…, shift)` | feature level k reads mip level max(k + shift, 0) at reach unit · 2^k (the albedo input at level 1 + shift). |
| the kernel | `core/frame/wgsl/lighting.ts` | `VdbFrameMlp.reach: vec4f` (unit, shift) after the layer table (`VDB_FRAME_MLP_REACH_OFFSET` 144); `vdbFrameNeuralLevel(k)`; the reach replaces `vdbFrameNeuralUnit()` (h from `gridVoxel`). Both evaluators (generic, packed) share the feature code. |
| the mips | `vdbFrameMlpMipSizes` | the chain runs to one voxel, at most 8 mips (K6.N: 5). Mips 0–4, so feature levels 0–5, are unchanged; at side 128 'world' reads level 6. |
| the plumbing | `scattering.ts` (writes the reach when it moves; in the transmittance signature), `renderer.ts` (the casters' box size) | the reach is 16 bytes of the existing shape uniform: no new binding (D10), no frame-uniform change. |
| the setting | `VDBFrameInternalSettings.mlpReach: 'grid' \| 'world'`, **default `'world'`** (after the A/B below) | internal (no public API change). At side 64, the default `shadowResolution` with `shadowResolutionMax` 0, both give the same numbers. |
| harness | `?mlpReach=world` (k6-core, k3-frame, k6-scene); `?mlpUrl=/fixtures/<x>.tza` and `&mlpExtra=g` (k3-frame, k6-scene: trainer A/B and research weights) | k6-core twin computes the reach from the casters' boxes itself and warns if the renderer's differs; mutations `mlp-reach` (twin uses the other mode), `wgsl-mlp-reach` (kernel drops the shift). Without `?mlpReach` the k6-core probes set `'grid'` (the K6.3 rows as they were). |

Option 2 (a side input + retrain) was built in the trainer only (`--side=mixed`, `--extra=side|side-blob`), as a CPU A/B
against option 1 (§2): it needs a 3 L + 3 input layout in the core, which is worth building only if it wins.

### Evidence

**CPU-twin parity with fail-before (SwiftShader).** `WEBVDB_E2E_PORT=5357 npx playwright test e2e/k6-core.spec.ts -g "K6.3
probe: frame, '(mlp|neural)'"`: 9 passed (the final tree, frozen copy, port 5357; 7 before the 'g' rows of §2). The new
rows run R = 16 (shift −2, a quarter-voxel reach):

| row | grid / mips / transmittance / frame (max f16 ulp, over) | mutations (values over the bar) |
|---|---|---|
| `?probe=frame&ms=mlp&mlpReach=world` | 0.50 / 0.50 / 0.50 / 0.69, 0 over (585 mip values: the chain to 1³) | `mlp-reach` 2598 / 16384, `wgsl-mlp-reach` 2591 / 16384 |
| `?probe=frame&ms=neural&mlpReach=world&mlpRuntime=packed&source=sparse&groups=2` | 0.80 / 0.50 / 0.50 / 1.64, 0 over | `mlp-reach` 1734 / 16384 |
| `?probe=frame&ms=mlp&mlpReach=world&mlpExtra=g` (§2: an `extra: 'g'` network) | 0.50 / 0.50 / 0.50 / 0.57, 0 over | `mlp-g` 2543 / 16384, `wgsl-mlp-g` 2573 / 16384 |
| `?probe=frame&ms=mlp&mlpExtra=g&mlpRuntime=packed&phase=henyey-greenstein` | 0.50 / 0.50 / 0.50 / 0.76, 0 over | `mlp-g` 2418 / 16384 |

The five K6.3 / K6.Na MLP rows (generic and packed, dense and sparse) pass as before. Unit tests: `frame-mlp.test.ts` (the
chain sizes, the reach at sides 16–256, the level and reach of each feature) and `frame-neural-train.test.ts` (the
trainer's 'world' features = the core twin's at sides 32 and 128; the grid reach differs at > 20 / 30 points). Code
mutations, each run against both files (`scratchpad/K6.Nb/mutate.sh`):

| mutation | tests failed (of the 10 in both files before the 'g' test) |
|---|---|
| the twin ignores the shift (`level = k`) | 2 |
| reference side 65 instead of 64 | 1 |
| the mip chain capped at 5 (K6.N) | 1 |
| the trainer's albedo feature at level 1 (not 1 + shift) | 1 |

**'neural' bias against the path-traced reference** (`scripts/k6/reference-report.mjs`, the 16 K6.N groups, AO on,
`--rows=neural`; cells "luminance bias / median relative error" %; the grid side each row used is in the logs: 64, the
adaptive rule's 80 (WDAS) / 96 (bunny) / 64 (smoke), or 128; `node scripts/k6/neural/reach-table.mjs <label>=<report.json>…`):

| group | 64 (both) | adaptive, grid | adaptive, world | 128, grid | 128, world |
|---|---|---|---|---|---|
| frame | -5.9 / 24.6 | -9.6 / 28.2 | -1.4 / 24.9 | -9.4 / 27.9 | -3.1 / 24.3 |
| mie | 3.0 / 23.9 | -2.4 / 26.0 | 7.0 / 27.0 | -2.2 / 26.0 | 5.1 / 27.7 |
| mie-rgb | 3.3 / 23.7 | -2.1 / 26.9 | 7.3 / 26.5 | -1.9 / 26.6 | 5.4 / 25.0 |
| env | 14.2 / 60.9 | 14.7 / 59.3 | 14.7 / 59.3 | 14.7 / 59.3 | 14.7 / 59.3 |
| wdas | -31.5 / 33.0 | -31.6 / 33.7 | **-23.4 / 28.1** | -32.0 / 33.1 | **-24.6 / 27.6** |
| wdas-ambient | -25.4 / 27.5 | -25.5 / 27.8 | -18.8 / 23.3 | -25.9 / 27.3 | -19.7 / 22.9 |
| smoke | -2.0 / 18.4 | -2.0 / 18.4 | -2.0 / 18.4 | -10.0 / 15.5 | 0.4 / 18.3 |
| smoke-ambient | -1.2 / 12.9 | -1.2 / 12.9 | -1.2 / 12.9 | -7.1 / 10.6 | 0.6 / 12.7 |
| bunny-absorbing | -5.2 / 12.6 | 8.3 / 11.0 | 11.6 / 13.3 | 8.4 / 10.9 | 14.1 / 15.1 |
| bunny-absorbing-ambient | -2.5 / 11.5 | 12.8 / 13.5 | 15.5 / 15.8 | 12.8 / 13.5 | 17.5 / 17.4 |
| bunny-thin | 9.1 / 11.0 | 9.1 / 11.0 | 9.1 / 11.0 | 3.8 / 8.6 | 9.2 / 11.2 |
| bunny-thin-ambient | 5.4 / 7.0 | 5.4 / 7.0 | 5.4 / 7.0 | 2.2 / 5.4 | 5.5 / 7.1 |
| bunny-point | 23.6 / 32.7 | 23.6 / 32.7 | 23.6 / 32.7 | 17.1 / 27.0 | 22.6 / 31.7 |
| smoke-hemi | -1.2 / 15.4 | -1.2 / 15.4 | -1.2 / 15.4 | -7.9 / 12.5 | 0.8 / 15.1 |
| wdas-probe | -23.3 / 25.9 | -23.4 / 26.6 | -17.3 / 22.6 | -23.7 / 26.0 | -18.2 / 22.0 |
| bunny-absorbing-hemi | -3.2 / 11.6 | 11.5 / 12.4 | 14.5 / 15.1 | 11.6 / 12.5 | 16.7 / 16.7 |
| **mean \|bias\| / mean median** | **10.0 / 22.0** | 11.5 / 22.7 | **10.9 / 22.1** | 11.9 / 21.4 | **11.1 / 22.1** |

The side-64 rows of both modes are identical in every metric (K6.Na's 10.0 % reproduced: the reused references and this
tree agree to the printed digit).

Reading it:

1. **'world' makes the network's term side-independent where the grid's single scattering does not move.** Smoke at 128:
   'grid' −10.0 %, 'world' +0.4 % (64: −2.0 %); the thin bunny at 128: 'grid' +3.8 %, 'world' +9.2 % (64: +9.1 %): 'world'
   gives the side-64 answer at another side, which is what a side-independent input does, right or wrong.
2. **'world' wins the A/B at both other sides** (mean |bias| 10.9 against 11.5, 11.1 against 11.9) and **moves WDAS by
   8 points** (−31.5 → −23.4 %; medians 33 → 28 %). Not from the side alone: at 64 WDAS's last cascade has voxels (8, 8, 16)
   (an anisotropic box: 415 × 282 × 511 world units), so the network reads anisotropic mip boxes, which training never
   showed it (the procedural boxes give cubic voxels at 64); at 80 the voxels are 8³ and 'world' reads cubic 16³ boxes.
3. **Neither mode meets 10.0 % at the adaptive side or 128.** What is left is the dense absorbing bunny (+8 … +17.5 %) and
   the Mie rows: at 64 its 'neural' −5 % was two errors cancelling (K6.Q1b: the grid's single scattering −28 % under an MLP
   overshoot); a finer grid fixes the single scattering, and the network's overshoot shows. With 'world' the overshoot is
   the side-64 network's own (14 % at 128), so the fix is the network (§2: the finer-medium target), not the reach.
4. Default: `'world'` (identical at the default side 64; better at 80–128). The 10.0 % criterion at the adaptive side is an
   owner question (§5).

**Frames** (`e2e/k6-frames.spec.ts`, SwiftShader): before = `git archive 1623286` + its own install (port 5355), after = a
frozen copy of this branch with the `'world'` default (port 5356), each warmed with one frame: **107 / 107 frames
identical (max 0/255)**, 91 tests passed. Every 'neural' frame in the set renders at side 64 (the Step 3 side-160 scene is
diffusion), so 'neural' frames are identical too; the side-128 / adaptive frames are the report rows above.

## 2. Training follow-ups (A/Bs on a fresh seed)

Every A/B trains our trainer as is (60 epochs, seed 12345, the K6.N loss and schedule) on datasets of the same scene count
and is judged on a FRESH seed (seed 2, never trained on), `eval.mjs`: relative mean absolute error / relative bias (%). The
fresh-seed sets: 300 scenes × 300 voxels at side 64 with low-noise targets (`--paths=64,2048,0.04`: noise 7.4 %), and the
first 120 of those scenes at sides 32, 96, 128 (`--paths=32,512,0.08`: noise 14 %; 96 and 128 give the same voxel, 1/32 of a
2-unit box, as K6.Q1b found), and 150 scenes with random g. The machine's load (up to 300) made K6.N-size runs (3000 scenes)
impossible: the A/Bs use 200–600 scenes, so compare columns within a table, not with the shipped network (3000 scenes:
20.2 % / −2.4 % on the side-64 set). Commands are in §7.

**(a) Grid independence on the CPU** (the shipped network, each side against the target traced in that side's grid medium;
option 2 = networks trained on 400 mixed-side scenes, `--side=mixed`):

| side | shipped, 'grid' | shipped, 'world' | trained mixed: 'world' | 'grid' | 'grid' + side input (raw) | 'grid' + side input (one-blob) |
|---|---|---|---|---|---|---|
| 32 | 29.1 / −2.3 | 29.3 / −3.3 | 30.1 / −3.7 | 28.5 / +4.3 | 27.3 / −0.3 | 27.8 / −0.4 |
| 64 | 21.1 / −3.8 | 21.1 / −3.8 | 23.4 / −2.9 | 24.4 / +0.1 | 24.3 / −3.3 | 24.8 / −1.3 |
| 96, 128 | 30.0 / **−13.0** | 28.6 / **+3.9** | 28.4 / +1.4 | 28.4 / −4.3 | 28.0 / −1.2 | 28.3 / +0.9 |

'world' removes the shipped network's −13 % at the finer sides without a retrain. A side input (option 2) trained across sides
is a little better again (bias within −3.3 … −0.3 %, error 0.4–3 points lower than 'world' trained on the same data at 32 and
128, 1 point worse at 64): **not worth a 3 L + 3 core layout and a retrain now**; the input spec is in the trainer
(`--extra=side|side-blob`) if a retrain happens for another reason.

**(b) An anisotropy input** (`--g=random`: HG g uniform in [−0.5, 0.95] per scene; 600 scenes; the input is g raw or a
4-bin one-blob):

| set | shipped (g 0.8 only, 3000 scenes) | no g input | g raw | g one-blob |
|---|---|---|---|---|
| fresh random-g set, all | 39.2 / −2.3 | 31.5 / −2.0 | **28.7 / −0.8** | 30.0 / −0.5 |
| g < 0 | 46.6 / −0.9 | 30.9 / −1.4 | 28.4 / −0.9 | 29.7 / −2.8 |
| g 0.75–0.85 | 25.1 / −1.0 | 37.6 / +0.9 | 27.0 / +3.5 | 29.6 / +8.0 |
| fresh side-64 set (g 0.8) | 20.2 / −2.4 | 32.5 / −1.7 | 23.4 / −0.1 (600-scene g-0.8 net: 21.3 / −1.9) | 25.0 / +6.7 |

On single-lobe media one network does serve every g (28.7 % against 31.5 % without the input), and raw beats one-blob. **But the
reference report rejects it:** the scenes use the dual-lobe phase (0.8, −0.3, 0.2), whose mean cosine (0.58) is what the
input gets, and the g network reads mean |bias| 12.0 % (smoke +15.7 %, Mie +9 %, WDAS −24.2 %) against 10.0 % for a no-g
network trained on the same 600 scenes (`base600`: 10.0 %, the shipped 10.0 %). A mean cosine does not describe a dual-lobe
medium's multiple scattering the way the network learned single lobes. **No retrain.** Built anyway, as data (D10: no new
binding): `VDBFrameMlp.extra: 'g'` (EXPERIMENTAL like `mlp`): the core feeds `vdbFrameMlpPhaseG` (the phase's mean cosine,
`vdbFramePhaseLobes`) as input 3 L + 2 through the reach uniform's z, w; twin, probes and two mutations as above;
`to-tza.mjs --json=` writes a trainer network as `.tza`. The default network has no extra input. The next step, if wanted:
train on random dual-lobe phases with (g₁, g₂, w) inputs (K6.Nb-a).

**(c) Weight EMA** (NRC, decay 0.999 per step, bias-corrected; 600 scenes): 21.3 % / −1.3 % against 21.3 % / −1.9 % without:
**no gain** (the cosine schedule already anneals to 5e-5). Not kept as a default; `--ema=` stays an option.

**(d) Lower-noise targets** (200 scenes each; work in tracer + feature lookups, counted by the generator):

| target | relative std. error of a target | work (lookups) | fresh side-64 set |
|---|---|---|---|
| K6.N (16–128 paths, 15 %) | 32 % | ≈ 1.9 G | 23.0 / −1.9 |
| more paths (16–512, 7.5 %) | 17.5 % | 7.6 G (3.9×) | 23.1 / −1.5 |
| NRC-style bootstrap: paths end at the first collision with our network's fluence, taken as isotropic (16–512, 5 %) | **7.5 %** | 1.9 G + 44 M network evaluations | 23.4 / −3.4 |

The bootstrap cuts the target noise 4× at the K6.N cost and biases the mean target by −0.5 % (0.378 against 0.380), yet no
target variant trains a better network: the fit is not noise-limited (K6.N's relative loss averages the noise out), and the
bootstrap passes its network's error on (−1.5 points of bias). **No retrain.**

**(e) A finer-medium target** (`--target-side=128`: features from the 64³ grid, the target traced in the same medium on a 128³
grid; 300 scenes): side 64 24.2 / −8.5 against 22.9 / −2.1; sides 96 / 128 ('world') 33.6 / −15.8 against 33.5 / −8.0; side 32
29.9 / −3.3 against 29.9 / +4.9. The finer medium holds less scattered light at a voxel centre (−6 … −8 %) and the 128
targets at side 128 are not matched better: **no gain**. (The 300-scene nets differ from the shipped one by up to 11 points
at side 128, so small runs only rank variants.)

**Verdict for §2: no variant wins, the shipped weights stay** (D35 (2) holds: nothing was retrained). What helps at other
sides is the reach (§1), not a retrain.

## 3. D38 (3): per-scene fine-tuning on the CPU against the full-resolution WDAS cloud

`node --max-old-space-size=16000 scripts/k6/neural/scene-finetune.mjs targets --lights=5 --voxels=500 --paths=512 --workers=8`,
then `tune` (sun held out) and `tune --with-sun`; `pnpm build` first (it reads `dist`). The scene is `k6-scenes.ts` `wdas`:
the quarter Fp8 grid (498 × 338 × 613, decoded with `vdbResampleDense` 'point'), σ = density × 40 / mean / the box's largest
side (`vdbReferenceSigma`), albedo 1, dual-lobe (0.8, −0.3, 0.2). Features: the core's last cascade for this box (voxels
8, 8, 16; `fitGrid`), its extinction read as the grid density pass does (one sample of a box pyramid at lod 4.26). Targets:
for the sun and 5 random lights at least 30° from it, ~240 surface-weighted grid voxels each (1414 in all), the scattered
fluence of the FULL medium averaged over the voxel's cell (start points ∝ σ), 512 paths each (delta tracking on 8³ majorant
cells, ratio-tracking next events; 32 M lookups); also the same voxels in the 64³ grid medium (the trainer's target).
Fine-tune: Adam on the folded weights from our network, the trainer's relative loss, 400 full-batch steps, rate 3e-4,
every 5th voxel held out.

**CPU, per voxel** (relative mean abs error / relative bias, %; target noise 11–12 %):

| set | shipped | fine-tuned, sun held out | fine-tuned with the sun's voxels |
|---|---|---|---|
| sun, held-out voxels (48) | 32.4 / +4.5 | 23.6 / −12.2 | 21.6 / −1.7 |
| sun, all voxels (240) | 28.8 / −7.3 | 22.8 / −16.3 | 17.7 / −6.8 |
| other lights, held-out voxels (235) | 35.5 / +15.2 | 20.6 / +0.6 | 20.9 / +3.2 |

The grid-medium target differs from the full medium's by +1 … +9 % on these voxels: the 64³ medium is not WDAS's −31 %.

**Reference report, the WDAS groups** (`?mlpUrl=/fixtures/k6-neural/wdas-ft*.tza`, side 64; frames only, the references
reused):

| group | shipped | fine-tuned, sun held out | fine-tuned with the sun |
|---|---|---|---|
| wdas | −31.5 / 33.0 | −21.8 / 21.5 (**+9.7**) | −16.0 / 17.3 (**+15.5**) |
| wdas-ambient | −25.4 / 27.5 | −17.5 / 18.2 (+7.9) | −12.8 / 14.6 (+12.6) |
| wdas-probe | −23.3 / 25.9 | −16.0 / 17.6 (+7.3) | −11.7 / 14.3 (+11.6) |

Reading it:

1. **With the scene's own light in the fine-tune, WDAS moves 12–16 points** (medians 33 → 17 %); with the sun held out
   (lights not used in the fine-tune, K6-Nc's test) **7–10 points**, just under the D38 (3) bar. The views were never part of
   the fine-tune (its targets are per-voxel fluence). A runtime fine-tune would train on the lights it renders, so the first
   number is the one a GPU design would get; the second is what transfers to a new light.
2. **The CPU voxel metrics do not predict the frame.** On the sun's voxels the held-out fine-tune moved the CPU bias the
   wrong way (−7 → −16 %) while the frame got 10 points brighter, so the CPU features (a box pyramid) are not the GPU's
   (the source's coarse pyramid at lod 4.26), or the surface-weighted voxels are not the ones the camera sees. A GPU design
   would train on the kernel's own features (read back, or computed in the kernel), which also removes that gap.
3. The large WDAS error is mostly not the network's fit (CPU: −7 % per voxel, the grid medium within a few %): the frame's
   −31 % comes with its anisotropic last cascade (§1, point 2) and the grid's single scattering (+22 % at 64, K6.Q1b), and
   the multiple-scattering part is 87 % of WDAS's image (the single-scattering reference reads −87 % against the full one).

No GPU work was done (D38 (3)). The research weights (WDAS-derived) stay in `artifacts/` and the copy's `fixtures/`.

## 4. Gates

| gate | result |
|---|---|
| `pnpm typecheck` | 0 |
| `pnpm test` | 119 files, 2755 passed, 23 skipped (at load 6; a run at load ~300 failed five files on time budgets and timeouts only: points-hostile, frame-scattering, compute, vdb-samples-k42, wvdb-k413, all passing on rerun) |
| `pnpm docs:check` | 53 blocks match, snippets type-check |
| `pnpm wgsl:size` | 464 variants match; snapshot rewritten on purpose: `transmittance (mlp)` 15 380 → 15 489 B min, `(mlp-packed)` 15 610 → 15 719 B (the reach and 'g' input); nothing else moved |
| `e2e/k6-core.spec.ts -g "K6.3 probe: frame, '(mlp\|neural)'"` | 9 passed (frozen copy), mutations fail (§1, §2) |
| `e2e/k6-frames.spec.ts` before / after | 107 / 107 identical (max 0/255) |
| `e2e/k6-adaptive-grid.spec.ts` (world default) | 1 passed: default rule side 64, dense smoke 193 / capped 96, frame moved ≤ 45/255 |
| unit tests added | `frame-mlp.test.ts` (reach, chain, 'g' input, `.tza` with extra), `frame-neural-train.test.ts` (trainer 'world' features = core twin at sides 32 / 128); 4 code mutations fail them (§1) |

## 5. Questions for the owner

1. **Delete `mlpReach: 'grid'`?** Suggestion: yes, at the next breaking round. Pro: 'world' equals it at side 64 and wins
   at 80–128 (mean |bias| −0.6 and −0.8 points; WDAS +8 points); one code path. Con: his scenes at other sides lose the
   exact port of his features (we have no capture at another side). Test that settles it: the reach A/B above at a fourth
   side (e.g. `shadowResolution` 96 on his Step 3 bunny) if the owner wants one more point.
2. **The 10.0 % criterion at the adaptive side.** Neither reach meets it (10.9 / 11.5 %); what remains is the dense
   absorbing bunny (+12 … +17 %) whose −5 % at 64 was two errors cancelling (K6.Q1b). Suggestion: accept 'world' as the
   side-independent network term and treat the bunny's overshoot as a network-fit item (K6.Nb-b). Pro: the network's input
   is right; the error is the network's own at a correct grid. Con: `shadowResolutionMax` stays off by default (D37 (4)), so
   users never see the improvement until it is on. Test: K6.Nb-b's retrain (absorbing media weighted up) on this report.
3. **Keep `VDBFrameMlp.extra: 'g'`?** Suggestion: keep (EXPERIMENTAL, data on the network, +109 B of WGSL in the two MLP
   kernels). Pro: the core can run a network that takes the phase; the CPU A/B shows one network serves every single-lobe g.
   Con: no shipped network uses it and the mean-cosine input lost the report A/B (12.0 against 10.0 %). Test: K6.Nb-a
   (random dual-lobe phases, (g₁, g₂, w) inputs) on the report; delete if it loses too.
4. **D38 (3): a GPU per-scene fine-tune?** WDAS moved 12–16 points with the scene's own light in the fine-tune, 7–10 with it
   held out (§3), at the D38 bar. Suggestion: not yet; first make the CPU research train on the kernel's own features
   (read back from the GPU: §3 point 2 shows the CPU features are off) and re-measure; build a GPU design only if the
   held-out-light number reaches 10. Pro: cheap, removes the one known flaw of the measurement. Con: delays a feature that
   the with-light number already justifies. Test: K6.Nb-c.

## 6. What is left

- K6.Nb-a: train on random dual-lobe phases with (g₁, g₂, w) inputs (or the reduced scattering); A/B in the report.
- K6.Nb-b: the dense absorbing bunny's overshoot at finer grids (+12 … +17 % with the right single scattering): weight dense,
  absorbing media up in training, or a dataset at the adaptive side's voxel; A/B at 64 and the adaptive side.
- K6.Nb-c (D38 (3)): redo the WDAS fine-tune on GPU-read-back features (a harness that dumps the shadow grid / feature mips);
  the held-out-light number decides a GPU design.
- K6.T (timing, unchanged): 'neural' at 64³ and 128³ with jitter, the network split from its taps; `mlpRuntime`.

## 7. Reproduce

```
pnpm install --frozen-lockfile --ignore-scripts && pnpm build
# datasets (artifacts or scratch; never committed)
node scripts/k6/neural/dataset.mjs 300 12 eval-s2-side64.bin --seed=2 --points=300 --paths=64,2048,0.04
for s in 32 96 128; do node scripts/k6/neural/dataset.mjs 120 12 eval-s2-side$s.bin --seed=2 --side=$s --points=300 --paths=32,512,0.08; done
node scripts/k6/neural/dataset.mjs 150 12 eval-s2-g.bin --seed=2 --g=random --points=300 --paths=32,512,0.08
node scripts/k6/neural/dataset.mjs 600 12 train-s1.bin --seed=1                     # = the first 600 scenes of K6.N's set
node scripts/k6/neural/dataset.mjs 600 12 train-s1-g.bin --seed=1 --g=random
node scripts/k6/neural/dataset.mjs 300 12 train-s1-fine.bin --seed=1 --target-side=128
node scripts/k6/neural/dataset.mjs 200 12 train-s1-paths.bin --seed=1 --paths=16,512,0.075
node scripts/k6/neural/dataset.mjs 200 12 train-s1-boot.bin --seed=1 --bootstrap=packages/vdb/src/tools/frame/neural-weights.ts,1 --paths=16,512,0.05
node scripts/k6/neural/dataset.mjs 400 12 train-s1-side.bin --seed=1 --side=mixed
# networks: train.mjs <set> 60 --out=none --json=<net>.json [--scenes=N] [--ema=0.999] [--extra=g|g-blob|side|side-blob] [--features=world]
# evaluation: eval.mjs <set> --all [--scenes=120] [--features=world] [--by=g] --net=<label>=<net>.json …
# report rows: node scripts/k6/neural/to-tza.mjs <x>.tza --json=<net>.json; copy it to a frozen copy's fixtures/k6-neural/;
#   reference-report.mjs … --rows=neural --query='ao=1&mlpUrl=/fixtures/k6-neural/<x>.tza[&mlpExtra=g]' --reuse
# reach A/B: --query='ao=1[&shadowResMax=256|&shadowRes=128][&mlpReach=grid|world]'; tables: reach-table.mjs <label>=<report.json> …
# D38 (3): node --max-old-space-size=16000 scripts/k6/neural/scene-finetune.mjs targets --lights=5 --voxels=500 --paths=512
#          node scripts/k6/neural/scene-finetune.mjs tune [--with-sun]
```
