# K7.4d-a (#66): a cubic feature chain for 'neural' / 'mlp', and the dual-lobe retrain on it (#16)

Branch `worktree-agent-a0f7944360f566370`, from main `4e902dd`, main `79ef490` merged in. Commits: `b5b2a32` (the
kernel, twins, probes; setting off), the merge, and the one that carries this file. Not merged to main, not pushed, no
issue comments. No timings (D38 (4)): the machine ran at load 5–95 from other sessions. e2e: Playwright's headless
shell (SwiftShader, macOS arm64). Report rows and dumps: installed Chrome headless, adapter "apple metal-3", from a
frozen `git archive` copy of `4e902dd` with this task's sources laid over it (`scratchpad/K7.4d-a/copy`, its own Vite on
port 5822), one job per GPU lock (about 2 minutes each). Training media are procedural only (D35 (2)); his bunny, the
WDAS cloud and the smoke are read for evaluation only.

**Result.** The cubic chain is built and verified, behind the internal setting `mlpFeatures` (default `'voxel'`: every
frame byte-identical). **The retrain on cubic grids fails the ship rule under both readings**, so the setting stays
internal and off, the shipped weights stay, no default and no frame moved, and #66 and #16 stay open. K7.4d's
prediction held only for K7.4d's own network: with the new kernel it passes both rules (8.7 % against 9.6 %, no group
worse), but it was not trained on cubic grids and it is the luckiest of its three seeds on smoke (§3.3).

## 1. The kernel (commit `b5b2a32`)

A feature level of the network is one length, h 2^k (h the largest voxel side of the last shadow-grid cascade), but its
box was 2^k voxels per axis. `mlpFeatures: 'cubic'` (`VDBFrameInternalSettings`):

| piece | where |
|---|---|
| reduction e = log2(h / voxel) per axis, the chain's sizes, level 0's box | `tools/frame/mlp.ts` `vdbFrameMlpCubicReduce`, `vdbFrameMlpCubicSizes`, `vdbFrameMlpCubicTexel` |
| level 0 kernel (2^e voxels per axis, one module per reduction) | `core/frame/wgsl/lighting.ts` `vdbFrameGridMipWgsl(reduce)` → `vdbFrameGridMipReduceCs`; `kernels.ts` `vdbFrameGridMipSpec({ first, reduce })` |
| the texture: mip j = level j, R >> e texels per axis, at most 9 mips; the chain base in the shape uniform | `core/frame/scattering.ts` (`plan`, `#recordChain`, `debug.reduce`), `vdbFrameMlpReachUniform(reach, extra, base)` → `VdbFrameMlp.reach.w` |
| the lookups (grey and spectral; both evaluators share them): `base` 1 reads level k at mip k, never the grid | `vdbFrameNeuralSample`, `vdbFrameNeuralSample3`; twins `vdbFrameMlpSampleLevel(Rgb)(…, base)` |
| harness | k6-core `?mlpFeatures=cubic`, `?squash=<s>` (non-cubic voxels), mutations `mlp-cubic`, `wgsl-mlp-cubic`, `wgsl-mip-reduce`; k3-frame and k6-scene `?mlpFeatures=`; `?dumpFeatures=1` writes the chain's sizes and `reduce` |
| trainer twin | `scripts/k6/neural/features.mjs` `buildCubicMips`, `cubicReduce`; `sampleLevel` takes a per-axis `size` |

With cubic voxels `'cubic'` makes the K6.3 texture (the same bytes). 'world' reaches (`mlpReach`) are unchanged: level k
still means the same world length.

### 1.1 Verification of step 1

| check | result |
|---|---|
| unit: the chain's level k texel is the mean over the world cube of side h 2^k; lookup with `base`; fail-before against the K6.3 box (`frame-mlp.test.ts`) | pass |
| unit: `buildCubicMips` = the core twins texel for texel, its features = `vdbFrameMlpInputs` on the core lookup; the K6.3 chain differs on > 30 of 40 points (`frame-neural-train.test.ts`) | pass |
| unit (fake device): texture 16 × 2 × 16 with 5 mips on a flat box, 8³ on a cube or with `'voxel'`; the setting swaps the chain with one redraw; spectral makes both chains (`release.test.ts`) | pass |
| k6-core, SwiftShader, 5 new rows (grey; 'neural' packed + sparse + two groups + world reaches; spectral; `'voxel'` on non-cubic voxels; `'cubic'` on cubic voxels) | every stats key ≤ 0.50 f16 ulp (froxels ≤ 1.73), 0 over |
| mutations | `mlp-cubic` 2953 / 16384 (spectral 7411 / 24576, sparse 1829), `wgsl-mlp-cubic` 2948 (7411, 1819), `wgsl-mip-reduce` 256 / 1173 mip texels (512 / 2346), `mlp-mip` 357 / 1173: all fail their key |
| existing rows rerun: 'mlp' default, packed (K6.Na), world reaches (K6.Nb), spectral per channel (K7.4a) | pass (9 of 9 with the new rows) |
| `e2e/k6-frames.spec.ts` before / after, setting off | **110 of 110 images (93 frames) identical, max 0/255** |
| the same with `K6_FRAMES_QUERY=mlpFeatures=cubic` | 109 identical; `step6-cast-shadow-two-bunnies-dir-isolated` moves (max 38/255, 3.7 % of pixels): the one 'neural' frame of that set whose casters' box is not a cube. The smoke and WDAS frames of k6-frames do not run 'neural' through a page that reads the parameter |
| Metal: the dumped chain of smoke (`?mlpFeatures=cubic`, 32 × 64 × 32 … 1 × 1 × 1) against `buildCubicMips` on the dumped grid | ≤ 0.2 % per texel at every level (f16); the grid equals the old dump's exactly |
| settling test of the TASKS row: `bunny-decompose.mjs table --net` on the cubic dump = `--chain` on the old dump | smoke +0.7 / +4.3 against +0.7 / +4.4; WDAS −19.2 / −19.1 both (K7.4d's regrid emulation said +1.6 / +5.3) |

WGSL size snapshot retaken (`K6_WRITE_SIZES=1`: the lookups gained the base read, +49 bytes minified in the MLP
transmittance kernels). Not run on Metal: the k6-core rows (SwiftShader only).

## 2. The retrain

Dataset: K7.4d's dual-lobe set (seed 1, 3000 scenes, phase 0.8 / −0.3 / 0.2) with `dataset.mjs --cubic`. Only cumulus
and layer change (their boxes are not cubes: checked on K7.4d's evaluation pair, 31 800 of 45 000 samples bit-equal, all
of the other five kinds), so only those 846 scenes were made (`--kinds=cumulus,layer`, new) and spliced into K7.4d's file
(`splice.mjs`, new): 2 999 983 samples. A second 3000 scenes (seed 2, `--cubic`) for a 6000-scene set. Networks: the
shipped layout, 60 epochs. Wall time: 4 minutes for the spliced parts, about 20 for 8 networks, 30 for the second set
and 11 for its 3 networks: well inside the 3-hour budget.

### 2.1 CPU screen (network term / frame, points; `bunny-decompose.mjs table --net --chain`)

| network | smoke | thin bunny | absorbing bunny | WDAS 64 | WDAS 80 |
|---|---|---|---|---|---|
| shipped, K6.3 chain | −5.6 / −2.0 | −9.4 / +9.1 | +1.0 / −5.3 | −31.7 / −31.6 | −21.6 / −23.5 |
| a perfect fluence | 0 / +3.7 | 0 / +18.5 | 0 / −6.3 | 0 / +0.1 | 0 / −1.9 |
| K7.4d dl 3000, seeds 12345 / 2 / 3, cubic chain | +0.7 / +2.5 / +6.3 | −8.5 / −9.3 / −8.3 | +0.9 / −1.7 / −1.3 | −22.2 / −23.9 / −22.8 | −16.9 / −19.6 / −17.5 |
| cubic 3000, seed 12345 | +11.1 / +14.8 | −5.5 / +12.9 | +0.9 / −5.4 | −21.0 / −20.9 | −15.4 / −17.3 |
| seed 2 | −1.9 / +1.7 | −5.9 / +12.5 | +2.2 / −4.2 | −21.4 / −21.3 | −14.1 / −16.1 |
| seed 3 (lowest training loss) | +7.9 / +11.5 | −5.4 / +13.0 | +0.6 / −5.7 | −19.2 / −19.1 | −12.7 / −14.7 |
| seeds 4 / 5 / 6 / 7 / 8, network term | +9.2 / +7.0 / +12.6 / +6.6 / +5.3 | −5.9 / −5.4 / −4.8 / −5.9 / −6.8 | +0.2 / +2.3 / +1.1 / −0.2 / −0.9 | −20.5 / −22.0 / −20.4 / −21.7 / −21.2 | −12.4 / −16.1 / −13.0 / −15.0 / −13.6 |
| cubic 6000, seeds 12345 / 2 / 3, network term | +5.8 / +4.0 / +5.8 | −6.0 / −6.1 / −7.7 | +1.6 / +1.8 / −1.1 | −20.4 / −21.3 / −21.1 | −13.6 / −13.6 / −13.2 |

**Smoke's network term on the cubic chain is a seed lottery at 3000 scenes: +7.2 ± 4.3 over 8 seeds (−1.9 to +12.6).**
The procedural validation cannot tell the seeds apart (loss 0.3033–0.3057, error 32 %, bias 0 ± 1 % in all eight). With
6000 scenes the spread is +4.0 to +5.8. On the K6.3 chain K7.4d's seeds agreed (+7.3 / +8.3 / +8.6). K7.4d's "+7.3 → +1.6"
was its seed 12345; its three seeds average +3.2.

The screen against the Metal report (frame, predicted / rendered): smoke +4.4 / +4.1, +11.5 / +11.2, +1.7 / +1.3; thin
bunny +9.9 / +9.8, +13.0 / +13.0, +12.5 / +12.5; WDAS −22.1 / −21.8, −19.1 / −18.7, −21.3 / −21.2.

### 2.2 The report (Metal, AO on, side 64; 'neural' bias / median relative error, %; references reused, none re-rendered)

| group | shipped | shipped + cubic chain | K7.4d dl 3000 s12345 + cubic chain | cubic 3000 s3 | cubic 3000 s2 | cubic 6000 s2 | cubic 6000 s12345 | perfect fluence |
|---|---|---|---|---|---|---|---|---|
| frame | −6.0 / 24.4 | −6.0 / 24.4 | −6.3 / 20.8 | −0.9 / 19.8 | −2.8 / 21.4 | −3.7 / 19.3 | +0.9 / 19.2 | |
| mie | +3.7 / 22.2 | +3.7 / 22.2 | +3.3 / 29.5 | +9.6 / 28.4 | +7.3 / 33.2 | +6.3 / 31.2 | +11.7 / 30.1 | |
| mie-rgb | +3.5 / 22.1 | +3.5 / 22.1 | +3.1 / 29.4 | +9.5 / 28.5 | +7.2 / 34.1 | +6.1 / 30.6 | +11.6 / 29.9 | |
| env | +7.1 / 16.2 | +7.1 / 16.2 | +7.1 / 16.2 | +7.1 / 16.2 | +7.1 / 16.2 | +7.1 / 16.2 | +7.1 / 16.2 | |
| wdas | −31.6 / 33.1 | −32.0 / 34.0 | −21.8 / 24.5 | −18.7 / 22.7 | −21.2 / 23.8 | −21.0 / 23.9 | −20.1 / 23.2 | +0.1 |
| wdas-ambient | −25.5 / 27.6 | −25.8 / 28.4 | −17.5 / 20.4 | −14.9 / 18.5 | −17.0 / 19.7 | −16.9 / 19.7 | −16.1 / 19.2 | |
| wdas-probe | −23.3 / 26.1 | −23.6 / 26.9 | −16.0 / 19.7 | −13.7 / 18.3 | −15.5 / 19.0 | −15.5 / 18.9 | −14.8 / 18.6 | |
| smoke | −2.0 / 18.3 | −4.1 / 20.2 | +4.1 / 22.8 | +11.2 / 23.2 | +1.3 / 23.3 | +7.3 / 22.9 | +9.4 / 24.1 | +3.7 |
| smoke-ambient | −1.2 / 12.8 | −2.8 / 14.0 | +3.4 / 15.1 | +8.6 / 14.7 | +1.3 / 15.5 | +5.8 / 14.8 | +7.3 / 15.6 | |
| smoke-hemi | −1.2 / 15.3 | −2.9 / 17.1 | +4.0 / 18.1 | +10.0 / 18.1 | +1.6 / 18.8 | +6.7 / 18.0 | +8.5 / 19.2 | |
| bunny-absorbing | −5.3 / 12.5 | −5.3 / 12.5 | −5.9 / 13.4 | −6.2 / 13.0 | −4.5 / 13.1 | −4.8 / 12.9 | −5.0 / 13.3 | −6.3 |
| bunny-absorbing-ambient | −2.5 / 11.2 | −2.5 / 11.2 | −3.0 / 11.6 | −3.2 / 11.4 | −1.9 / 11.5 | −2.1 / 11.4 | −2.3 / 11.8 | |
| bunny-absorbing-hemi | −3.2 / 11.4 | −3.2 / 11.4 | −3.7 / 12.3 | −4.0 / 11.9 | −2.5 / 12.0 | −2.7 / 12.2 | −3.0 / 12.4 | |
| bunny-thin | +9.1 / 10.9 | +9.1 / 10.9 | +9.8 / 11.6 | +13.0 / 13.8 | +12.5 / 13.4 | +12.2 / 13.1 | +12.4 / 13.2 | +18.5 |
| bunny-thin-ambient | +5.4 / 6.8 | +5.4 / 6.8 | +5.9 / 6.7 | +7.8 / 8.2 | +7.5 / 8.1 | +7.3 / 7.7 | +7.5 / 7.9 | |
| bunny-point | +23.6 / 32.5 | +23.6 / 32.5 | +25.2 / 31.9 | +23.0 / 30.7 | +21.5 / 29.0 | +20.4 / 28.2 | +23.3 / 31.1 | |
| **K6.N 16: mean \|bias\| / median** | **9.6 / 19.0** | 10.0 / 19.4 | **8.7 / 19.0** | 10.1 / 18.6 | 8.3 / 19.5 | 9.1 / 18.8 | 10.1 / 19.1 | |
| its 14 dual-lobe groups | 10.5 / 18.5 | 11.0 / 19.0 | 9.5 / 17.5 | 10.2 / 17.2 | 8.4 / 17.5 | 9.5 / 17.1 | 9.8 / 17.5 | |
| K7.4 dual-lobe (6) | 13.1 / 20.6 | 13.5 / 21.2 | 10.9 / 18.1 | 10.6 / 17.7 | 9.9 / 18.4 | 10.9 / 17.8 | 10.5 / 17.9 | |
| original rule: \|bias\| grows by > 3 points | | none | **none** | smoke +9.2, smoke-hemi +8.8, smoke-ambient +7.4, mie +6.0, mie-rgb +6.0, bunny-thin +3.8 | mie +3.7, mie-rgb +3.7, bunny-thin +3.4 | smoke-hemi +5.5, smoke +5.3, smoke-ambient +4.5, bunny-thin +3.1 | mie +8.1, mie-rgb +8.1, smoke +7.4, smoke-hemi +7.3, smoke-ambient +6.1, bunny-thin +3.3 | |
| amended rule (K7.4d §3.6): > 3 points further from the perfect-fluence frame where one exists (smoke, bunny-thin, bunny-absorbing, wdas), else as the original | | none | **none** | smoke-hemi +8.8, smoke-ambient +7.4, mie +6.0, mie-rgb +6.0 | mie +3.7, mie-rgb +3.7 | smoke-hemi +5.5, smoke-ambient +4.5 | mie +8.1, mie-rgb +8.1, smoke-hemi +7.3, smoke-ambient +6.1 | |

Network term beside it: §2.1 (the perfect-fluence column is the frame minus that term).

## 3. Verdict

### 3.1 The candidate of the brief: the retrain on cubic grids

Picked without looking at an asset (the lowest final training loss of the three K7.4d seeds): **cubic 3000, seed 3**.

- **Original rule: fails.** Mean |bias| 10.1 against 9.6 %; six groups more than 3 points worse.
- **Amended rule: fails.** The same mean; smoke itself passes (7.5 points from its perfect-fluence frame against the
  shipped 5.7), but smoke-hemi, smoke-ambient and the two Lorenz-Mie groups have no perfect-fluence frame and are 6 to 9
  points worse.

Every other cubic retrain measured fails both rules too: seed 2 (the best on smoke, picked by the CPU screen: mean 8.3,
but the Mie groups +3.7 under both rules, bunny-thin +3.4 under the original), 6000 scenes seed 2 (mean 9.1; smoke groups
+4.5 to +5.5) and seed 12345 (mean 10.1).

### 3.2 What was done with the verdict

The fail branch of the brief: `mlpFeatures` stays internal and `'voxel'`, `neural-weights.ts` is unchanged, no default,
golden or frame moved, nothing re-baselined, #66 and #16 stay open.

### 3.3 The one combination that passes, and why it was not shipped

K7.4d's dl 3000 seed 12345 with the cubic chain: **8.7 % against 9.6 %, no group more than 3 points worse under either
rule** (smoke +4.1 against a perfect-fluence +3.7). K7.4d predicted 8.9 %. Not shipped, for three reasons the owner
should weigh:

1. It is not the candidate of the brief: it was trained on K7.4d's grids, where cumulus and layer (28 % of the scenes)
   have the non-cubic voxels the cubic chain removes. Trained on cubic grids, the same recipe renders smoke at +7 to +11 %.
2. Its smoke number is its seed: K7.4d's other two seeds screen at +6.1 and +9.9 % on smoke with the cubic chain (the
   original rule would fail both on smoke; neither was rendered).
3. Picking it means picking a seed by its score on the gate's own assets. With 3000 scenes smoke alone moves by ± 4
   points with the seed, and nothing procedural predicts which way.

Owner question: **may a network be selected by its report score among seeds?** Suggestion: no; select by a procedural
criterion (training loss, or a fixed seed) and train on enough scenes that the seed stops mattering (6000 scenes: smoke
+4.0 to +5.8). Pro: the gate stays a test. Con: no network passes today, and the WDAS gain (−31.6 → about −21 %, in every
network here) waits. Settling test: the 6000-scene recipe at three seeds in the report, with the Mie groups in view.

### 3.4 What the cubic chain itself buys

- The kernel alone moves the shipped network away from the gate (smoke −2.0 → −4.1 %, mean 9.6 → 10.0 %): the shipped
  frame on smoke was a cancellation (K6.Nb2-b-a), and its aspect error was part of it. Flipping the setting without new
  weights is not an option.
- For one fixed dual-lobe network it takes about 5 points off smoke's network term (K7.4d's three seeds: +8.1 → +3.2 on
  average). Training on cubic grids gives about 4 of them back (+7.2 over 8 seeds), and the thin bunny's fluence gets
  3 points closer to right (network term −8.5 → −5.5), which the frame gate reads as a loss (+9.8 → +13.0 %).
- WDAS does not move with the chain (−22.2 against −22.1 for K7.4d's network).

## 4. WDAS's −22 %, and smoke's lottery: what the CPU tools say

New tool: `scripts/k6/neural/feature-range-check.mjs`. For every read voxel of a dump it looks up the 64 nearest
training samples by the network's own 20 inputs (standardised) and compares their targets with the scene's target in
its own grid medium (`gridtargets`). Cubic chain, cubic 3000 seed 12345, 2000 read voxels, 333 000 training samples:

| scene | network vs the scene's target | neighbours' targets vs the scene's target | network at the neighbours vs their targets | neighbour distance (training samples among themselves: 0.243 σ per input) |
|---|---|---|---|---|
| WDAS, 64 | −11.6 % | **−15.4 %** | −0.7 % | 0.225 |
| WDAS, 80 | −15.6 % | **−19.6 %** | −2.7 % | 0.263 |
| thin bunny | −7.3 % | **−14.7 %** | +2.6 % | 0.069 |
| absorbing bunny | −1.8 % | −10.9 % | −0.7 % | 0.294 |
| smoke | +11.7 % | +2.7 % | −0.4 % | 0.241 |

No input lies outside the training set's 0.5–99.5 % range for more than 2 % of the read weight (WDAS at 80, the
absorbing bunny, and the per-kind runs of WDAS and smoke; the first three runs counted inputs that are exactly 0 as
outside and were not rerun for this column).

1. **WDAS is not out of the training distribution, and the network is not under-fitted there.** Its inputs are as close
   to training samples as those are to each other, and the network fits those samples. But procedural media with the
   same 20 inputs hold 15 to 20 % less scattered light than WDAS does in its own grid medium. **The inputs do not
   determine the fluence**: the network returns the procedural average, and WDAS (and his bunny, −15 %) sit at the
   bright end. The network is already 4 to 9 points above its training neighbours at these voxels.
2. **The medium kind is part of what the inputs miss.** The same lookup inside one kind (WDAS / thin bunny): cumulus
   −18.8 / −15.1 %, plume −15.9 / −11.5 %, puffs −15.0 / −5.9 %, blobs −9.8 / −9.7 %, shape −9.8 / −8.6 %. The smooth
   kinds are 5 to 9 points closer than the eroded ones, and every kind is still below the assets. The trainer's
   validation shows the same split in every network of this task and of K7.4d: cumulus +7 to +9 %, blobs −8 to −10 %.
   Cumulus keeps its +9 % on cubic grids (layer went +9 → −1 %), so K7.4d's reading of it as the voxel aspect was half right.
3. **The 64-side grid medium** is the other part, as K6.Nb2-b-a measured (the grid-medium target is 12.8 points of
   frame below the full medium's at side 64, 2.8 at side 80): unchanged here.
4. **The trainer's stopping rule is a small bias, not the cause.** Its targets stop at a 15 % relative error or 128
   paths; against fixed-count targets that is −1.7 % on 60 procedural scenes and −1.4 / −2.5 / −1.7 % on the read voxels
   of smoke / the thin bunny / WDAS (the rule nearly always runs to 128 paths).
5. **Smoke's seed lottery is the function between samples.** The training data is right for smoke's inputs (+2.7 %) and
   fitted there (−0.4 %), yet the network at smoke's own voxels is 9 % above its neighbours. Inside cumulus alone the
   lookalikes are −19 % and the network +39 % above them: smoke looks like blobs and shape (+6 to +8 %) to the features.
   More scenes shrink the spread (§2.1).

Next experiments, in order:

- **Inputs that tell a smooth medium from an eroded one** (#16 / #32 territory): the mean of σ² per box next to the mean
  of σ (the grey feature mips have two unused channels), six more inputs. Settling test, CPU only: recompute the inputs
  of the existing 6000 scenes (the targets are reused; `makeSceneSetup` is deterministic), train, and rerun
  `feature-range-check.mjs`: the neighbours' targets should come within 5 % of WDAS's and the per-kind validation bias
  inside ± 3 %. Build the kernel only then.
- **WDAS at side 80** (`shadowResolutionMax`), which removes the grid-medium term: every network here screens 5 to 8
  points better there (−13 to −16 % network term).
- **Seeds**: train on 6000 or more scenes before judging any recipe on smoke.

## 5. Files

| piece | where |
|---|---|
| kernel, twins, tests, probes | §1 (commit `b5b2a32`) |
| trainer tools | `features.mjs` `buildCubicMips`; `bunny-decompose.mjs` `table --net --chain`, dumps with `reduce`; `dataset.mjs --kinds`; `splice.mjs`; `feature-range-check.mjs` (`--chain`, `--kinds`) |
| docs | this handoff; TASKS K7.4d-a and K6.Nb2-e; DIVERGES V310; CHANGELOG (Internal); CLAUDE.md Traps |

Nothing under `artifacts/` is committed; the networks are JSON files in the scratchpad (procedural, not shipped).

## 6. Gates

| gate | result |
|---|---|
| `pnpm typecheck` | 0 (after the merge of main) |
| `pnpm docs:check` | 63 blocks match |
| `npx vitest run` core/frame, tools frame-mlp / frame-neural-train / frame-mlp-packed, three/frame, api-surface, boundaries, third-party | 10 files, 253 tests passed at load 3 (at load 60+ two tests timed out, as the Traps say) |
| k6-core rows touched (SwiftShader) | 9 of 9 (§1.1) |
| k6-frames before / after (SwiftShader) | 110 of 110 identical with the setting off (§1.1) |
| report baseline | the shipped network reproduces 9.6 % |

Not run: `pnpm test` in full; the k6-core rows on Metal; `e2e/k6-core.spec.ts` in full (the compile probe and the rows
this task did not touch); any Docker golden (nothing moved). The k6-frames and report runs were made from the copy of
`4e902dd`; main's later commits (merged here) do not touch `core/frame`, `tools/frame`, `three/frame`, `scripts/k6` or
the k3 / k6 harness pages (`git diff --stat 4e902dd main` over those paths: only the p1 harness), so they were not
rendered again on the merged tree.

## 7. Reproduce

```
pnpm install --frozen-lockfile --ignore-scripts && pnpm build
D=<scratch>/data N=<scratch>/nets OLD=<K7.4d's data>
# the cubic set: only cumulus and layer change, spliced into K7.4d's train-dl3000.bin
for first in 0 1000 2000; do node scripts/k6/neural/dataset.mjs 1000 9 $D/part-cubic-$first.bin --seed=1 --first=$first --phase=0.8,-0.3,0.2 --cubic --kinds=cumulus,layer; done
node scripts/k6/neural/splice.mjs $OLD/train-dl3000.bin $D/part-cubic-0.bin,$D/part-cubic-1000.bin,$D/part-cubic-2000.bin $D/train-dl3000-cubic.bin
node scripts/k6/neural/train.mjs $D/train-dl3000-cubic.bin 60 --out=none --json=$N/cu3k-s3.json --seed=3      # 12345 (default), 2, 4..8
# a second 3000 scenes (seed 2, --cubic, no --kinds), cat the four .bin files (and a .bin.json) for the 6000 set
# CPU screen and checks (dumps and targets of K6.Nb2-b-a / K7.4d in artifacts/k6-neural/decompose/)
node scripts/k6/neural/bunny-decompose.mjs table --label=smoke-64 --frame=-2.0 --net=$N/cu3k-s3.json --brief --chain
node scripts/k6/neural/feature-range-check.mjs wdas-64 $N/cu3k-s12345.json $D/train-dl3000-cubic.bin --chain --voxels=2000 --train=300000 [--kinds=blobs]
# SwiftShader
WEBVDB_E2E_PORT=5822 npx playwright test e2e/k6-core.spec.ts -g "K7.4d-a"
WEBVDB_E2E_PORT=5822 K6_FRAMES_BASELINE=<before> K6_FRAMES_OUT=<after> [K6_FRAMES_QUERY=mlpFeatures=cubic] npx playwright test e2e/k6-frames.spec.ts
# Metal (a frozen copy, the GPU lock, K6.Nb2's reference caches in artifacts/k6-reference/)
node scripts/k6/neural/to-tza.mjs <copy>/fixtures/k6-neural/cu3k-s3.tza --json=$N/cu3k-s3.json
node scripts/k6/reference-report.mjs --headless --port=5822 --groups=<K6.N 16 + the 6 k74 dual-lobe> --rows=neural --reuse --query='ao=1&mlpFeatures=cubic&mlpUrl=/fixtures/k6-neural/cu3k-s3.tza'
node scripts/k6/neural/bunny-decompose.mjs dump --port=5822 --scene=smoke --label=smoke-64c --query=mlpFeatures=cubic
```

Scratchpad (not committed):
`/private/tmp/claude-502/-Users-dex-Developer-WebVDB/f8c13182-e7da-4158-a711-13cf87e1f2f1/scratchpad/K7.4d-a/`
(`reports/*.json|md`, `report-table.md`, `report-table-6k.md`, `cand-chain*.md`, `range/`, `stop/`, `nets/`, `data/`,
`logs/`, `frames-before|off|cubic/`, `gpu.sh`, `frames.sh`, `train*.sh`, `table.mjs`, `stoprule.mjs`).
