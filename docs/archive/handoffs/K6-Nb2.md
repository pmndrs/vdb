# K6.Nb2: phase inputs for 'neural' (K6.Nb-a), the absorbing bunny's overshoot (K6.Nb-b), WDAS fine-tune on the kernel's features (K6.Nb-c)

Branch `worktree-agent-a4846c43e86adee5b`, from main `e267264`, merged with main `fcd9917` (K7.4a) before the final commit.
Quality only, no timings (D38 (4)). References and frames: installed Chrome headless, adapter "apple metal-3", from a frozen
copy (`scratchpad/K6.Nb2/refrun`, port 5366) under the GPU lock; e2e on SwiftShader from another copy (port 5365). The
machine ran at load 15–60 from other sessions. Datasets and networks are commands (§7); nothing under `artifacts/` is
committed, and the WDAS-derived weights of §3 never leave `artifacts/` and the frozen copy's `fixtures/k6-neural/` (D35 (2)).

**Verdict: no network wins; the shipped weights stay** (D36). The core can now run a network with phase inputs
(`VDBFrameMlp.extra: 'phase'`, EXPERIMENTAL), and K6.Nb-c's held-out-light number crosses the D38 (3) bar (§3): owner
questions in §5.

## 0. The baseline moved: the criterion reads 9.6 %, not 10.0 %

The shipped network rendered in this tree against K6.R2's references (`scratchpad/K6.R2/run`, converged env and Mie) gives
mean |bias| **9.6 %** over the K6.N 16 groups (median 19.0 %) at side 64 and 10.5 % at the adaptive side
(`shadowResMax=256`). Only `env` moved (+14.2 → +7.1 %: K6.R2's converged environment reference). Every candidate below is
judged against these numbers from the same run set, plus two K7.4 classes: the six dual-lobe `k74-*` groups (13.1 %) and the
six HG `k74-*-hg` groups (69.2 %). The rows are each group's primary 'neural' row (`scratchpad/K6.Nb2/table.mjs`).

## 1. K6.Nb-a: an anisotropy input for dual-lobe phases

### What was built

| piece | where | what |
|---|---|---|
| trainer phase | `scripts/k6/neural/trace.mjs` | the target traces a dual-lobe phase `{ g1, g2, w }` ((1 − w) HG(g₁) + w HG(g₂)): `phaseValue` at the next event, `samplePhase` (the lobe first, then HG). A number g is HG as before, and draws the same random numbers |
| dataset | `dataset.mjs --phase=dual-random` | per scene (its own stream, after the side and g draws): a quarter HG with g in [−0.3, 0.95], the rest dual-lobe g₁ in [0.4, 0.95], g₂ in [−0.6, 0.3], w in [0, 0.5]; `--phase=g1,g2,w` one fixed phase. The march uses 1 − the mean cosine (the core's `vdbFramePhaseAsymmetry`). Samples end with (g₁, g₂, w): 53 floats (`sampleFloats` in the `.json`). With the defaults the first 50 floats are K6.Nb's bit for bit (checked on 3 scenes) |
| inputs | `inputs.mjs --extra=phase` (3 raw inputs), `phase-g` (and the mean cosine) | canonical (`canonicalPhase`): the lobe of weight ≥ ½ first, one lobe (g, g, 0) |
| core | `tools/frame/mlp.ts` | `VDBFrameMlp.extra: 'phase'` (3 inputs), `vdbFrameMlpPhaseInputs(phase, spectrum)` (the same canonical rule on `vdbFramePhaseLobes`, green channel; Lorenz-Mie = its asymmetry as one lobe), `vdbFrameMlpExtraValues`; `.tza` (`vdbFrameMlpFromTza(bytes, { extra: 'phase' })`) |
| kernel | `core/frame/wgsl/lighting.ts` | `VdbFrameMlp.extra: vec4f` after `reach` (shape uniform 176 B): `reach.z` the count, `input[3L + 2 + i] = extra[i]` in the grey AND (after the K7.4a merge) the spectral evaluator. `'g'` moved from `reach.w` to `extra.x`. No new binding (D10) |
| harnesses | `?mlpExtra=phase` (k3-frame, k6-scene, k6-core); k6-core `withExtra` (3 columns 0.4 sin(1.7 j + c)), mutations `mlp-phase` (twin g₂ + 0.3), `wgsl-mlp-phase` (kernel w = 0); `wgsl-mlp-g` now zeroes the loop | |
| WGSL size | snapshot rewritten on purpose | grey `transmittance (mlp)` 15 924 → 15 994 B, `(mlp-packed)` 16 154 → 16 224 B; spectral `(mlp)` 23 407 → 23 451 B, `(mlp-packed)` 23 637 → 23 681 B (the loop and the field); nothing else moved |

### Evidence (correctness)

- k6-core probes (SwiftShader, frozen copy of the merged tree): `K6.3 probe: frame, 'mlp' with phase inputs (K6.Nb2)` (world
  reaches) and its packed HG row, `K6.4 probe: frame spectral, 'mlp' with phase inputs (K6.Nb2)`: 0 over (max 0.50 / 0.77 f16
  ulp); mutations `mlp-phase` 2558 / 16384 (grey), 2408 (packed HG), 5841 / 24576 (spectral); `wgsl-mlp-phase` 2506 / 5732;
  `wgsl-mlp-g` 2583. All 13 grey and spectral MLP rows pass after the merge (the K7.4a rows included).
- Unit tests: `frame-mlp.test.ts` (the lobes of HG, dual-lobe, back-heavy, equal, isotropic, Mie, spectral; the uniform;
  `.tza`; each lobe input moves the output; the trainer's `canonicalPhase` equals the core's), `frame-neural-train.test.ts`
  (the dual-lobe single scattering against its quadrature near the lit face, where HG 0.8 differs; `samplePhase`'s mean
  cosine 0.58 / 0.8 / −0.15). Code mutations (`scratchpad/K6.Nb2/mutate.sh`), each caught: lobe pick ignored (after the
  sampling test; the quadrature test alone missed it, Trap), the phase value of the main lobe only, the canonical swap
  dropped (trainer and core), HG as (g, 0, 0), extra count 1, the uniform dropping the values, `.tza` levels ignoring the
  extra inputs.

### Evidence (quality)

CPU, fresh seed 2 (relative mean abs error / bias, %): 1200 scenes of `--phase=dual-random` per network unless noted.

| set | shipped | phase | g (mean cosine) | none | phase 3000 | g 3000 | none 3000 |
|---|---|---|---|---|---|---|---|
| random phases (200 scenes) | 33.0 / −2.1 | 26.4 / −1.8 | 25.8 / −2.9 | 27.6 / −2.3 | 25.4 / −2.8 | 25.5 / −2.6 | 27.0 / −2.9 |
| fixed (0.8, −0.3, 0.2) (150) | 28.4 / −2.7 | 25.7 / −2.7 | 25.2 / −3.8 | 26.0 / −2.5 | 24.7 / −4.4 | 24.8 / −4.0 | 25.1 / −3.4 |
| HG 0.8 (K6.Nb's 300) | 20.2 / −2.4 | 22.5 / −0.6 | 21.7 / −2.6 | 28.9 / −2.5 | 21.3 / −2.0 | 21.1 / −1.2 | 27.9 / −2.9 |
| HG random g (K6.Nb's 150) | 39.2 / −2.3 | 28.6 / −1.2 | 27.8 / −2.2 | 31.5 / −2.3 | 27.1 / −2.3 | 27.2 / −3.1 | 31.0 / −3.3 |

On the CPU an input wins (phase ≈ mean cosine; trained on dual-lobe data the mean cosine is no longer the K6.Nb loser) and
the shipped network is the best only on its own HG 0.8.

Reference report, side 64 (bias / median %, `tab-3000.md`, `tab-a64.md`):

| group | shipped | phase 1200 | phase 3000 | g 3000 | none 3000 |
|---|---|---|---|---|---|
| frame | −6.0 / 24.4 | −3.9 / 18.5 | −5.4 / 18.8 | −5.2 / 18.6 | −3.0 / 18.3 |
| mie / mie-rgb | 3.7 / 3.5 | 3.1 / 2.9 | 7.9 / 7.8 | 8.9 / 8.7 | 7.1 / 7.0 |
| wdas | −31.6 / 33.1 | −20.4 / 24.5 | −20.9 / 22.7 | −21.1 / 23.0 | −20.8 / 23.5 |
| wdas-ambient / -probe | −25.5 / −23.3 | −16.4 / −15.0 | −16.8 / −15.4 | −16.9 / −15.5 | −16.6 / −15.3 |
| smoke / -ambient / -hemi | −2.0 / −1.2 / −1.2 | 10.1 / 7.8 / 9.0 | 11.5 / 8.8 / 10.2 | 11.8 / 9.0 / 10.4 | 12.0 / 9.2 / 10.7 |
| bunny-absorbing | −5.3 / 12.5 | −6.6 / 14.3 | −4.8 / 13.0 | −6.5 / 13.7 | −7.2 / 14.5 |
| bunny-thin | 9.1 / 10.9 | 10.6 / 12.2 | 11.5 / 12.7 | 14.1 / 14.9 | 13.0 / 15.0 |
| bunny-point | 23.6 / 32.5 | 34.4 / 41.2 | 28.8 / 33.2 | 30.0 / 36.3 | 25.8 / 31.5 |
| k74-wdas-hg | −3.4 / 21.0 | −3.1 / 23.6 | 0.9 / 19.9 | −2.9 / 19.6 | 15.5 / 18.4 |
| k74-bunny-thin-hg | 194.3 | 215.3 | 178.1 | 184.9 | 210.5 |
| **K6.N 16: mean \|bias\| / median** | **9.6 / 19.0** | 10.1 / 18.8 | 10.5 / 18.3 | 11.3 / 19.1 | 10.7 / 20.2 |
| **K7.4 dual-lobe (6)** | 13.1 / 20.6 | **11.1 / 18.0** | 11.6 / 17.8 | 12.4 / 18.5 | 11.9 / 18.9 |
| **K7.4 HG (6)** | 69.2 / 79.4 | 72.3 / 83.3 | **68.7 / 79.1** | 67.0 / 76.7 | 76.6 / 85.0 |

Reading it:

1. **The input works for what it is for.** Against the same data without it (none 3000), the phase input moves the HG class
   76.6 → 68.7 % (k74-wdas-hg +15.5 → +0.9 %), the dual-lobe class 11.9 → 11.6 %, the K6.N 16 10.7 → 10.5 %: one network
   serves both phases, which the no-input network trained on mixed phases cannot.
2. **Training on dual-lobe media moves WDAS by 10–11 points** (−31.6 → −20.9 %, medians 33 → 23 %) with or without the
   input, and lowers most medians (19.0 → 18.3 %). **But it adds +10–12 % to the smoke groups and 5–11 to bunny-point**,
   and the mean |bias| criterion counts that: no variant reaches 9.6 % (best 10.1 %). The shipped network's −2 % on smoke is
   the fit of a g-0.8-only network on media that never saw a back lobe; the K6.Nb mean-cosine loss (12.0 %) was the same
   smoke overshoot.
3. **The HG groups are not a network problem** (§4): every MS term adds its scattered light as isotropic radiance. The HG
   class stays at 67–77 % for every network.
4. Gate: phase 3000 regresses the K6.N 16 (10.5 against 9.6 %), wins the dual-lobe class and ties the HG class: **not a
   winner; nothing changes in `neural-weights.ts`**. `extra: 'phase'` stays as data (EXPERIMENTAL) for the owner's question
   (§5 Q1).

## 2. K6.Nb-b: the dense absorbing bunny's 'neural' overshoot at finer grids

Variants (all with the phase inputs, so they compare with `phase` 1200): `phase-w4` (dense absorbing samples ×4 in the
loss: albedo input < 0.8 and level-1 σ 2h > 1), `phase-abs` (600 more scenes with `--absorbing=0.7 --dense=0.75`), `phase-side`
(1200 scenes on mixed sides 32–128 with 'world' features), and phase 3000. Bias % of the three absorbing-bunny groups (sun,
ambient, hemisphere) and the K6.N 16 mean:

| network | side 64: bunny-absorbing / -ambient / -hemi | 16 mean | adaptive: bunny-absorbing / -ambient / -hemi | 16 mean |
|---|---|---|---|---|
| shipped | −5.3 / −2.5 / −3.2 | 9.6 | +11.6 / +15.5 / +14.4 | 10.5 |
| phase 1200 | −6.6 / −3.6 / −4.4 | 10.1 | +7.8 / +12.4 / +11.1 | 11.1 |
| phase-w4 | −4.9 / −2.2 / −2.8 | 10.9 | +13.4 / +17.0 / +16.0 | 13.0 |
| phase-abs | −4.9 / −2.2 / −2.9 | 10.7 | +13.9 / +17.4 / +16.5 | 12.2 |
| phase-side | −8.7 / −5.3 / −6.3 | 11.6 | +10.5 / +14.6 / +13.4 | 12.1 |
| phase 3000 | −4.8 / −2.1 / −2.8 | 10.5 | +11.7 / +15.6 / +14.6 | 12.0 |

Reading it:

1. **Weighting dense absorbing media up makes the overshoot worse** (+13.4 / +13.9 against +7.8), and training across sides
   moves it by 1–3 points; phase 1200's +7.8 is that network's draw (phase 3000: +11.7). Nothing reaches the 9.6 % criterion
   at either side.
2. **The fit is not the cause.** On the CPU the shipped network has no bias on dense absorbing procedural media (albedo
   0.4–0.6 dense: +1.3 % at HG 0.8, +8.1 % at the report phase; the phase networks −3.6 … +0.6 %, `evals/a-*.txt`). A
   network that already fits those media cannot be pushed down on the bunny by more of them. What is left is how the frame
   uses the term (isotropic radiance from a forward-peaked field, §4) or the bunny's own medium (a per-voxel check on its
   grid, as §3 does for WDAS, would separate the two: K6.Nb2-b).
3. No retrain; the 10.0 % (now 9.6 %) criterion at the adaptive side stays unmet (K6-Nb §5 Q2 stands).

## 3. K6.Nb-c (D38 (3)): the WDAS fine-tune on the kernel's own features

Built: `k6-scene ?dumpFeatures=1` reads the last shadow grid cascade (extinction, absorption) and the 'neural' feature mips back
after a 'frame' / 'neural' render (`result.features`); `scene-finetune.mjs dump` renders `wdas` once on Metal and saves them,
`refeature` recomputes every target's inputs from them with features.mjs (the march at 1 − 0.58, the scene phase's; the CPU
pass used 0.2), and `tune --gpu` fine-tunes on those. The targets are K6.Nb's (the same command and seed: the CPU tune
reproduces K6.Nb's numbers to the digit).

The dump: grid 64, voxels 8, 8, 16, 6 mips, reach (16, 0); the same box as the CPU grid. Mean |GPU − CPU| per input 0.03–0.07
(log units) on the feature levels, 0.10 on the depth input; 1362 of 1414 voxels move by > 0.05 on some input.

CPU per voxel (relative mean abs error / bias %, shipped network): sun held-out voxels 32.4 / +4.5 (CPU features) against
39.9 / −0.2 (GPU features); other lights 35.5 / +15.2 against 37.6 / +11.1. Fine-tuned with the sun held out: sun held-out
voxels 25.5 / −14.5 (GPU), 23.6 / −12.2 (CPU).

Reference report (bias / median %, side 64, `reports/wdas-ft*.json`):

| group | shipped | CPU features, sun held out | **GPU features, sun held out** | CPU, with the sun | GPU, with the sun |
|---|---|---|---|---|---|
| wdas | −31.6 / 33.1 | −21.9 / 21.5 (+9.7) | **−17.7 / 18.6 (+13.9)** | −16.1 / 17.7 (+15.5) | −11.8 / 14.4 (+19.8) |
| wdas-ambient | −25.5 / 27.6 | −17.5 / 18.3 (+8.0) | **−14.1 / 15.5 (+11.4)** | −12.8 / 14.7 (+12.7) | −9.3 / 11.6 (+16.2) |
| wdas-probe | −23.3 / 26.1 | −16.1 / 17.6 (+7.2) | **−13.0 / 15.1 (+10.3)** | −11.8 / 14.2 (+11.5) | −8.6 / 11.7 (+14.7) |

**The held-out-light number crosses the D38 (3) bar**: with the kernel's own features the sun-held-out fine-tune moves WDAS
by 10.3–13.9 points on all three groups (CPU features: 7.2–9.7). The per-voxel CPU metric still does not predict the frame
(the held-out fine-tune moves the sun voxels' bias −0.2 → −14.5 % while the frame gains 14 points): judge a fine-tune in the
frame. For scale: training the generic network on dual-lobe procedural media (§1) moves WDAS by 10–11 points with no scene
data at all, so part of a per-scene gain is the phase the shipped network never saw. Research only: no GPU work (§5 Q2).

## 4. Finding: the HG bunny groups are an isotropy limit, not a network fit

`k74-bunny-absorbing-hg` +168 % and `k74-bunny-thin-hg` +194 % at side 64 with every network (and +122 % for 'volume'
diffusion on the thin one, K7.4): the slot total adds its scattered light (total − direct) as isotropic radiance
(`vdbFrameShadowedLight`: `direct · phasê + (total − direct)`), while HG 0.8 multiple scattering stays forward-peaked. The HG
reference is 1.9× darker than the dual-lobe one on the absorbing bunny (K7.4: references +90.7 % HG → dual-lobe), the 'neural'
frame only 1.27×. A phase input cannot change that: the network predicts the fluence, a view-independent quantity. A
phase-weighted MS term would: in the P1 picture L(ω) ≈ (F + 3 J·ω) / 4π, so the in-scattered radiance is (F + 3 ḡ J·ω) / 4π,
and for one light J is mostly along the light: a second network output (the flux along the light, per slot) and a
`1 + 3 ḡ ĵ·ω` weight in the gather, the same shape as K6.Q1c/d's ambient dipole. Follow-up K6.Nb2-d.

## 5. Questions for the owner

1. **Keep `VDBFrameMlp.extra: 'phase'`?** Suggestion: keep (EXPERIMENTAL data, 70 B of WGSL per MLP kernel, the spectral
   kernel too), and keep `'g'` until one of them ships. Pro: §1 point 1, one network for HG and dual-lobe works in the core
   and on the CPU. Con: no shipped network uses either. Test: a phase network that passes the gate (Q3).
2. **D38 (3): build the GPU per-scene fine-tune?** The held-out-light number is 10.3–13.9 points with the kernel's own
   features (the bar was 10). Suggestion: yes, as a design first (K6.Nb2-c): the targets are offline (the full-medium path
   tracer, 2.5 min of CPU for 1414 voxels × 6 lights here), so the GPU part is the feature readback (§3's dump) and a few
   hundred Adam steps; the shipped renderer only loads weights. Pro: WDAS −31.6 → −17.7 % on a light it never saw. Con: a
   per-scene training step is a new kind of tool (data licence of each scene's weights: they are derived from the asset), and
   §1 shows half the gain comes from the phase alone. Test: a held-out light on a second asset (smoke).
3. **The criterion.** Mean |bias| over 16 groups punishes the dual-lobe networks for smoke (+10 %) while they gain 10 points on
   three WDAS groups and lower the median error (19.0 → 18.3 %). Suggestion: keep mean |bias| as the gate but report the
   median and the HG / dual-lobe classes beside it (as here), and look at the smoke groups first in the next retrain (a
   network that keeps the shipped −2 % there and the dual-lobe WDAS gain would pass). Pro: one number, no goalpost move. Con:
   it may keep rejecting networks that are better on most pixels. Test: phase 3000 + a smoke-like kind weighted up.
4. **The isotropic MS term (§4).** Suggestion: a design note for a phase-weighted (dipole) 'neural' output before any further
   retrain; it is the only change that can move the HG groups. Test: the HG bunny groups and the dual-lobe ones in the report.

## 6. Gates

| gate | result |
|---|---|
| `pnpm typecheck` | 0 |
| `pnpm test` (after the merge) | 125 files passed, 2 skipped; 2694 tests passed, 194 skipped |
| `pnpm docs:check` | 54 blocks match |
| `pnpm wgsl:size` | 464 variants match; snapshot moved on purpose (§1) |
| `e2e/k6-core.spec.ts -g "K6.[34] probe: frame( spectral)?, '(mlp\|neural)'"` | 14 / 14 after the merge (the spectral phase row on its own rerun after the harness fix) |
| unit tests added | `frame-mlp.test.ts` (phase inputs), `frame-neural-train.test.ts` (dual-lobe single scattering, `samplePhase`); 8 code mutations caught |

## 7. Reproduce

```
pnpm install --frozen-lockfile --ignore-scripts && pnpm build
D=<scratch>/data N=<scratch>/nets
node scripts/k6/neural/dataset.mjs 1200 12 $D/train-dual.bin --seed=1 --phase=dual-random
node scripts/k6/neural/dataset.mjs 1800 12 $D/train-dual-b.bin --seed=1 --first=1200 --phase=dual-random   # cat → train-dual3000
node scripts/k6/neural/dataset.mjs 600 12 $D/train-dual-abs.bin --seed=1 --first=1200 --phase=dual-random --absorbing=0.7 --dense=0.75
node scripts/k6/neural/dataset.mjs 1200 12 $D/train-dual-side.bin --seed=1 --side=mixed --phase=dual-random
node scripts/k6/neural/dataset.mjs 200 12 $D/eval-dual.bin --seed=2 --phase=dual-random --points=300 --paths=32,512,0.08
node scripts/k6/neural/dataset.mjs 150 12 $D/eval-dl.bin --seed=2 --phase=0.8,-0.3,0.2 --points=300 --paths=32,512,0.08
node scripts/k6/neural/train.mjs $D/train-dual3000.bin 60 --out=none --json=$N/phase3000.json --extra=phase   # g | none; --weight=4; --features=world
node scripts/k6/neural/eval.mjs <set> --all --by=phase|albedo|g --net=phase=$N/phase3000.json …
node scripts/k6/neural/to-tza.mjs <copy>/fixtures/k6-neural/phase3000.tza --json=$N/phase3000.json
# report rows (frozen copy, GPU lock): reference-report.mjs --headless --groups=<K6.N 16 + k74-*> --rows=neural --reuse \
#   --query='ao=1&mlpUrl=/fixtures/k6-neural/phase3000.tza&mlpExtra=phase[&shadowResMax=256]'; table: scratchpad table.mjs
# K6.Nb-c: scene-finetune.mjs targets --lights=5 --voxels=500 --paths=512 --workers=8; dump (Metal, GPU lock); refeature;
#          tune [--with-sun] [--gpu]; the .tza go to the copy's fixtures/k6-neural/ only
```

The scratchpad (`scratchpad/K6.Nb2/`) holds the logs, tables, reports and networks; the references were seeded from K6.R2's
and K7.4's runs (`seed-refs.mjs`; K7.4's caches lacked `&batches=`: Trap).

## 8. What is left

- K6.Nb2-b: a per-voxel check of the absorbing bunny's own medium (§2 point 2), K6.Nb-c's pipeline on the bunny (his asset:
  evaluation only).
- K6.Nb2-c: the GPU per-scene fine-tune design, if the owner says yes (§5 Q2).
- K6.Nb2-d: a phase-weighted (dipole) 'neural' output for forward-peaked media (§4).
- K6.Nb2-e: a retrain that keeps smoke (§5 Q3).
