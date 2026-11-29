# The phase default and the 'neural' gate: one brief for #1, #49, #31, #28, #45, #46, #16, #32

2026-11-29 (K6.Nb2-b-a). Evidence only: no default, decision, weight or kernel changed. Numbers are luminance bias against
the path-traced reference unless a row says otherwise, 'frame' lighting, default 'neural', grid side 64. Sources: handoffs
[K7-4](../../../archive/handoffs/K7-4.md) §1, [K7-4bc](../../../archive/handoffs/K7-4bc.md),
[K7-4a-2](../../../archive/handoffs/K7-4a-2.md), [K6-Nb2](../../../archive/handoffs/K6-Nb2.md),
[K6-Nb2-b](../../../archive/handoffs/K6-Nb2-b.md), [K6-Nb2-d](../../../archive/handoffs/K6-Nb2-d.md) (its WDAS rows as
corrected) and, marked **new**, [K6-Nb2-b-a](../../../archive/handoffs/K6-Nb2-b-a.md).

**Decided 2026-11-30 (D39): the owner proceeds on every suggestion below.** Correction from the flip
([K7-4d](../../../archive/handoffs/K7-4d.md)): the #1 row's "K3.9 goldens do not move" was wrong for 'frame' lighting.
`k3-timing` sets dual-lobe on the volume, which only 'volume' lighting reads, so its 'frame' frames used the renderer's
default: the two K3.9 'frame' goldens and `wdas-sparse-frame` moved with the flip.

## 1. What the new measurement says (#49's settling test)

The 'neural' frame bias of each gate scene, split into terms (percentage points; `bunny-decompose.mjs`):

| term | absorbing bunny DL (64 / 96) | thin bunny DL | smoke DL | WDAS DL (64 / 80) | absorbing bunny HG (64 / 96) | thin bunny HG | WDAS HG (64 / 80) |
|---|---|---|---|---|---|---|---|
| isotropic exit, perfect fluence | +14.5 | +16.1 | +2.9 | −2.9 | +175.8 | +202.6 | +24.7 |
| **network fluence error** | **+1.1 / +2.1** | **−9.4** | **−5.6** | **−31.7 / −21.6** | **+12.3 / +22.4** | **−14.8** | **−31.1 / −11.5** |
| of it: the HG 0.8 training phase | −0.3 / −2.1 | −5.3 | −8.3 | −14.8 / −14.8 | (same phase) | (same phase) | (same phase) |
| of it: the grid medium in the target | +1.8 / +1.5 | −1.4 | +0.4 | −12.8 / −2.8 | +14.3 / +10.2 | −3.6 | −23.5 / −4.9 |
| of it: the fit | −0.4 / +2.7 | −2.8 | +2.3 | −4.1 / −3.9 | −1.7 / +11.9 | −11.8 | −6.9 / −6.7 |
| grid (fluence lookup + direct) | −22.5 / −7.9 | +0.9 | −0.9 | +3.3 / +0.7 | −33.2 / −12.2 | −1.4 | +4.3 / +1.5 |
| residual (gather) | +1.7 / +2.8 | +1.6 | +1.6 | −0.3 / +0.2 | +12.9 / +20.3 | +7.9 | −1.2 / −0.1 |
| **report frame** | −5.3 / +11.6 | +9.1 | −2.0 | −31.6 / −23.5 | +167.9 / +206.3 | +194.3 | −3.4 / +14.7 |

**The ±3-point criterion fails on every new column** (5.6 to 31.7 points; only the absorbing dual-lobe bunny passes).
Three things follow:

1. Frame rows near zero are cancellations: smoke −2.0 = exit +2.9 and network −5.6; WDAS HG −3.4 = exit +24.7 and network
   −31.1; thin bunny +9.1 = exit +16.1 and network −9.4.
2. On dual-lobe scenes the largest network piece is the phase the shipped network was trained for (HG 0.8): 5 to 15 points.
   A retrain can remove it; it is not an exit error.
3. WDAS's −31.6 % is all network: phase −14.8, the 64-side grid medium −12.8 (−2.8 at side 80), fit −4.1.

## 2. The decisions, in dependency order

| # | question | evidence | suggestion | cost | depends on |
|---|---|---|---|---|---|
| **#1** | Make `'dual-lobe'` 0.8 / −0.3 / 0.2 the default phase (his v0.30 default)? | K7.4, 6 scenes, each phase against its own reference: median error 19.9 % vs 37.3 %, worst \|bias\| 32 % vs 194 %, mean \|bias\| 13.1 % vs 69.2 %. Oracle, perfect fluence, 8 + 8 scenes: the isotropic exit is 8.4 % off with dual-lobe, 105.7 % with HG. **New:** HG's one good row (WDAS −3.4 %) is a cancellation; at side 80 it is +14.7 %. The flip's known cost (WDAS −32 %) is 15 points of training phase, which #16 can remove | **yes** | Default-phase images move (+2 to +27 % luminance on the report scenes). Code: one default in `core/frame/settings.ts`, one in `three/frame/volume.ts`, two unit expectations (`test/three/frame.test.ts`), docs page + snippet, CHANGELOG "Changed", DIVERGES V67, a DECISIONS row. By reading the harnesses: the k3 parity scenes, the K6.R report, K3.9 goldens and gallery demos 10–12, 15–17 set dual-lobe already and do not move; `k6-frames` frames drawn through `k3-frame-shadows` and `k6-occluders` (no phase set) do. Not rendered | — (first) |
| **#28** | Keep `msExit` internal and off? | K7.4c: HG + `'hg'` 24.2 % mean, worst 43.6 %; dual-lobe + isotropic 13.1 %, worst 31.6 %; `'hg'` moves every dual-lobe group 5–23 points down | **yes** | none | #1 yes makes it moot for the default; #1 no leaves HG users at +168 … +194 % without it |
| **#45** | Build the two-moment exit? | Oracle, perfect moments: HG 105.7 → 7.9 %, dual-lobe 8.4 → 5.3 % mean, but albedo-1 dual-lobe clouds 4–13 points darker (WDAS −2.9 → −7.3, plume −1.4 → −9.4). **New:** after a perfect network the exit is what is left on the dual-lobe bunnies (+14.5, +16.1) | **no for 0.2; park** | +24 B per grey grid voxel (+50 %), +72 B spectral, two more outputs in four kernels, a trained head | #1 yes: contingent on #16's result. #1 no: run its CPU settling test now |
| **#46** | `'hg-chroma'` as the default exit of spectral presets? | K7.4a-2: rgb spread 12.0 → 3.6 points over 7 groups at unchanged luminance, but haze 2.4 → 11.3 and 'volume' lighting widens | **no for 0.2; keep internal** | none | #28 (same setting). Its haze fix needs #45 |
| **#49** | Judge networks against the perfect-fluence baseline, or drop the exit-dominated groups from the gate? | **New, §1:** the settling test fails. The network term is 5.6–31.7 points on thin bunny, smoke and WDAS; "exit-dominated" holds for the absorbing dual-lobe bunny only | **no as worded.** Keep every group in the gate; report the network term beside each decomposed group and aim retrains at it | One Metal dump and CPU minutes per scene and candidate (7 dumps here: under 4 min of GPU) | #1 (the term is measured against the default phase) |
| **#31 Q3** | The gate metric | A perfect-fluence network would move the four dual-lobe scenes' mean \|bias\| 12.0 → 7.2 % (WDAS −31.6 → +0.1, thin bunny +9.1 → +18.5, smoke −2.0 → +3.6, absorbing bunny −5.3 → −6.4): mean \|bias\| still rewards the right network | **keep mean \|bias\| over the K6.N 16 as the ship gate; add the median, the HG / dual-lobe classes and the network term as reported columns** | report script columns | #49 |
| **#31 Q1** | Keep `VDBFrameMlp.extra: 'phase'` (experimental)? | K6.Nb2: one network serves both phases with it (HG class 76.6 → 68.7 %); no shipped network uses it | **keep, and `'g'`, until #16 picks one** | 70 B of WGSL per MLP kernel | #16 |
| **#16** | A dual-lobe retrain that keeps smoke | K6.Nb2: dual-lobe training gains 10–11 points on WDAS, loses 12 on smoke (+11.5 %). **New:** WDAS has 14.8 points of training phase to gain; smoke's target is its perfect-fluence frame (+3.6 %), not the shipped −2.0 %, so the phase networks overshoot it by 8 points, not 13 | **do it once #1 is yes: train the default network for the default phase** | T3, about a day without timings: datasets and trainer exist (`--phase=dual-random`, K6.Nb2 §7); one report run of the 16 + k74 groups (references reusable) and one decomposition per candidate. Changes `vdbFrameNeuralWeights`: every default 'neural' frame moves, k6-frames re-baselined | #1; not #49 (the hold on it rested on "any network moves these frames 1–2 points", true for one group) |
| **#32** (= #31 Q2) | Build the GPU per-scene fine-tune? | K6.Nb2: +10.3 to +13.9 points on WDAS with the sun held out. **New:** of WDAS's 31.7 network points, 14.8 are the phase (#16 takes them without scene data) and 12.8 the 64-side grid (side 80 takes 10); about 4–7 points are left for a per-scene step | **not now: re-measure against #16's network at side 80; build the design only if 10 points remain (D38 (3))** | a new tool class; per-scene weights derive from the asset (D35 (2)) | #16 |
| **#31 Q4** | A design note for a phase-weighted 'neural' output | Done (K6.Nb2-d): the dipole loses to K7.4c's model (32.8 / 11.2 vs 21.3 / 10.6 %) | answered by #45 | none | — |

## 3. If the owner accepts every suggestion

| issue | outcome |
|---|---|
| #1 | The phase half closes with a decision row; the flip is agent work (T2, small: defaults, two unit expectations, docs, CHANGELOG, a `k6-frames` before / after on SwiftShader). The rest of #1 (spectral, emission resolution, jitter) is answered in K7.4: the issue closes |
| #28 | Closes (kept internal, off) |
| #45 | Stays open, parked: reopen after #16 with the dual-lobe bunnies as the test |
| #46 | Closes as "no for 0.2" (the setting stays internal); reopens only with #45 |
| #49 | Closes as "no; the network term becomes a reported column" |
| #31 | Closes: Q1 keep, Q2 → #32, Q3 as above, Q4 → #45 |
| #16 | Becomes agent work (T3, about a day), blocked only by the #1 flip. Reworded: the default network for the default phase; smoke's target is +3.6 ± 3 % |
| #32 | Stays open, parked behind #16 |

## 4. Where this contradicts earlier suggestions

- **#49 said yes; the test says no.** The baseline gate was proposed because the network looked right everywhere and only
  the exit was wrong. That holds on one group.
- **#16 was put on hold behind #49.** It should not wait: WDAS, thin bunny and smoke carry 5.6 to 31.7 points a network
  can change.
- **K7.4's con for dual-lobe, "HG stays the better choice for thick cumulus with 'neural'", does not hold.** WDAS HG −3.4 %
  is an exit overshoot (+24.7) hidden by a 64-side grid error (−23.5); at side 80 the HG frame is +14.7 %.
- **#32's "yes, as a design first" weakens**: most of the measured per-scene gain is the phase and the grid side.
- **K6-Nb2-d's WDAS oracle rows traced a scrambled medium** (a transposed lattice, fixed). The corrected rows change no
  conclusion of #45.

Not on the list, but the same evidence: `shadowResolutionMax` (off by default, D37 (4)) is worth 10 points on WDAS
dual-lobe (grid medium −12.8 → −2.8) and removes the HG cancellation.
