# K6.Q1d handoff: `ambientPhase: 'dipole'` the 'volume' default (D38 (1)); 'frame' lighting's phase-weighted distant light (D38 (2), V186)

Task: TASKS K6.Q1d. Tree: main `1623286`. Quality only, no timings (D25; load average 60–140 during the whole task). The
reference report: installed Chrome headless on the owner's Mac (adapter "apple metal-3") from a frozen copy, the K6.Q1b / K6.Q1c
reference renders reused (`--reuse`; the report logs "(reused)" for every group; the reference inputs are unchanged). The
'volume' rows reproduce K6.Q1c's numbers to the digit (WDAS + ambient +3.7 / +18.9 %, smoke + ambient −7.9 / +3.5 %), a check
that the reused references and the report setup match. Every e2e on SwiftShader from frozen copies (ports 5351, 5358).

## 1. `ambientPhase: 'dipole'` is the 'volume' default (D38 (1))

`core/frame/settings.ts`: `vdbFrameDefaultInternalSettings().ambientPhase` is `'dipole'`; the setting stays internal
(`VDBFrameInternalSettings`). It weights only non-diffusion totals, so the frames that move are 'volume' frames with ambient,
hemisphere or light-probe light AND multiple scattering off or `'octaves'` ('neural', the default mode, runs as diffusion in
'volume' lighting: unchanged). The k6-core probes set the phase explicitly (unchanged); k3-frame and k6-scene now default to
'dipole' for 'volume' scenes, and `?aoPhase=isotropic` gives the old estimate. The reference report's scene groups list
"volume core ms off" (now the dipole) and "volume core ms off, phase isotropic" (the old default) instead of the K6.Q1c
"phase dipole" row.

## 2. 'frame' lighting's phase-weighted distant light (K6.Q1d, V186)

The K6-Q1c §4 design, built as written, grey and spectral.

**Setting.** Internal `ambientPhaseFrame: 'isotropic' (default) | 'dipole'` (`VDBFrameInternalSettings`). A separate setting
because the two defaults differ until the owner decides 'frame' (§6); harness `?aoPhase=dipole` sets both (k6-core, k6-scene,
k3-frame), any other value sets `ambientPhaseFrame` to 'isotropic'. 'dipole-ms' has no 'frame' form (rejected in K6.Q1c).

**Transmittance pass.** The pass already marches every pair's two totals (pair 0 reuses the sky marches). It now also
accumulates Σ_k (T⁺_k − T⁻_k) ω_k and multiplies by the renderer's M⁺ / 2 rows (`VdbFrameLights.ambientDipole`, packed since
K6.Q1c): b, view-independent, so the transmittance is not redrawn when the camera moves. Grey: one rgba16float target per
cascade (b.xyz, w 0; 0 where no extinction is within half a voxel). Spectral: b of each channel, 3 targets per cascade, written
by group 0's invocations (one dispatch over the groups as before; no new binding, the targets sit in the same stack texture).

**Layout (the spectral question, resolved).** The dipole targets go after every slot-group target in the stack: layout index
`4C + c` grey and `3·G·C + 3c + k` spectral (C the allocated cascades, G the kept slot groups), and the uniform
`transmittanceOrigin[VDB_FRAME_DIPOLE_ORIGIN + c]` (spectral `+ 3c + k`) with `VDB_FRAME_DIPOLE_ORIGIN` = 48 (after the 3 · 4 · 4
spectral entries; the array grows 48 → 60 entries, +192 B of uniform, the WGSL text the same length). So spectral needed
no repacking of group 0 (which has no spare channel), no extra storage binding (the trap's limit of 4), and no new texture.
The targets exist only while the setting is on: `#ensureGrid` reallocates on a toggle, `vdbFrameStackTargets` /
`vdbFrameFitGridResolution` take a `dipole` flag (the device clamp sees one more target per cascade), the transmittance
signature includes it, and the kernels write and read the targets only when `ambientDipole[1].w` (the 'frame' mode,
packed only when allocated) and the pair count are set.

**Gather.** Grey: `vdbFrameDensitySums` scales V up and V down (fourth target z, w) at each volume's visible position by
`vdbFrameAmbientWeight` = the K6.Q1c `vdbFrameAmbientPhaseFactor` with one pair (a = (V up + V down) / 2, b·r from the
cascade-blended dipole target, r the froxel's view ray, each HG lobe clamped on its own), green channel: the slots hold the green
phase, so grey media with a per-channel g (`phaseGExponent`) use the green g for the distant light (V186). Every distant term
reads those visibilities, the 'outward' environment included (as the isotropic AO did). Spectral: the lighting pass (ambient,
SH probe, hemisphere at the summed position) and the 'outward' term of the density pass scale each channel's visibilities by
`vdbFrameSpectralAmbientWeight` (per-channel b and g). Not on diffusion totals (`lighting.x > 0`): 'neural', diffusion,
two-sided, 'mlp' and 'multi-scale' frames are unchanged (the report's "neural, phase dipole" rows equal "neural").

**Memory per grid voxel** (rgba16float = 8 B): grey 32 B transmittance + 8 shadow grid + 8 environment grid = 48 B →
**56 B with the dipole (+8 B, +17 %)**: side 64, one cascade 12 → 14 MiB; side 128, 96 → 112 MiB. Spectral, all 4 slot groups
kept: 96 B transmittance + 8 shadow + 8 absorption + 8 environment = 120 B → **144 B (+24 B, +20 %)**. Nothing is allocated
with the setting off (the default).

| piece | where |
|---|---|
| settings | `core/frame/settings.ts` (`ambientPhase` default 'dipole', `ambientPhaseFrame`) |
| uniforms | `core/frame/uniforms.ts` (`VDB_FRAME_DIPOLE_ORIGIN`, `transmittanceOrigin` 60 entries, `ambientDipole[1].w` the 'frame' mode) |
| limits | `core/frame/limits.ts` (`vdbFrameStackTargets(…, dipole)`, `vdbFrameFitGridResolution(…, limits, dipole)`) |
| renderer | `core/frame/renderer.ts` (`#frameDipole`, `GridTextures.dipole`, layout, origins, packing, signature) |
| WGSL | `core/frame/wgsl/lighting.ts`: both transmittance kernels (the dipole sum, the stores), both 'frame' gathers (`vdbFrameDipoleAt`, `vdbFrameAmbientWeight`, `vdbFrameSpectralDipoleAt`, `vdbFrameSpectralAmbientWeight`; the `ambientPhase` chunk) |
| twins | `tools/frame/ambient.ts` (`vdbFrameAmbientDipole`, `vdbFrameSpectralAmbientDipole`, `vdbFrameAmbientPhaseWeight`), `stack.ts` (`modes.ambientDipole` → `dipole`; `vdbFrameStackTarget`), `spectral-stack.ts` (`ambientDipole` → group 0's `dipole`; the spectral `environmentAt` gets the ray), `grid.ts` / `spectral.ts` (`ambientWeight` in the density and lighting twins); all tools internals |
| harness | `k6-core.ts` (frame and spectral frame probes compare the dipole targets and pass the weight; `?mutate=ao-phase` drops b from both), `k6-scene.ts`, `k3-frame.ts` (`?aoPhase=`), `scripts/k6/reference-report.mjs` (rows) |
| tests | `test/tools/frame-ambient.test.ts` (+3: exact b for a linear T, 1–3 pairs in span; stored b + the gather's weight = the 'volume' factor for random totals, rays, phases and spectra; unoccluded b = 0), `frame-spectral-stack.test.ts` (+2: grey b in the fifth target, absent without the matrix, 0 where empty; spectral group 0 of a grey medium = grey b in each channel), `test/core/frame/frame.test.ts` (+1: target counts and the clamp with the dipole) |

No public export, no api-surface change, no change to the VDB module.

## 3. Reference (luminance bias Σ Y / Σ Y_ref − 1 over the volume pixels; median relative error in brackets)

**Distant light alone (the V128 groups; 'frame' ms off, AO on, vs the single-scattering reference).** The `-iso` column is
the same scene with an isotropic phase (the target level; it does not move with the setting: g = 0 gives weight 1).

| group | grid 64 isotropic | **grid 64 dipole** | `-iso` grid 64 | side 128 isotropic | **side 128 dipole** | `-iso` side 128 |
|---|---|---|---|---|---|---|
| WDAS, ambient | +145.6 % (213.4) | **+29.4 % (21.6)** | +40.9 % | +89.1 % (138.1) | **+3.5 % (17.5)** | +8.5 % |
| WDAS, light probe | +162.4 % (198.6) | **+34.7 % (19.7)** | +29.9 % | +101.7 % (124.7) | **+6.7 % (24.2)** | −0.1 % |
| smoke, ambient | +24.3 % (26.5) | **−11.1 % (17.8)** | −5.9 % | +24.1 % (25.2) | **−11.0 % (17.0)** | −6.1 % |
| absorbing bunny, ambient | +34.4 % (48.3) | **−27.4 % (39.2)** | −26.6 % | +61.6 % (91.9) | **−14.6 % (29.0)** | −11.7 % |

Mean |bias|: 91.7 → 25.7 % (grid 64), 69.1 → 9.0 % (side 128). Every row lands within 6 points of its isotropic-phase row,
as 'volume' did in K6.Q1c: the phase weight is no longer the error; what remains is the grid (64³ vs 128³) and the pair
quadrature.

**Full scenes ('frame' ms off vs SS; the adaptive grid is `shadowResolutionMax` 200, K6.Q1b).** Sun-only 'frame' errors
(K6.Q1b, the same scenes without the distant light) for context: WDAS +22.4 % (grid 64) / +1.1 % (side 80); smoke −4.8 %;
absorbing bunny −28.1 % (64) / −11.5 % (96); spectral bunny −4.8 %.

| group | grid 64 isotropic | **grid 64 dipole** | adaptive isotropic | **adaptive dipole** |
|---|---|---|---|---|
| WDAS + ambient | +45.2 % (44.8) | **+24.2 % (25.1)** | +17.7 % (19.6) (80) | **+2.2 % (8.5)** |
| WDAS + probe | +57.8 % (56.8) | **+26.6 % (25.7)** | +27.0 % (27.2) (80) | **+3.8 % (9.3)** |
| smoke + ambient | +4.5 % (12.8) | **−7.1 % (8.8)** | (64: same) | (same) |
| smoke + hemisphere | +1.7 % (9.4) | **−5.9 % (7.0)** | (64: same) | (same) |
| absorbing bunny + ambient | −16.9 % (20.9) | **−28.6 % (28.8)** | +1.7 % (10.0) (96) | **−12.7 % (13.2)** |
| absorbing bunny + hemisphere | −20.8 % (23.1) | **−28.2 % (28.1)** | −2.8 % (9.1) (96) | **−12.0 % (12.4)** |
| spectral bunny + hemisphere (per channel) | +7.8 % | **−6.7 %** | (64: same) | (same) |

Mean |bias| over the 7 rows: grid 64 22.1 → 18.2 %; adaptive 9.0 → 7.2 %.

Reading it (the K6.Q1c pattern, in 'frame'):

1. **Each scene moves to its sun-only error**: WDAS + ambient / + probe +24.2 / +26.6 % at grid 64 (sun only +22.4 %), +2.2 /
   +3.8 % with the adaptive grid (sun only +1.1 %); absorbing −28.6 % (sun only −28.1 %), −12.7 % adaptive (−11.5 %); smoke
   −7.1 % (−4.8 %).
2. **The large clouds gain**: WDAS's medians halve or better (44.8 → 25.1, adaptive 19.6 → 8.5).
3. **The small media's whole-scene bias magnitude grows** (smoke +4.5 → −7.1 %, absorbing −16.9 → −28.6 %): the isotropic
   overshoot of the distant light no longer hides the sun's undershoot. Their median gets better on smoke, worse on the
   absorbing bunny (20.9 → 28.8).
4. **Octaves** (ms 'octaves' vs the MS reference; weighted, as 'volume'): WDAS + ambient −55.2 → −58.3 %, + probe −55.4 →
   −59.9 %, smoke + ambient −47.5 → −50.1 %, + hemisphere −45.8 → −47.4 %, absorbing + ambient +56.4 → +46.1 %, + hemisphere
   +59.6 → +53.2 %, spectral −20.2 → −23.5 %: octaves' own MS deficit or surplus dominates; mixed.
5. **'neural' (the default MS mode) does not move** (diffusion-class totals stay unweighted), so a default 'frame' scene is
   unchanged by the setting.

## 4. Gates

| gate | result |
|---|---|
| `pnpm typecheck` | 0 |
| `pnpm test` | 119 files, 2728 passed, 30 failed, 23 skipped under load avg 60–140; every failure is in an unrelated tools file (points-hostile timing budgets, fixed per-test timeouts of compute / collapse / inactive-values / native-order / parse-vdb / resample / vdb-samples-k42 / vdb-vec3 / wvdb-k413). Rerun with `--testTimeout=120000`: 25 still fail, all hard-coded timing budgets (`points-hostile`) or per-test/hook timeouts that override the flag (compute, vdb-samples-k42, wvdb-k413); none imports the frame code. The frame, ambient and spectral-stack files pass (210 / 210) |
| `pnpm docs:check` | 53 blocks match |
| `pnpm wgsl:size` | 464 variants match (the VDB module is untouched) |
| frame size snapshot | rewritten on purpose (`K6_WRITE_SIZES=1`): grey 'frame' gathers (5 kinds, 9 variants) +1766 B minified (the `ambientPhase` chunk, the dipole sampler and weight), spectral 'frame' gathers (3 kinds, 6 variants) +2127 B, grey transmittance (4 kinds) +435 B, spectral transmittance +757 B; the other 50 of 68 kernels unchanged (`transmittanceOrigin`'s 48 → 60 keeps the text length); all within their caps |
| `e2e/k6-ambient.spec.ts`, the 13 "phase-weighted dipole" rows (6 K6.Q1c 'volume' + 7 new 'frame') | 13 passed (the spectral pair after a fix, §5) |
| `e2e/k6-core.spec.ts` compile probes (grey; spectral + tier1) | **both pass** (frozen copy, port 5358; the grey one timed out once at 15 min while the after-set rendered beside it, then passed alone in 11.2 min) |
| `e2e/k6-frames.spec.ts` vs main (before: `git archive 1623286`, port 5351; after: frozen copy, 5351) | **108 / 108 identical** (max 0/255). The 'volume' default moves nothing in the set because no 'volume' frame there combines ambient, hemisphere or probe light with multiple scattering off or octaves: its ambient-class 'volume' frames (smoke-volume-hemi, scene-wdas-probe-volume, scene-bunny-absorbing-hemi-volume, the jitter-temporal one) run the default 'neural', i.e. diffusion in 'volume' lighting, whose totals stay unweighted, and his ms-off Step 1 scenes have no light that runs the AO pairs; 'frame' is off by default. Two frames added to gate the weight (K6.Q1d): `scene-smoke-hemi-volume-q1d-ms0` (the 'volume' default, ms off) and `scene-smoke-hemi-frame-q1d-ms0-dipole` (`aoPhase=dipole`); rendered in both trees, they move by design: max 15 / 11 of 255, 10.4 % / 10.3 % of pixels over 1/255, 90 % of the changed pixels darker, mean −3.1/255 (the report's smoke + hemisphere ms-off rows: +0.8 → −6.8 %, +1.7 → −5.9 %). The before-set has them now (copy the spec into the old tree) |

New k6-ambient rows (2 f16 ulp, ≤ 0.1 % over; mutations over / compared):

| probe | transmittance (max ulp, over / compared) | gather | mutations |
|---|---|---|---|
| frame, dipole, single scattering, 4 pairs | 0.51, 0 / 20480 | 0.70, 0 | ao-phase 1305 (t) + 579 (g); ao-pairs 2544 (t) |
| frame, dipole, single scattering, 4 pairs, two cascades | 82.8, 8 / 40960 (*) | 0.62, 0 | ao-phase 2522 (t) + 579 (g) |
| frame, dipole, 'octaves', 3 pairs, Lorenz-Mie | 0.53, 0 / 20480 | 0.72, 0 | ao-phase 1225 (t) + 583 (g) |
| frame, dipole, 'outward' environment, 4 pairs | 0.51, 0 / 20480 | 0.66, 0 | ao-phase 1305 (t) + 583 (g) |
| frame, dipole, diffusion (unweighted), 4 pairs, sparse, two groups | 0.66, 0 / 20480 | 2.05, 1 | ao-phase 877 (t); ao 249 (g) |
| spectral frame, dipole, single scattering, 4 pairs | 1.04, 0 / 36864 | 0.69, 0 | ao-phase 3915 (t) + 584 (g); ao-grey 2410 (t) |
| spectral frame, dipole, 'outward', 3 pairs, two cascades | 114.9, 8 / 73728 (*) | 0.70, 0 | ao-phase 7169 (t) + 581 (g) |

(*) The 8 outliers are not the dipole: the same query without `aoPhase` gives the same 8 / 32768 at the same texel (cascade 1,
target 1, a slot's direct transmittance, 0.01217 vs 0.01213) — a march crossing the cascade boundary, as before this change.
The 1 gather value over on the sparse two-group row matches K6.Q1's "diffusion, 7 pairs, sparse, 2 groups" row (2.11 ulp, 1).

## 5. Found on the way

- The first spectral 'frame' gather declared `let weight` beside the function's own `weight` (the spectral density sums'
  channel mean, the lighting pass's `sums.a.w`): a WGSL redeclaration that invalidated every spectral 'frame' gather pipeline,
  setting on or off. The unit tests (no WGSL compiler) and the size snapshot did not see it; the k6-ambient spectral rows did
  (uncaptured "Invalid ComputePipeline"). Renamed `phaseWeight`; the spectral report group was rendered again after the fix.
  A compile probe catches this class: run `?probe=compile` (and `&spectral=1`) after any WGSL edit.

## 6. Owner question: the 'frame' default

**`ambientPhaseFrame` default.** Suggestion: make 'dipole' the 'frame' default too, for the same reasons as D38 (1), then fold
the two settings into one internal `ambientPhase` (K6.Q1d-a).
- Pros: the same evidence as 'volume' in K6.Q1c. Distant light alone: mean |bias| 91.7 → 25.7 % (grid 64), 69.1 → 9.0 % (side 128),
  each row at its isotropic-phase level. Full scenes reach their sun-only error (WDAS + ambient / + probe +17.7 / +27.0 % →
  +2.2 / +3.8 % with the adaptive grid). Both lightings would then estimate the distant light the same way. b is
  view-independent (no extra redraws) and the gather cost is one more target sample per volume and froxel.
- Cons: +8 B per grid voxel always (+17 %; spectral +20 %), for a term that the default MS mode ('neural') does not read, so
  default scenes pay memory for nothing. The small media's whole-scene bias grows by 7–12 points (smoke +4.5 → −7.1 %,
  absorbing −16.9 → −28.6 % at grid 64). Octaves rows are mixed.
- Middle option: allocate the targets only when they are read (ambient-class light, `ambientOcclusion` on, multiple scattering
  off or `'octaves'`) and make 'dipole' the default. Default scenes then pay nothing, at the cost of a reallocation when a host
  switches the MS mode.
- Test that settles it: the same report with the sun's undershoot fixed (the K6.Q1c question), or a timing of the gather's
  extra sample on a quiet machine (K6.T) if memory and cost decide.

## DIVERGES

V186 (the 'frame' per-voxel dipole, internal); V128 and V185 updated (the 'volume' default, D38 (1)). Start number V186 as
briefed; the lead renumbers at merge.

## Follow-ups (TASKS)

K6.Q1d-a: the 'frame' default (owner), then one `ambientPhase` setting and 'dipole-ms' deleted with the A/B settings.
