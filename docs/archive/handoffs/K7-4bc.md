# K7.4b, K7.4c (and K6.R2-a question 2): his diffusion rule in absorbing media; an anisotropy-aware exit of the scattered light

Branch `worktree-agent-aac7b629436758819`, from main `e267264`, main merged again at `fcd9917` (K7.4a). Not pushed, not
merged into main. No timings (D25 / D38: load 40–130 during the run). Reference report on installed Chrome headless, Metal
("apple metal-3"), from a frozen copy with its own Vite (`--base`), under the GPU lock; every probe on SwiftShader.

## 1. K7.4b: 'frame' diffusion = ms off on the absorbing bunny (and K6.R2-a question 2)

**Answer: his rule, not a bug. Kept (V228).**

His 1D diffusion total (`frameShadowStep` / `frameShadowDepth`, frameShaderChunks.js L330–352 at `75e7345`, unchanged at
v0.32.0; ours is a line-for-line port in `core/frame/wgsl/chunks.ts` and `tools/frame/index.ts`):

    depth = min(τ, τ_eff + log(1 + 0.75 τ_r)),  per unit extinction τ_eff = sqrt(3 a (a + α m)), τ_r = α m

with a = 1 − α (α the albedo's Rec. 709 luminance, `frameShadowAbsorption`) and m = 1 − ḡ (`getFrameMultipleScattering`).
When sqrt(3 a (a + α m)) ≥ 1 the diffusion branch is never smaller than τ (the log term only adds), so the total IS the
direct transmittance and the scattered part total − direct is exactly 0. Solving 3 x (x + (1 − x) m) = 1 for x = 1 − α:

| phase | m | albedo at or below which diffusion adds nothing |
|---|---|---|
| dual-lobe 0.8 / −0.3 / 0.2 (the report scenes) | 0.42 | 0.522 |
| HG 0.8 | 0.2 | 0.468 (at 0.5 the branch wins only past τ ≈ 14; the marches stop at 6 'frame' / 8 'volume', and e^-14 is far below f16) |
| the k6-core probe's 0.6 / −0.3 / 0.2 | 0.58 | 0.563 |

Physically it is the diffusion approximation's own limit: the homogeneous mode exp(−σ_tr z) decays faster than the beam
when σ_tr ≥ σ_t, and his total keeps only that mode; the particular solution that follows the beam (his 'two-sided' has it:
p · beam) is dropped. K7.3's 'multi-scale' (ours) sums each level with the same depth, so it inherits the rule.

Evidence:
- k6-scene `bunny-absorbing` at 640 × 360 (SwiftShader): 'frame' ms off = diffusion = 'multi-scale' byte for byte, AND
  'volume' ms off = 'volume' ms on byte for byte. K7.4 §1.5's "'volume' diffusion differs" compared the 'volume' row with
  the 'frame' rows: that is the 64³ shadow grid ('frame' SS −28.1 % vs 'volume' −9.8 %, K6.R1), not multiple scattering.
- k6-core `?probe=frame&albedo=<a>` (new: dense probe scene, no albedo channel, base colour a on all three volumes; the
  result's `scattered` counts transmittance slot voxels with total > direct on the GPU targets and in the twin's):

| query | GPU: voxels with total > direct / slot voxels (3023 shadowed) | twin |
|---|---|---|
| diffusion, albedo 0.5 | **0** / 12288 | **0** |
| 'multi-scale', albedo 0.5 | **0** | **0** |
| diffusion, HG, albedo 0.5 | **0** | **0** |
| diffusion, albedo 0.9 | 3022 (sum 206.7) | 3023 (206.7) |
| 'two-sided', albedo 0.5 | 1273 (152.6) | 1278 (152.6) |
| 'neural', albedo 0.5 | 3921 (507.5) | 3921 (507.5) |

  Twin parity holds in every row (0 transmittance values over 2 f16 ulp). E2E: `e2e/k6-core.spec.ts` "K7.4b probe" (4 rows).
- `packages/vdb/test/tools/frame-ms-exit.test.ts` pins the threshold (depth = τ exactly at albedo 0.5 for m 0.42 / 0.58 / 1,
  for τ up to 30; HG m 0.2 only past τ ≈ 14; the branch wins at 0.9).

**Owner recommendation (K6.R2-a q2).** Keep his rule in diffusion (his parity: his captures with diffusion are albedo-1
media, which the rule does not touch) and in 'multi-scale' (not a default candidate, K6.3a / K6.R2). The default 'neural'
carries the multiple scattering of absorbing media (absorbing bunny −5.3 %); 'two-sided' −30.7 %. Pros: no image moves, his
diffusion stays his. Cons: diffusion and 'multi-scale' show an absorbing medium at single scattering (−57 % vs the
reference, which carries +70 % over SS there). If either mode is ever a default candidate, K7.4b-a adds two-sided's beam
term to the 1D total. Settling test: the absorbing-bunny groups (`bunny-absorbing`, `-ambient`, `-hemi`) of the reference
report with that change.

## 2. K7.4c: an anisotropy-aware exit of the scattered light

### 2.1 Why not 'dipole-ms'

K6.Q1c's 'dipole-ms' weighted the AO pair totals (the DISTANT light) in diffusion mode: those totals are the two-sided
isotropic diffusion, a flux split whose sum is the white-furnace invariant, and weighting them moved every MS row 5–12 points
further from the reference (diffusion was already −30 … −65 % short, so any darkening looked worse). K7.4c's overshoot is a
different term: the scattered part of a SCENE light (the sun), total − direct of the slot, which his `frameShadowedLight`
adds with an isotropic phase. A dipole for it needs the scattered radiance's first moment along the light, which no stored
quantity holds; so the exit needs a model of that moment, not the pair fit.

### 2.2 The model (internal `msExit`, V229, `tools/frame/ms-exit.ts`)

Small-angle transport with Poisson scattering orders: light at optical depth τ toward the light was scattered n ~ Poisson(α τ)
times, and order n has mean cosine ḡⁿ about the light's travel (Legendre coefficients multiply). Its first moment is
F = Σ_{n≥1} P(n) ḡⁿ e^{−(1−α)τ} = D^{1 − α ḡ} − D (D = e^{−τ}, the slot's direct transmittance). Divided by the mode's scattered
total S = total − direct it is the scattered radiance's mean cosine μ, clamped to [0, ḡ] (the first order's). Then:
- `'dipole'`: mix_i max(1 + 3 g_i μ cos θ, 0) (the K6.Q1c per-lobe form);
- `'hg'`: mix_i HG(g_i μ, cos θ) (HG convolution: exact for an HG-shaped radiance; averages to 1 over the sphere).

cos θ is the direct term's. Applied where the gathers add a scene light's scattered part: the grey and spectral 'frame'
gathers (slot totals; grey uses the green channel's factor with the albedo's luminance) and the grey and spectral 'volume'
gathers (per channel). Octaves are excluded (phased already); the environment slot and the distant light are untouched.
Uniform: `vdbFrame.spectral.z` (was spare). K7.4a's per-channel spectral 'neural' kernels write slot totals, so the spectral
'frame' gather covers them (probe row below).

### 2.3 Correctness

- Unit tests (`frame-ms-exit.test.ts`, 13): the closed form equals the Poisson series; limits (small τ → ḡ, a deep reservoir
  → 0, no light / albedo 0 → 0, negative g); 'hg' = the HG convolution and integrates to 1 over the sphere; 'dipole' = the
  per-lobe form; per-channel spectra (clamped ±0.99); Lorenz-Mie uses the table asymmetry; the grey slot factor.
- k6-core (SwiftShader) `?msExit=dipole|hg` on the frame and gather probes, grey and spectral; all within 2 f16 ulp (0 over),
  mutations fail: `ms-exit` (twins exit isotropically) 535 / 583 / 582 / 584 / 272 / 270 over; `wgsl-ms-exit` (the kernel's
  forward lobe g halved) 166 / 530 / 581 / 583 / 265 / 262 over. E2E: 8 rows in `e2e/k6-core.spec.ts` (K6.3 table), incl.
  "frame spectral, exit 'hg', 'neural' per channel (K7.4a kernels)". `-g "K7.4"`: 14 passed after the K7.4a merge.
- White furnace (k3-frame `?furnace=1`, 'frame' neural and 'volume' diffusion, ± `msExit=hg|dipole`): byte-identical
  (mean ratio 1.0017 / 1.0016 in each).
- Default frames: `e2e/k6-frames.spec.ts` `K6_FRAMES_ONLY=scene-` against a `git archive e267264` copy: 10 / 10 identical
  (max 0 / 255). `msExit=isotropic` = default byte for byte.
- Size snapshot (`core/frame/size-snapshot.json`, rewritten on purpose): the 26 gather variants (both lightings, grey /
  spectral / multi-group / stochastic / hook) +1.4–1.5 KB minified each (the `msExit` chunk and the call sites); no other
  kernel moved; all within caps. Regenerated again after the K7.4a merge. `pnpm wgsl:size` (VDB modules) unchanged.

### 2.4 Reference A/B (14 k74 groups; vs the MS reference: luminance bias / median relative error, FLIP)

References: all 28 reused. Dual-lobe scene groups from K6.R2's run (same query); HG scene groups and his-bunny groups from
K7.4's renders with `&batches=65536` patched into the cached query (K6.R2 added the option; 65536 was the fixed cap before;
K6.R2 changed only the environment estimator, which these map-free scenes never run): `scratchpad/K7.4bc/seed-refs.py`.

'frame' lighting, default 'neural':

| group | isotropic (his) | dipole | **hg** |
|---|---|---|---|
| thin bunny HG | +194.3 / 197.1 / 0.137 | −50.6 / 51.3 / 0.080 | **+4.5 / 12.7 / 0.030** |
| absorbing bunny HG | +167.9 / 168.0 / 0.123 | −60.8 / 67.5 / 0.087 | **−19.1 / 27.8 / 0.048** |
| smoke + hemisphere HG | +36.2 / 51.5 / 0.121 | −31.5 / 23.2 / 0.106 | **−17.0 / 21.7 / 0.092** |
| WDAS HG | **−3.4 / 21.0 / 0.108** | −54.9 / 55.7 / 0.200 | −43.6 / 45.6 / 0.166 |
| WDAS + ambient HG | **−2.1 / 15.7 / 0.094** | −39.1 / 40.1 / 0.168 | −31.0 / 33.0 / 0.144 |
| his bunny HG | **−11.3 / 23.1 / 0.075** | −15.0 / 23.2 / 0.076 | −30.0 / 33.0 / 0.094 |
| thin bunny DL | **+9.1 / 10.9 / 0.041** | −26.5 / 23.6 / 0.068 | −15.2 / 12.9 / 0.046 |
| absorbing bunny DL | **−5.3 / 12.5 / 0.048** | −39.2 / 38.5 / 0.095 | −28.6 / 27.5 / 0.076 |
| smoke + hemisphere DL | **−1.2** / 15.3 / **0.085** | −19.9 / 13.1 / 0.094 | −17.1 / 13.6 / 0.092 |
| WDAS DL | **−31.6 / 33.1 / 0.160** | −45.6 / 45.8 / 0.204 | −43.2 / 43.4 / 0.196 |
| WDAS + ambient DL | **−25.5 / 27.6 / 0.149** | −36.9 / 37.8 / 0.188 | −34.9 / 36.0 / 0.181 |
| his bunny DL | **−6.0** / 24.4 / 0.078 | −7.2 / **23.9 / 0.077** | −11.5 / 24.3 / 0.079 |
| mean \|bias\| HG (6) / DL (6) | 69.2 / 13.1 | 42.0 / 29.2 | 24.2 / 25.1 |
| worst \|bias\| HG / DL | 194.3 / 31.6 | 60.8 / 45.6 | 43.6 / 43.2 |

Other modes (HG thin / absorbing / smoke / WDAS; dual-lobe thin / smoke / WDAS):
- 'two-sided' + 'hg': HG **−1.4** / −42.0 / **−5.1** / −61.9 (isotropic: +192.9 / +37.6 / +48.0 / −25.5); DL −15.8 / +9.4 / −43.1
  (isotropic +8.1 / +25.1 / −32.1).
- 'frame' diffusion + 'hg': HG −36.5 / −63.7 (no scattered light, §1) / −62.5 / −91.0 (isotropic +119.2 / −63.7 / −26.0 / −66.4).
- 'volume' ms on + 'hg': HG thin +122.8 → −36.3, smoke −25.2 → −62.2, WDAS −60.0 → −90.5; his bunny 'volume' HG −58.1 →
  −76.5, DL −65.7 → −72.2.

Reading it:
1. The exit is the right lever where single and low-order scattering dominate: thin and absorbing HG media go from +168 …
   +194 % to +4.5 / −19 % with 'hg' (FLIP 0.137 → 0.030 on the thin bunny), and smoke + hemisphere +36 → −17 %.
2. It over-darkens wherever deep multiple scattering dominates: WDAS HG −3 → −44 %, every dual-lobe group 5–23 points
   further from the reference. The model's flux is the forward flux of a thin medium; in a thick cloud the scattered light at
   the lit side is largely diffuse light coming back from depth (moving TOWARD the sun), which S contains and F ignores, so μ
   is too large. 'dipole' (truncated, clamped) is worse than 'hg' everywhere but his DL bunny.
3. Diffusion modes ('frame' diffusion, 'volume') lose more: their S is a 1D slab total that is already short.
4. For comparison, the K7.4 phase question: dual-lobe with the isotropic exit has mean |bias| 13.1 %, worst 31.6 %; HG with
   'hg' 24.2 %, worst 43.6 %. The phase default is the bigger and safer fix.

**Default: unchanged ('isotropic').** It fails the brief's "must not regress the dual-lobe groups" gate.

## 3. Owner question (K7.4c-b)

Keep `msExit` internal and off? **Suggestion: yes.** Pros: no image moves; the data says the dual-lobe phase default
(K7.4 owner question) fixes the HG back-lobe overshoot with less harm (mean 13 % vs 24 %, worst 32 % vs 44 %). Cons: HG
users keep +168 … +194 % on thin / absorbing media unless they set the internal setting (or the phase). Settling test:
K7.4c-a (a thickness-aware μ: scale it by the far side's reduced depth, exp(−τ_r,back), which 'two-sided' marches already and
'frame' would need in the stack), then `node scripts/k6/reference-report.mjs --groups=k74-… --reuse --exits=hg` from a frozen
copy: adopt as a default only if HG thin / absorbing / smoke keep their gains and WDAS HG and every dual-lobe group stay within
2 points of the isotropic rows.

## 4. Files

| piece | where |
|---|---|
| setting | `core/frame/settings.ts` (`VDBFrameInternalSettings.msExit`, default 'isotropic'), `core/frame/renderer.ts` (packs `vdbFrame.spectral.z`), `core/frame/uniforms.ts` (comment) |
| WGSL | `core/frame/wgsl/chunks.ts` chunk `msExit` (`vdbFrameMsExitMean`, `vdbFrameMsExitLobe`, `vdbFrameMsExit`); `wgsl/lighting.ts` grey and spectral 'frame' gathers; `wgsl/gather.ts` grey and spectral 'volume' gathers |
| twins | `tools/frame/ms-exit.ts` (new; `tools/internal.ts`), `tools/frame/grid.ts` (`msExit` in the density twin), `tools/frame/spectral.ts` (lighting twin), `examples/src/harness/k6-core-twin.ts` (both 'volume' twins; mutations `ms-exit`, `wgsl-ms-exit`) |
| harness | `k6-core.ts` (`?msExit=`, `?albedo=` + `result.scattered`, `WGSL_PATCHES['wgsl-ms-exit']`), `k6-scene.ts` and `k3-frame.ts` (`?msExit=`) |
| report | `scripts/k6/reference-report.mjs`: exit rows (`--exits=dipole,hg`) and 'two-sided' rows in every k74 group; refuses a `--port` another server already answers (it had silently rendered a whole run from another worktree's Vite) |
| tests | `packages/vdb/test/tools/frame-ms-exit.test.ts` (13); `e2e/k6-core.spec.ts` (8 K7.4c rows in the K6.3 table, 4 K7.4b rows) |
| docs | DIVERGES V228 (his diffusion rule), V229 (`msExit`); TASKS K7.4b, K7.4c, K6.R2-a, follow-ups K7.4b-a, K7.4c-a, K7.4c-b; PHASES K7 status; CLAUDE.md Traps (3); CHANGELOG Unreleased (Added, internal) |

## 5. Checks

- `pnpm typecheck`: 0. `pnpm docs:check`: 54 blocks match. `pnpm wgsl:size`: 464 variants match (VDB modules untouched).
- `npx vitest run --testTimeout 120000` after the K7.4a merge: 128 files, 2887 passed, 24 skipped, 0 failed. (Before the
  merge, at load 60–100: 11 failures, all load-bound in `points-hostile`, `compute`, `vdb-samples-k42`, `wvdb-k413`, plus
  the deliberate size snapshot, then rewritten.)
- E2E (SwiftShader, port 5363): `e2e/k6-core.spec.ts -g "K7.4"` 14 passed; `e2e/k6-frames.spec.ts` `scene-` set 10 / 10
  identical vs `e267264` (rendered before the merge; the merge touched only spectral kernels, which that set does not draw).
- Logs, probe JSONs and the report (`report.md`, `report.json`, PNGs) in
  `/private/tmp/claude-502/-Users-dex-Developer-WebVDB/4b7267dd-5f7e-441d-93ef-9cafe6e20d24/scratchpad/K7.4bc/` (`report2.log`,
  `table2.txt`, `frozen/artifacts/k6-reference/`). Not committed. `report-wrongtree.*` there is the discarded first run.

What's left: K7.4b-a, K7.4c-a (T3), K7.4c-b and K6.R2-a q1 (owner).
