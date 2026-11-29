# G13c-a handoff: residual lid sparkles on demo 13's teapot (issue #11)

Branch `worktree-agent-a077e0f24365c59c8` from `main` at 93dc57c. SwiftShader (headless Chromium, Playwright 1.61, port
5437; 5413 was taken by another agent's frozen copy) plus one image run on installed Chrome headless (Metal, "apple
metal-3") under the GPU lock. No timings (load average 5–110 during the runs).

## Finding

The residue is **geometric aliasing**, not a normal or roughness problem. The teapot lid's groove is 2–3 voxels wide and
the lid close-up has 2.3–3.4 voxels per pixel there (median 2.7, the twin's footprint at the specks). One ray per pixel
lands in the groove at a few pixel centres, so the groove shows as a dotted line of specks; the 4x4 supersampled frame
shows it as a faint continuous line.

- The trace is right at every speck: `&sparkleDiag=1` traces each speck's pixel ray with the CPU twin and with the
  brute-force reference march (`levelSetHitReference`, 0.05-voxel steps). The hits agree to < 0.001 voxel at all 127 specks
  and at 622 sampled interior pixels, with 17–146 samples per ray (the cap of 512 is never reached; `maxSamples` 1024–8192
  changed no pixel).
- **What "~18" counted:** the G13c gate's scene has no environment (sun 4 + hemisphere 0.4), and its dot count is Reinhard.
  Grazing clearcoat pixels there reflect a black environment. Under demo 13's own lighting (sun, environment, intensity
  and exposure, ACES then sRGB) the lid has **1 (studio) / 10 (shore) isolated bright pixels** against 0 / 1 in the 4x4
  frame. What stays is **33 / 62 isolated dark pixels** against 6 / 13: the groove walls, whose normals face the darker
  floor or sky.

## Candidates (k3-levelset `?scene=teapot&sparkle=4&sparkleArms=…`, 23,071 interior px, 384×216)

Arms: `base` (normal step 1, the default), `aa` (`specularAntialiasing`), `h<x>` (`normalStep` x; `h0` the new trilinear
gradient), `x2` (2x2 rays per pixel, box-resolved before tone mapping, i.e. a device pixel ratio of 2 resolved to 1). The
reference is the 4x4 supersampled `base` frame, traced with up to 8192 samples. "Own" columns: against the 4x4 frame of
the arm's own normal. Flicker is the per-pixel std of the display luminance over 8 sub-pixel camera offsets.
"> 0.1" counts pixels whose flicker exceeds 0.1. Dots count interior pixels 0.15 above or below the median of their 8
neighbours in the display.

**Studio** (`&sparkleEnv=studio`: RoomEnvironment PMREM × 0.55, sun 2.6, fill, exposure 1; reference: 0 bright / 6 dark):

| Arm | ACES flicker | > 0.1 | max linear std | RMS linear | RMS ACES | bright / dark dots |
|---|---|---|---|---|---|---|
| base | 0.0027 | 39 | 216 | 0.203 | 0.0085 | 1 / 33 |
| aa | 0.0029 | 88 | 0.98 | 0.206 | **0.0143** | 1 / 49 |
| h0 | 0.0028 | 36 | 159 | 0.209 | 0.0083 | 1 / 33 |
| h0_aa | 0.0030 | 82 | 1.20 | 0.204 | 0.0134 | 1 / 51 |
| h2 | 0.0027 | 37 | 424 | 0.203 | 0.0084 | 1 / 32 |
| **x2** | **0.0021** | **4** | 152 | 0.208 | **0.0019** | **0 / 6** |
| x2_aa | 0.0022 | 6 | 1.25 | 0.190 | 0.0035 | 0 / 9 |

**Shore** (`&sparkleEnv=shore`: the shore HDR, sun 3.2, exposure 0.85; reference: 1 bright / 13–14 dark):

| Arm | ACES flicker | > 0.1 | max linear std | RMS ACES | bright / dark dots |
|---|---|---|---|---|---|
| base | 0.0059 | 228 | 68 | 0.0157 | 10 / 62 |
| aa | 0.0057 | 246 | 1.94 | **0.0175** | 11 / 71 |
| h0 | 0.0061 | 242 | 98 | 0.0156 | 11 / 66 |
| h2 | 0.0059 | 226 | 173 | 0.0158 | 11 / 67 |
| **x2** | **0.0049** | **115** | 291 | **0.0033** | **1 / 20** |
| x2_aa | 0.0048 | 134 | 5.67 | 0.0043 | 1 / 23 |

Linear RMS in the shore rows is ruled by a few sun glints in the HDR. It moves between runs of the same arm (0.62 vs 1.51
for `base`, with the same images) as the interior mask shifts by a pixel, so it is left out of this table.

**No environment** (the G13c scene; reference 12 / 2 bright (Reinhard / ACES), 42–46 dark):

| Arm | Reinhard / ACES bright dots | dark (ACES) | RMS linear | RMS ACES | max linear std |
|---|---|---|---|---|---|
| base | 20 / 14 | 113 | 0.541 | 0.0209 | 143 |
| aa | 18 / 14 | 109 | 0.157 | 0.0203 | 1.66 |
| h0 | 19 / 22 | 119 | 0.198 | 0.0207 | 565 |
| h0.5 | 19 / 11 | – | 0.673 | 0.0205 | 11.2 |
| h2 / h3 / h4 / h6 | 18 / 13, 16 / 12, 19 / 23, 36 / 38 | 105, 101, 122, 186 | 0.80, 9.6, 0.16, 0.21 | 0.021–0.130 | 211–1030 |
| x2 | 6 / 7 | 48 | 0.725 | 0.0052 | 29.7 |

**Metal** (installed Chrome headless, `scripts/k3/levelset-sparkle-hardware.mjs`, arms base / aa / h0 / x2): the same
numbers within float noise. Studio ACES RMS 0.0085 / 0.0144 / 0.0083 / 0.0019, dark dots 33 / 48 / 33 / 6. Shore
0.0157 / 0.0175 / 0.0155 / 0.0033, dark dots 62 / 73 / 65 / 20. The images are in `artifacts/k3/g13c-a/hw/{0,1}/`
(git-ignored); see the owner question.

Reading:
- **The trace normal (`normalStep: 0`) does not win.** It changes nothing with an environment. Without one it adds bright
  dots (22 vs 14) and a 565 linear peak, because the trilinear gradient jumps across cell faces.
- **Wider normal steps do not win either.** h0.5 to h6 move the dots by ±10 % up to h3, then make them worse (h6: 36 / 38
  bright, 186 dark).
- **`specularAntialiasing` loses in ACES with an environment** (studio ACES RMS 1.7×, flicker pixels 2.3×, dark dots
  +50 %; shore 1.1×). It keeps its linear win: peaks drop 100–200×, and without an environment its linear RMS is 3.4×
  lower. The widened clearcoat roughness blurs the environment's reflection across the groove, where the 4x4 frame keeps
  it sharp beside the dark walls.
- **A 2x2 resolve wins everywhere.** In the studio it reaches the 4x4 frame's dark dots (6). ACES RMS falls 3.5–4.8× and
  flickering pixels fall 2–10×. It costs 4× the rays.

## What landed

| Part | Files |
|---|---|
| `normalStep <= 0`: the trilinear cell's exact gradient. Per axis, the difference of `vdbSample` on the cell's two faces through the point (trilinear is linear along each axis). It is one sample site in the existing loop, so compile time is unchanged and normals at `h > 0` are bit-identical (same `xyz[axis] + sgn * h`). | `packages/vdb/src/core/wgsl/level-set.ts` (WGSL), twin `levelSetGradient` in `packages/vdb/src/tools/cpu/level-set.ts`; docs on `normalStep` (`three/level-set-material.ts`, `core/surface/level-set-pass.ts`, `core/surface/level-set-wgsl.ts`) |
| Size snapshot | `packages/vdb/src/core/wgsl/size-snapshot.json`: only the 13 `helpers=levelSet` variants move, +96 bytes minified / +41–43 gzip each, on purpose (the select and the divisor). |
| Unit (twin vs independent oracle) | `packages/vdb/test/tools/level-set.test.ts`, 3 tests. (1) Equals the textbook trilinear derivative of the 8 taps at 2,000 torus-band points (< 1e-5 relative). (2) Never faces away from the ray at the trace's hit, sphere and torus. (3) Within 3° of radial on the sphere, and `levelSetSurface` takes `normalStep: 0`. Fail-before: snapping to `floor ± 1` (two cells) fails all 3. |
| GPU parity (e2e) | `e2e/k3-levelset.spec.ts` "G13c-a level set: normalStep 0 … (three)" and "(core)": IoU 1, normal mean 0.0000°, p99 0.0002°, max 0.00° on both paths (bars 0.01° mean and p99). `K3_LS_MUTATE=wgsl-ls-cell` (patch in `k3-levelset.ts`: the gradient spans two cells) fails both (mean 0.30°, p99 2.67°). |
| Arms harness | `examples/src/harness/k3-levelset.ts` `sparkleArmsCheck`. Tokens `base`, `aa`, `h<x>`, `s<n>` (maxSamples), `x<k>`. Options `&sparkleEnv=none\|studio\|shore`, `&sparkleDiag=1`, `&sparkleImages=1`. Measures flicker and dots in Reinhard and ACES, holes, and errors against both references. The G13c `sparkleCheck` gate is unchanged (re-run: identical numbers). |
| Exploration e2e | `e2e/k3-levelset.spec.ts` "G13c-a sparkle arms" runs only with `K3_LS_SPARKLE_ARMS=…` (`K3_LS_SPARKLE_QUERY`, `K3_LS_SPARKLE_OUT`) and writes `artifacts/k3/g13c-a/<out>/arms.json` + ACES PNGs. With an environment one run takes 4–16 min on SwiftShader. |
| Hardware images | `scripts/k3/levelset-sparkle-hardware.mjs <base> <out> <arms> <extra query>…` (installed Chrome headless; images and numbers, no timings; hold the GPU lock) |
| Docs | DIVERGES V250; CHANGELOG (Added); `docs/site/three/level-sets-and-points.mdx` (normalStep 0, the specular AA caveat, "thin grooves alias"); TASKS G13c-a ✅ + G13c-a1, G13c-a2; CLAUDE.md Traps |

No public export changed (the api-surface snapshots did not move). No default changed: `normalStep` stays 1,
`specularAntialiasing` stays off, demo 13 unchanged.

## Owner questions

1. **Demo 13's `specularAntialiasing: true`** (G13c turned it on). Suggestion: turn it off in demo 13 and keep the option
   for bloom and HDR output.
   - Pro: with the demo's own environments it is worse in ACES on both backends (studio RMS 0.0143 vs 0.0085, 88 vs 39
     flickering pixels, 48 vs 33 dark specks).
   - Con: it removes linear peaks of ~100–200, which matter if a bloom pass is added.

   Settles it: your eyes on demo 13 porcelain on hardware with ACES, on and off. Compare `artifacts/k3/g13c-a/hw/0/`
   (studio) and `hw/1/` (shore), `base.png` vs `aa.png` vs `ref.png`, or regenerate them:
   `node scripts/k3/levelset-sparkle-hardware.mjs http://127.0.0.1:<port> artifacts/k3/g13c-a/hw "base,aa,h0,x2" "&sparkleEnv=studio" "&sparkleEnv=shore"`.
   This also answers G13c's owner question 2 (the `specularAntialiasing` default): keep it off. (TASKS G13c-a2.)
2. **Antialiasing for traced level sets.** Only more rays per pixel remove the specks. Suggestion: try three r187's TRAA
   (or a jittered accumulation while the camera rests) in demo 13, with `x2` as the target (G13c-a1).
   - Pro: no per-frame 4× cost on a static gallery.
   - Con: TRAA needs velocity for the traced surface; the proxy box's motion vectors are not the hit's.

   The other route is a higher pixel ratio. The shell renders at `min(2, devicePixelRatio)`, so on a retina display each
   device pixel already gets one ray. That halves the speck size but does not resolve them like the `x2` arm, which
   averages 4 rays per displayed pixel.

   Settles it: the arms harness with a TRAA arm against `x2`, then the hardware look.
3. **Keep `normalStep: 0`?** Suggestion: keep it. It is cheap, the twin is exact, and it is the normal of the surface the
   trace actually found (useful for refraction or collision that must agree with the hit). Con: it is faceted (a
   discontinuous gradient), so it is not a shading default. Settles it: a use that needs normals consistent with the hit.

## Runs

- `pnpm typecheck`, `pnpm docs:check` (54 blocks), `pnpm wgsl:size` (464 variants; the snapshot moved as above). The core
  surface size snapshot (`packages/vdb/src/core/surface/size-snapshot.json`, `K6_WRITE_SIZES=1`) also moved, by +96
  bytes minified for each level-set pass. That is the same helper change.
- `pnpm test` at load 60–110: 2,879 passed, 28 skipped, 17 failed. Every failure was a timeout or a ms budget: the
  points-hostile parse budgets (214–922 ms against 200 / 400), `compute.test.ts`'s own 30 s timeout (Traps), and fixture
  files over 30 s. A rerun with `--testTimeout 120000` passed `collapse`, `parse-vdb`, `resample` and
  `frame-neural-train`. The rest failed only on budgets and timeouts, in files this change does not touch. The level-set
  and surface tests pass.
- e2e `e2e/k3-levelset.spec.ts` + `e2e/demo-13.spec.ts` (port 5437): 14 passed and 8 skipped (the opt-in parity
  renders and the exploration). 3 timed out at load ~80 (the sphere test, G13a, demo 13's "gallery assets off"); all 3
  passed on a rerun at load ~17. Every gate printed the same numbers as before (teapot twin p99 0.000°, fp8 / fpn,
  shadow IoU 0.9968, glass, G13c sparkle unchanged). `K3_LS_MUTATE=wgsl-ls-cell` fails both G13c-a parity tests.
- Logs: the lead's scratchpad `G13c-a/` (`parity*.log`, `env-*.log`, `x2-*.log`, `hw.log`, `test.log`, `rerun.log`,
  `e2e-*.log`).
