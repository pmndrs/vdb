# K6.Q1d-a handoff: the dipole is 'frame' lighting's default too, its targets allocated only while read (D40, #26)

Task: TASKS K6.Q1d-a, issue [#26](https://github.com/pmndrs/vdb/issues/26). Base: main `79ef490`. Quality only, no timings
(D25; load average 20–100 during the task). SwiftShader e2e from frozen copies on port 5911; the reference rows on installed
Chrome headless (adapter "apple metal-3") from a frozen copy under the GPU lock, port 5912, with the K6.Q1b–Q1d reference
renders reused (`--reuseOnly`: no reference was rendered).

## 1. The decision (D40)

The owner took the "middle option" of the K6-Q1d handoff §6: 'frame' lighting weights distant light (ambient, hemisphere,
light probe, the 'outward' environment) by the phase dipole by default, as 'volume' lighting does since D38 (1), and the
dipole targets are allocated only while something reads them. Default scenes ('neural') pay no memory and do not change.
The two settings fold into one.

## 2. What changed

**One setting.** `VDBFrameInternalSettings.ambientPhase: 'isotropic' | 'dipole'` (default 'dipole') drives both lightings.
`ambientPhaseFrame` and `'dipole-ms'` are deleted (never public: no deprecation). The setting stays internal; the public
switch is `ambientOcclusion`. Harnesses: `?aoPhase=isotropic|dipole` (k3-frame, k6-scene: anything but `isotropic` is the
dipole; k6-core: `dipole`, else its probes run 'isotropic' as before) sets the one setting.

**The allocation rule** (`core/frame/limits.ts`, pure):

```
vdbFrameDipoleSettingsOn(s)       = s.lighting === 'frame' && s.ambientOcclusion && (s.ambientPhase ?? 'dipole') === 'dipole'
                                    && (!s.multipleScattering || s.multipleScattering === 'octaves')
vdbFrameDipoleTargetsWanted(s, d) = vdbFrameDipoleSettingsOn(s) && d     // d: distant light in the frame
```

`d` is what already turns the AO pairs on in `#packLights` (`pairs > 0`): a non-zero ambient colour or probe, any hemisphere
light, or 'frame' lighting's 'outward' environment. The renderer (`#dipoleKept`):

| state | targets | `ambientDipole[1].w` (kernels write / read them) |
|---|---|---|
| settings on, distant light | allocated at that update (a new transmittance texture, one redraw) | 1 |
| settings on, no distant light | kept for `VDB_FRAME_RELEASE_UPDATES` (120) updates in a row, then freed; a light that returns restarts the count and reads the kept targets | 0 |
| a setting off ('volume', AO off, 'isotropic', any diffusion-class MS mode) | freed at the next update (K7.16's rule for settings) | 0 |

Coming or going replaces the transmittance texture only (retired through `VDBRetireQueue`; the shadow grid, the environment
grid and their draws stay), and the transmittance signature holds the flag, so it draws once and then skips. The grid
clamp (`vdbFrameFitGridResolution(…, dipole)`) gets the flag only while the targets are allocated; where the clamp differs
(default limits: one cascade 193 → 186, four cascades of 128 → 102) the side changes with them and the whole grid is made
again. The layout, the uniform origins (`VDB_FRAME_DIPOLE_ORIGIN`), both transmittance kernels, both 'frame' gathers and
the twins are K6.Q1d's, unchanged: the kernels already gate on `ambientDipole[1].w` and the pair count.

**WGSL.** Only the 'volume' gathers' mode test lost its `'dipole-ms'` branch (`dipole[0].w > 0.5 && !diffusion`): the two
'volume' gather kinds are 41 B smaller minified (size snapshot rewritten on purpose); every other kernel is byte-identical.
No public export, no api-surface change, no VDB module change.

| piece | where |
|---|---|
| setting | `core/frame/settings.ts` (`ambientPhase`; `ambientPhaseFrame` gone) |
| rule | `core/frame/limits.ts` (`vdbFrameDipoleSettingsOn`, `vdbFrameDipoleTargetsWanted`; exported from `core/frame/index.ts`, not public) |
| renderer | `core/frame/renderer.ts` (`#packLights` computes the read flag and `dipoleTargets`; `#dipoleKept`; `#frameGrid` takes it) |
| WGSL | `core/frame/wgsl/gather.ts` (the mode test) |
| harness | `k6-core.ts` (`FRAME_DIPOLE` follows the rule; `frameDipoleCheck` throws when the renderer's stack and the probe's expectation differ), `k6-core-twin.ts`, `k3-frame.ts`, `k6-scene.ts` |
| report | `scripts/k6/reference-report.mjs`: the 'frame' rows without a phase are the dipole, the explicit rows `aoPhase=isotropic`; `--reuseOnly` (a `--reuse` that throws instead of rendering a reference) |
| tests | `test/core/frame/frame.test.ts` (+1: the rule over all 168 combinations), `test/core/frame/release.test.ts` (+4: "keeps its targets", the default scene, "frees them when unread" grey and spectral) |

## 3. Memory

rgba16float = 8 B per voxel and target. Grey, per shadow-grid voxel: 32 B transmittance + 8 shadow grid + 8 environment
grid = 48 B, **56 B while the dipole is read** (+8 B, +17 %): side 64 one cascade 12 → 14 MiB, side 128 96 → 112 MiB.
Spectral with all four slot groups: 96 + 8 + 8 + 8 = 120 B, **144 B while read** (+24 B, +20 %). Default scenes ('neural')
and every other diffusion-class mode: +0 (before this task a host that set `ambientPhaseFrame: 'dipole'` paid it under
'neural' too).

## 4. The 'neural' ≤ 1/255 finding

The bench saw ≤ 1/255 on a few dozen pixels between isotropic and dipole under 'neural', where the setting should not be
read. Reproduced on SwiftShader in the base tree: `scene-bunny-absorbing-hemi-frame` (k6-frames, 'neural') differs between
the default and `aoPhase=dipole` on 4 pixels by 1/255 (the other 'neural' frames with ambient-class light are identical).

Cause: not a read. Before this task `ambientPhaseFrame: 'dipole'` allocated the targets under 'neural' as well, and one more
target changes the transmittance stack's size: the targets stack along z, so the depth goes from 4 R to 5 R (256 → 320 at
side 64), no longer a power of two. Every lookup of the stack normalises its z by that depth, so the coordinates, and with
them the filter weights, round differently by an ulp; a few f16 results land one step away and a few pixels move by 1/255.

Proof: a copy of the new tree that allocates the targets under 'neural' but neither writes nor reads them
(`ambientDipole[1].w` 0) renders that frame byte-identical to the base tree's `aoPhase=dipole` frame (the same 4 pixels).
With the rule of this task the targets do not exist under 'neural', so the stack is the isotropic one
(`release.test.ts` compares the layouts) and the frames are exactly identical:

- SwiftShader, the new tree, default vs `aoPhase=isotropic` on the 13 k6-frames with ambient-class light: the 9 that run
  'neural' (or 'volume' diffusion) are byte-identical, as are the two that name their phase; the two ms-off frames
  without one (one per lighting) move by design.
- Metal, the reference report: the 'neural' and 'neural, phase isotropic' images of all 7 scene groups are byte-identical.

## 5. Frames that moved (k6-frames before / after)

Before: `git archive 79ef490` with its own install (the spec of this task copied in), port 5911. After: a frozen copy of
this tree. 95 tests, 112 images.

- **111 / 112 identical** (max 0 / 255), every default-'neural' frame among them.
- **`scene-smoke-hemi-frame-q1d-ms0-default`** (new in the spec: smoke, sun + hemisphere light, 'frame', ms off, no phase
  flag) moves by design: the base tree drew the isotropic estimate, this tree the dipole. Max 11 / 255, 10.3 % of pixels
  over 1 / 255, mean −0.43 / 255 (darker). It equals `…-q1d-ms0-dipole` (`aoPhase=dipole`, the K6.Q1d frame) byte for byte,
  and `…-q1d-ms0-isotropic` (new: `aoPhase=isotropic`) equals the base tree's default byte for byte: the old estimate is
  still reachable through the internal setting.

No other frame of the set combines 'frame' lighting, ambient-class light and multiple scattering off or 'octaves' (his
ms-off Step 1 scenes have no light that runs the AO pairs). No Linux golden moves: the goldens' scenes (demos 02–09,
`k3-9-wdas`) either do not use the froxel renderer or run diffusion without ambient-class light, so the Docker script was
not needed.

## 6. Reference check (Metal; luminance bias vs the single-scattering reference, 'frame' ms off)

The K6-Q1d §3 rows with the default now (no phase flag) and the isotropic A/B rows (`aoPhase=isotropic`): every number
equals K6-Q1d's to the digit.

| group | grid 64 default (dipole) | grid 64 isotropic | side 128 default | side 128 isotropic |
|---|---|---|---|---|
| WDAS, ambient only | **+29.4 %** | +145.6 % | **+3.5 %** | +89.1 % |
| WDAS, light probe only | **+34.7 %** | +162.4 % | **+6.7 %** | +101.7 % |
| smoke, ambient only | **−11.1 %** | +24.3 % | **−11.0 %** | +24.1 % |
| absorbing bunny, ambient only | **−27.4 %** | +34.4 % | **−14.6 %** | +61.6 % |

| group | grid 64 default | grid 64 isotropic | adaptive default | adaptive isotropic |
|---|---|---|---|---|
| WDAS + ambient | **+24.2 %** | +45.2 % | **+2.2 %** (80) | +17.7 % |
| WDAS + probe | **+26.6 %** | +57.8 % | **+3.8 %** (80) | +27.0 % |
| smoke + ambient | **−7.1 %** | +4.5 % | (64: same) | (same) |
| smoke + hemisphere | **−5.9 %** | +1.7 % | (64: same) | (same) |
| absorbing bunny + ambient | **−28.6 %** | −16.9 % | **−12.7 %** (96) | +1.7 % |
| absorbing bunny + hemisphere | **−28.2 %** | −20.8 % | **−12.0 %** (96) | −2.8 % |
| spectral bunny + hemisphere | **−6.7 %** | +7.8 % | (64: same) | (same) |

'neural' (vs the MS reference), default = isotropic in every group: WDAS + ambient −25.5 %, + probe −23.3 %, smoke +
ambient −1.2 %, + hemisphere −1.2 %, absorbing + ambient −2.5 %, + hemisphere −3.2 %, spectral +11.8 %.

## 7. Gates

| gate | result |
|---|---|
| `pnpm build`, `pnpm typecheck` | 0 |
| `pnpm docs:check` | 63 blocks match |
| `pnpm test` | 137 files (1 skipped): **3171 passed**, 28 skipped, 0 failed on the final tree at load ≈ 7. (An earlier run at load ≈ 100 failed four 200 ms budgets of `test/tools/points-hostile.test.ts`, no frame code.) `api-surface.test.ts` passes unchanged (no public export) |
| frame size snapshot | rewritten on purpose (`K6_WRITE_SIZES=1`): the two 'volume' gather kinds −41 B minified (the `'dipole-ms'` branch); the rest unchanged |
| unit: the rule | `frame.test.ts` "the dipole targets are wanted only while a gather reads them": 168 combinations (2 lightings × 7 MS modes × AO × 3 phases × lights), 4 true |
| unit: release (`release.test.ts`, the fake device) | "keeps its targets" (130 static updates: one transmittance draw, the same texture, no texture made; 'octaves' keeps the stack); "the default scene ('neural') never has them" (layout and texture list equal the isotropic setting's); "frees them when unread", grey and spectral (MS mode → 'neural' / `true`, AO off, 'isotropic': gone at the next update, the old texture destroyed, one redraw, back at once; no distant light: kept 119 updates, a returning light restarts the count, freed at the 120th; a hemisphere light brings them back; 'volume' then 'frame' + 'neural': none; `dispose()` leaves no texture) |
| fail-before mutations (9) | the rule without the MS mode / `ambientPhase` / `ambientOcclusion` / the lighting / the lights; the renderer without the lights; no hold; never freed; a setting off waits like the lights: each fails 1–4 of the new tests |
| `e2e/k6-ambient.spec.ts` | **30 / 30** (frozen copy, SwiftShader). The K6.Q1d dipole rows give K6.Q1d's numbers ('frame' single scattering: transmittance 0.51 ulp, 0 / 20480; gather 0.70 ulp; `ao-phase` 1305 (t) + 579 (g) over; spectral 1.04 ulp, 0 / 36864, `ao-phase` 3915 (t) + 584 (g); the two-cascade rows keep their 8 known outliers, K6-Q1d §4). The diffusion row compares 16384 transmittance values now (4 targets: no dipole targets under diffusion; the probe throws if the stack disagrees) and `ao` still fails its gather. New row (run on its own, 1 / 1): "'outward' environment alone" (`&distant=none&env=outward`: no ambient, hemisphere or probe light; k6-core used to refuse that query): the targets exist (20480 values), transmittance 0.51 ulp, gather 0.63 ulp, `ao-phase` 1305 (t) + 583 (g) over |
| `e2e/k6-core.spec.ts` compile probes (grey; spectral + tier1) | **2 / 2** |
| `e2e/k6-core.spec.ts`, the other 145 tests | **139 passed, 6 skipped** (the opt-in `K6_HIS_SCENES=1` raw-scene rows), 1.1 h on SwiftShader. Run from the frozen copy made before the last harness edit (k6-core's `&distant=none` check now lets `&env=outward` through; only the new k6-ambient row uses it, run separately) |
| `e2e/k6-frames.spec.ts` before / after | §5: 111 / 112 identical, one new frame moves by design |
| Metal reference rows | §6: K6-Q1d §3 to the digit; 'neural' = 'neural, phase isotropic' byte for byte in 7 groups |

## 8. Not done, not verified

- No timing (D25): the reallocation's cost when a host switches the MS mode was not measured.
- The Metal check is the reference report only; the k6-core dipole probes were not rerun on Metal (their kernels are
  K6.Q1d's, unchanged).
- The 'neural' identity on Metal is the report's 8-bit images; SwiftShader's is the k6-frames PNGs. No raw f16 dump was
  compared.
- A host that alternates between 'neural' and ms off every frame reallocates the transmittance texture every frame (a
  setting frees at once, as K7.16's other settings do). Not a case the gallery has.
- `size-snapshot.json` is also touched by any concurrent WGSL change (#66): expect a merge conflict there; regenerate
  with `K6_WRITE_SIZES=1`.

## DIVERGES

V186 (the default, the allocation rule), V128, V185 ('dipole-ms' deleted, one setting) updated.

## Follow-ups

None opened. A candidate for the lead: time the gather's extra sample and the stack reallocation with K6.T.
