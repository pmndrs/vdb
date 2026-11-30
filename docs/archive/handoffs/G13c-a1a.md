# G13c-a1a handoff: demo 13 antialiased in motion through the pmndrs upscaler (issue #54)

Branch `worktree-agent-a40a29c3d3db0d33d` from `main` at 79ef490. Metal ("apple metal-3", installed Chrome headless,
under the GPU lock) for the arms and the demo frames; SwiftShader (Playwright 1.61 headless shell, port 5922) for the
e2e. No timings.

## The owner's question

"Are we feeding into our upscaler? It acts as a TRAA, so I'm surprised it isn't in use here."

It was not; it is now. `@pmndrs/upscaler` works as temporal antialiasing for the traced level sets, provided it gets
the motion of the traced hit and not of the proxy box.

## What the upscaler needs (0.6.0)

- **Package:** `@pmndrs/upscaler`, published on npm (0.6.0, MIT), peer `three >= 0.184.0` (we pin r187). It brings
  `@pmndrs/downsampler` 0.1.1. It is a dependency of the private `@webvdb/examples` package only; `@pmndrs/vdb` does
  not depend on it.
- **Ratio 1:** `QualityMode.NativeAA` runs the temporal path at display resolution as pure antialiasing.
- **Inputs** (its `docs/inputs-and-contracts.md`):
  - colour: linear HDR `rgba16float`, single sample, rendered under its jitter;
  - depth: a real depth texture (`depth32float`), which our materials fill with the hit's `frag_depth`;
  - velocity: three's `velocity` convention, the NDC delta current − previous, jitter-free;
  - jitter: Halton(2,3), 8 phases at ratio 1, applied by `beginFrame(camera)` as a view offset and removed by
    `endFrame(camera)`; `unjitteredProjectionMatrix` is the projection for motion vectors;
  - optional: reactive masks, exposure, a reset signal. Demo 13 passes none.
- **Surfaces:** TSL nodes for a `RenderPipeline`, `UpscalePass`, and the raw `Upscaler`. Demo 13 uses the raw one: it
  fits the gallery shell's draw hook (`Viewer.setDraw`), the read-back presentation and the rest accumulation.

## What was built

- `examples/src/demos/hit-velocity-upscaler.ts` (demo-level, **no change in `packages/vdb`**):
  - `HitVelocityNode`, the MRT `velocity` output. For a material with a `hitWorldNode` it writes the hit projected
    with this frame's and the previous frame's jitter-free view-projection. For every other material it returns
    three's `velocity`. It sits in the renderer's MRT, not in `material.mrtNode` (Traps).
  - `HitVelocityUpscaler.render(scene, camera, target)`: the scene into a (colour, velocity, depth) target under the
    upscaler's jitter, `dispatch`, then the output into `target` or the canvas. Sharpness 0.
- Demo 13 (`13-level-sets/main.ts`):
  - while the camera moves by itself (the auto sway, a focus tween) the upscaler draws;
  - while the visitor drags the view the plain frame shows;
  - at rest `JitterAccumulator` averages 16 jittered frames, as before;
  - `?aa=upscaler` uses it on every moving frame, `?aa=rest` never, `?aa=0` turns all antialiasing off; an
    "in motion" control does the same;
  - the upscaler is made at the first frame that needs it; `state.info.aa` reports `motion`, `drew`, `upscaled`.
- k3-levelset arms: `u<n>` (the upscaler after n frames), `_p` (three's velocity: the proxy box's), `_r<pct>` (RCAS
  sharpness), `_m<c>` on `t` / `u` arms (the camera orbits the lid by c/100 degrees per frame and reaches the still
  pose at the last frame, so the frame is compared with the 4×4 reference of that pose).

## Numbers

Metal, `?scene=teapot&sparkle=4&sparkleOffsets=4&w=384&h=216`, 4×4 reference. ACES RMS against the reference, then
isolated bright / dark pixels. The demo's sway peaks at 0.04 degrees per 60 Hz frame (`m4`).

| Arm | studio (ref 0 / 6) | shore (ref 1 / 11) |
|---|---|---|
| base, the plain frame | 0.0084, 1 / 31 | 0.0155, 8 / 53 |
| j16, at rest | 0.0000, 0 / 6 | 0.0001, 1 / 11 |
| t32, three's TRAA at rest | 0.0018, 0 / 0 | 0.0028, 1 / 7 |
| u32, upscaler at rest | 0.0038, 0 / 4 | 0.0094, 1 / 14 |
| t32_m4 | 0.0070, 0 / 0 | 0.0178, 0 / 0 |
| **u32_m4** | **0.0048, 0 / 3** | **0.0115, 0 / 14** |
| u32_p_m4, proxy velocity | 0.0110, 0 / 0 | 0.0292, 1 / 1 |
| u32_m10 | 0.0058, 0 / 3 | 0.0135, 0 / 6 |
| u32_p_m10 | 0.0171, 0 / 0 | 0.0498, 0 / 1 |
| u32_m20 | 0.0066, 0 / 2 | 0.0169, 0 / 5 |
| u32_m40 | 0.0079, 0 / 0 | 0.0200, 0 / 0 |
| t32_m40 | 0.0108, 0 / 0 | 0.0299, 0 / 0 |

- **The hit's velocity is the point.** With the proxy's the moving frame is worse than the plain one; with the hit's
  it is better, and the groove stays a line (3 dark pixels where TRAA has 0 and the plain frame 31).
- **At the sway's speed it is clearly better than the plain frame** in both environments.
- **In fast motion under the HDR sky it is softer than the plain frame** (`m20` and up). The clearcoat reflects the
  sky, and a reflection does not move with the surface. No trails show in the frames; the error is blur. So the
  default uses it only for the camera's own slow motion.
- **At rest it does not reach the supersampled frame**, and its error grows with frames (u8 0.0029, u64 0.0042). The
  accumulation stays.
- RCAS at the upscaler's default 0.8 brings the specks back (studio 0.0078, 1 / 20).

## Gates and runs

- e2e `k3-levelset.spec.ts` "G13c-a1a upscaler in motion" (no environment, `base,u16_m10,u16_p_m10`). SwiftShader:
  plain 0.0207, hit 0.0138, proxy 0.0499; dark specks 98 / 31 / 16. `K3_LS_MUTATE=velocity-proxy` fails it (hit =
  proxy = 0.0501). The G13c-a1 gate still passes.
- e2e `demo-13.spec.ts`: 4 / 4, with the new "antialias in motion" (the swaying frames go through the upscaler, the
  control turns it off, no console or validation errors).
- Metal, demo 13 at 1280 × 720: porcelain teapot (shore), glass and chrome galleries (shore, studio), direct and
  read-back, 90+ upscaled frames each: no uncaptured errors; glass with `backdrop: 'object'` draws.

## Not verified

- Other GPUs and browsers. The upscaler's compute passes ran on Metal and SwiftShader only.
- The cost per frame (two attachments and the upscaler's passes while the camera sways): issue #7.
- A long look at the sway by eye: owner question below.

## Owner questions (G13c-a1b)

1. **Keep the upscaler on for the sway?** Suggestion: yes. Alternatives: every moving frame (`?aa=upscaler`), or off
   (`?aa=rest`). Settling test: your eyes on hardware, the three URLs side by side.
2. **Ship `HitVelocityNode` in `./three`?** Suggestion: not yet; it is 20 lines on the public `hitWorldNode`. It would
   be an api-surface change.
