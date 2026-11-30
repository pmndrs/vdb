# G13c-a1b handoff: the hit-velocity node ships in `@pmndrs/vdb/three` (issue #72, D42 (3))

Branch `worktree-agent-ae802f66df6227679` from `main` at 44fc4bf. SwiftShader (Playwright 1.61 headless shell, port
6011) for the e2e; Metal ("apple metal-3", installed Chrome headless, under the GPU lock) for the probe and the arms.
No timings.

Issue #72 stays open: the owner's look at demo 13's sway on hardware is not done. This is the API half.

## What shipped

`packages/vdb/src/three/level-set-velocity.ts`, one public export (api-surface snapshot updated on purpose):

```ts
class VDBLevelSetVelocityNode extends Node {            // a vec2 node
  readonly isVDBLevelSetVelocityNode: true;
  projectionMatrix: Matrix4 | null;                      // the jitter-free projection, or null
  readonly currentViewProjection: UniformNode<mat4>;     // render group; written by the node
  readonly previousViewProjection: UniformNode<mat4>;    // render group; written by the node
  readonly gridMotion: UniformNode<mat4>;                // per object; written by the node
  constructor();
  setProjectionMatrix(projectionMatrix: Matrix4 | null): void;
  reset(): void;
}
```

Internal (`src/three/internal.ts`, not package exports): the CPU twins
`vdbLevelSetVelocityCpu(hitWorld, currentViewProjection, previousViewProjection, motion?) → [x, y]` and
`vdbLevelSetGridMotion(previousIndexToWorld, currentWorldToIndex) → number[16]`.

- **Where it goes:** one node as the `velocity` output of the scene pass's MRT (`scenePass.setMRT(mrt({ output,
  velocity: node }))`) or of the renderer's (`renderer.setMRT`). Not `material.mrtNode` (G13c-a1a Traps).
- **What it writes:** for a material with a `hitWorldNode` (both level-set materials) `ndc(current) − ndc(previous)` of
  the traced hit, three's convention, jitter-free. For every other material three's own `velocity` node.
- **The level-set materials are unchanged** (their docs point at the node). The node finds the hit through the
  material; a custom material that exposes `hitWorldNode` (and `grids` / `gridId` for object motion) works too.
- **Previous frame:** the previous render that drew the node with the same camera (`nodeFrame.renderId`). three's own
  node advances on `frameId`, which only the animation loop moves; ours works in a manual loop (demo 13's shell).
- **Moving level sets:** the mesh is identity and the grid is placed in the pool, so "the previous model matrix" is
  the grid's previous placement. Per camera and grid the node keeps the `indexToWorld` affine and writes
  `previous indexToWorld ∘ current worldToIndex` as a per-object uniform. It reads `pool.info(id)` only when
  `pool.revision` moved. No object motion for a `gridId` that is a TSL node, nor for an image swap (`pool.replace`).
  A grid the camera did not draw in the previous frame starts at rest.
- **Jitter:** the projection is `node.projectionMatrix`, else three's `velocity.projectionMatrix` (what three's TRAA
  sets), else the camera's. `setProjectionMatrix(m)` also sets three's node, so the other meshes agree.
- **Cuts, resizes:** `reset()`; the next render has previous = current for the cameras and no grid motion.
- **No dependency added.** `@pmndrs/upscaler` stays a dependency of the examples package only (the docs snippet
  compiles against it through a `paths` entry in `docs/snippets/tsconfig.json`).

Demo 13: `examples/src/demos/hit-velocity-upscaler.ts` lost its `HitVelocityNode` and its hand-kept matrices and uses
the library node; the upscaler wiring stays there. `examples/test/demo-13-14-imports.test.ts` is unchanged and passes.

## Tests

- `packages/vdb/test/three/level-set-velocity.test.ts` (9 tests): the twin against three's `Vector3.project` on two
  cameras and two placements; the node's bookkeeping driven with fake frames (first render, same render twice, two
  cameras, reset, the three projection sources, per-grid motion, pool read only on a change, stale grids, node ids).
  Fail-before: a sign flip of the twin fails 2 tests, dropping the motion fails 1, advancing per object instead of
  per render fails 2.
- e2e `k3-levelset.spec.ts` "G13c-a1b hit velocity" (`?scene=sphere&velocity=1&w=192&h=108`): two level sets of the
  sphere (a standard material at rest and a physical one that moves by `pool.setTransform`) and a plain quad (three's
  velocity), rendered into a (colour, velocity) target through `renderer.setMRT`. Six frames: first, a camera move, an
  object move with the camera still, both, both under a sub-pixel jitter with the clean projection given to the node,
  a cut after `reset()`. Per pixel the twin traces the scene on the CPU and reprojects with matrices the harness keeps
  itself. Gate: |GPU − twin| < 0.01 px on every level-set pixel of every frame (and on the quad except after the cut).

  | Frame | twin motion px (still / moving / quad) | max error px, SwiftShader | max error px, Metal |
  |---|---|---|---|
  | first | 0 / 0 / 0 | 0.0000 | 0.0000 |
  | camera | 2.48 / 1.83 / 2.06 | 0.0014 | 0.0028 |
  | object | 0 / 1.69 / 0 | 0.0008 | 0.0016 |
  | both | 2.60 / 1.90 / 2.05 | 0.0011 | 0.0022 |
  | jitter | 2.37 / 0.86 / 1.65 | 0.0011 | 0.0022 |
  | cut | 0 / 0 / (14.9) | 0.0000 | 0.0000 |

  Mutations (`K3_LS_MUTATE`), each fails: `velocity-proxy` (three's velocity for every material: 5.5 px off on the
  camera frame, and 2.6 px on the object frame, where the proxy's velocity is zero), `velocity-no-motion` (the grid's
  placement not tracked: 2.6 px on the object frame), `velocity-jitter` (the node not given the clean projection:
  0.43 px on the jitter frame).
- e2e "G13c-a1a upscaler in motion" with the library node, SwiftShader: plain 0.0207, hit 0.0138, proxy 0.0499; dark
  specks 98 / 31 / 16 (the G13c-a1a numbers). `K3_LS_MUTATE=velocity-proxy` fails it (hit = proxy = 0.0501). It now
  also runs three's TRAA with three's velocity and with the node (`t16_m10`, `t16_v_m10`): 0.0309 and 0.0125, gated
  (the hit's below 0.6 × stock).
- e2e `demo-13.spec.ts`: 4 / 4.

## Numbers with the library node (Metal)

`?scene=teapot&sparkle=4&sparkleOffsets=4&w=384&h=216`, ACES RMS against the 4×4 frame, then isolated bright / dark
pixels (reference: studio 0 / 6, shore 1 / 11). `scripts/k3/levelset-sparkle-hardware.mjs`.

| Arm | studio | shore |
|---|---|---|
| base, the plain frame | 0.0084–0.0085, 1 / 31 | 0.0154–0.0155, 8 / 53 |
| u32_m4, upscaler, the node | 0.0048, 0 / 3 | 0.0114, 0 / 14 |
| u32_p_m4, upscaler, three's velocity | 0.0110, 0 / 0 | 0.0292, 1 / 1 |
| t32_m4, three's TRAA, three's velocity | 0.0070, 0 / 0 | 0.0177, 0 / 0 |
| **t32_v_m4, three's TRAA, the node** | **0.0027, 0 / 0** | **0.0073, 0 / 5** |
| u32_m10 / m20 / m40 | 0.0058 / 0.0066 / 0.0078 | 0.0135 / 0.0168 / 0.0199 |
| t32_v_m10 / m20 / m40 | 0.0041 / 0.0048 / 0.0052 | 0.0108 / 0.0122 / 0.0126 |
| t32_m40 | 0.0117 | 0.0322 |
| at rest: u32 / t32 / t32_v | 0.0039 / 0.0019 / 0.0019 | 0.0096 / 0.0029 / 0.0029 |

- The upscaler rows equal G13c-a1a's (the demo-local node) to the last digit or one off.
- **New: three's TRAA fed with the node is closer to the reference than the upscaler at every speed measured**, and
  under the HDR sky it stays below the plain frame up to `m40`. It has 0 isolated dark pixels in studio lighting where
  the reference has 6: it smooths the lid groove away in motion; the upscaler keeps it as a line (3). These are
  stills. Demo 13 was not changed.

## Docs

- `docs/site/three/level-sets-and-points.mdx`: new section "Temporal antialiasing and upscalers" (why the proxy's
  velocity is wrong, the node and its MRT wiring, what it tracks, a worked `@pmndrs/upscaler` NativeAA example with
  sharpening off, the measured table, what to expect, demo 13's `?aa=` and `?specaa=` flags, `specularAntialiasing`
  stated plainly). Two compiled snippets (`docs/snippets/three/level-set-velocity.ts`,
  `level-set-velocity-upscaler.ts`). The "Thin grooves alias" bullet now points at it.
- CHANGELOG (Added), DIVERGES V311 (against three's `VelocityNode`), Traps, TASKS G13c-a1b.

## Not verified

- The owner's look at the sway in motion (issue #72, open).
- TRAA with the node by eye, or in demo 13 (numbers from stills only).
- A scene with a moving plain mesh in a manual render loop: three's own velocity needs the animation loop there
  (Traps); the probe advances three's node frame by hand.
- GPUs other than Apple Metal and SwiftShader. Linux goldens were not touched (none changed).
- Cost per frame of the MRT (issue #7).

## For the owner

1. **The sway look** (unchanged question): `?aa=upscaler`, `?aa=rest`, `?aa=0` side by side.
2. **Try three's TRAA with the node for demo 13's moving frames?** Suggestion: look at it before switching.
   For: lower error than the upscaler at every speed, no extra package in the demo. Against: it removes the groove
   line in motion (the upscaler keeps it), and at rest it is still not the accumulated frame. Settling test: the
   `t32_v_m4` and `u32_m4` frames side by side (`&sparkleImages=1`), then both in the demo on hardware.
