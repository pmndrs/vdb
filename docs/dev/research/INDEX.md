# Research index

Research notes for `@pmndrs/vdb`. Track items R1–R10 are defined in [PHASES.md](../PHASES.md). Notes go in
`docs/dev/research/notes/`, named `R<n>-<topic>.md`.

## Existing studies (v1)

| Note | What it settled |
|---|---|
| [docs/archive/v1/FEASIBILITY.md](../../archive/v1/FEASIBILITY.md) | The original feasibility study: WGSL NanoVDB is viable, the TSL binding risk, and the CPU-half options |
| [docs/archive/spikes/PICOVDB.md](../../archive/spikes/PICOVDB.md) | PicoVDB: not adopted now (D16). Its fog f32 is 2.2× our Fp8, and it has two read bugs on fog grids |
| mjurczyk/openvdb comparison (doc: https://claude.ai/artifact/FV7TNDJVmhuLxynaPf8X9o) | `.wvdb` is small because of resampling. At equal resolution our FpN is smaller (474 vs 790 KiB on smoke); at full resolution ours is 643 KiB at ~1% error against his ~17%. Basis for D14, D17 and D18. Read against his v0.25.0; he shipped 0.26.0 on 2026-11-18 |

## Records

| Record | What it holds |
|---|---|
| [k3-9-ab.json](./k3-9-ab.json) | K3.9 (non-timing): the WDAS quarter cloud on the sparse source at the named presets `k3.9-his` and `k3.9-fast` (`examples/src/harness/k3-presets.ts`), 1080p, both lighting modes. Image metrics only (PSNR, max diff, share of pixels > 4/255, inside the volume rect and full frame) of each preset against a reference-quality render, fast against his, and sparse against his dense bake. SwiftShader on macOS arm64. Reproduce, and add timing on a quiet machine: `node scripts/k3/k3-9-ab.mjs` (`--channel=chrome --time --quiet`). `k3_9a` (K3.9-a): 'frame' his / ref / `refRes64` (ref with his 64³ grid): froxel/step quality 38.24 dB vs grid resolution 30.84 dB (`--lightings=frame --renders=his,ref,refRes64`) |

## Decision briefs

| Note | What it holds |
|---|---|
| [notes/phase-neural-decisions.md](./notes/phase-neural-decisions.md) | 2026-11-29 (K6.Nb2-b-a): the phase default (#1) and the 'neural' gate cluster (#49, #31, #28, #45, #46, #16, #32) in one table: question, evidence, suggestion, cost and dependency order; what closes if the owner accepts every suggestion |

## Open

| ID | Question | Note |
|---|---|---|
| R1 | Port plan for mjurczyk's renderer: module map, technique costs, port order (D18) | `notes/R1-renderer-port.md`, not written yet |
| ~~R2~~ | WDAS frame rate on hardware | Done 2026-07-12: 103.96 fps at 1080p (`stepSize=4`, `shadowSteps=4`); quality preset 16.8 fps. `docs/archive/handoffs/PHASE-3.md` |
| R11 | Index grids with sidecars (`OnIndex`): are they worth reading, and what do they cost per lookup? | Sifakis et al. 2026, *Dynamic GPU Sparse Grids and Voxel-sequential Processing in NanoVDB* (https://doi.org/10.1145/3842564); issue [#81](https://github.com/pmndrs/vdb/issues/81). No note yet |
| R12 | GPU topology operators and voxel-sequential access: the reference design for a GPU-built or changing grid | Same paper; issue [#82](https://github.com/pmndrs/vdb/issues/82). No note yet |
| R13 | Filter-adapted blue noise (FAST / STBN) for the stochastic density filter | Wolfe et al. 2025 (http://jcgt.org/published/0014/01/08/); issue [#83](https://github.com/pmndrs/vdb/issues/83). No note yet |
