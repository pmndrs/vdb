# Changelog

All notable changes to `@pmndrs/vdb` are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project follows
[Semantic Versioning](https://semver.org/) (while 0.x, minor releases may break).

## [Unreleased]

### Breaking (defaults and outputs that change)

- Froxel renderer: the diffusion beam's defaults change (internal settings; K7.4b-a7, D59, #25): `diffusionBeamScale` 0.7
  (was 1), `diffusionBeamTop` 0.4 (1), `diffusionBeamRamp` 0.01 (0.25), `diffusionBeamThin` 0.75 (1, new in K7.4b-a6) and
  `diffusionBeamMs` 1.3 (1, new in K7.4b-a6; the 'multi-scale' lookup only). The beam now acts at a flat weight from any
  albedo below 1 instead of ramping up with the albedo, and weaker on thin media (extinction below 100). Frames move only
  where diffusion, `'multi-scale'` or (in 'volume' lighting) `'neural'` runs on a medium with albedo below 1, in both
  lightings, grey and spectral; albedo-1 media and every other mode are byte-identical (95 regression frames: 4 moved,
  the three absorbing-bunny scenes by at most 8/255 and the spectral dark-smoke medium by 55/255 on 3 % of its pixels).
  Against the multiple-scattering reference (Metal, 160x90, grid 128): the absorbing bunny at albedo 0.5 / 0.7 / 0.8 / 0.9
  goes from +20 / +1 / -33 / -65 % to -0.3 / +0.1 / -1.2 / -5.4 % ('frame' diffusion; 'volume' ms on: +24 / +4 / -31 / -64
  to +3 / +3.5 / +2 / -2.7 %); thin and HG media (extinction 20) from -46 .. -50 % to -6 .. +4 %; spectral smoke from
  -47 / -54 % to +4.5 / -6 %. Costs: at the default shadow grid 64, 'frame' diffusion at albedo 0.5 goes from +0.6 to
  -16.8 % (the old beam cancelled the 64 grid's darkened direct light; grid 128 is -0.3 %), haze stays low (-56 to -43 %)
  and the extinction-100 HG bunny reads +12 % over. For the previous term set `diffusionBeamScale = 1`, `diffusionBeamRamp
  = 0.25`, `diffusionBeamTop = 1`, `diffusionBeamThin = 1`, `diffusionBeamMs = 1` on `renderer.settings` (internal: set
  them through a cast).
- Froxel renderer: the diffusion beam's weight now starts at q = 0.25 instead of 0.75 (internal `diffusionBeamRamp`, default
  0.25; K7.4b-a3, D54), so the beam acts from albedo about 0.4 up instead of about 0.65. On the bunny (extinction 100, sun) the
  bias against the multiple-scattering reference goes from −58 % to +4 % at albedo 0.7 and from −60 % to −30 % at 0.8
  ('volume' ms on); spectral 'dark-smoke' from −62 % to −47 %. Frames move only where diffusion, `'multi-scale'` or (in
  'volume' lighting) `'neural'` runs on a medium with albedo between about 0.4 and 0.95; albedo-1 media and albedo 0.5 are
  byte-identical, and 94 of the 95 frames of our regression set did not move. For the earlier term set
  `diffusionBeamRamp = 0.75` on `renderer.settings` (an internal setting: set it through a cast). The WGSL default word
  of `vdbFrameMultiScaleParams` is 0 = ramp 0.25, and the twins' default ramp is 0.25.
- Froxel renderer: the 1D diffusion total now adds the beam term of 'two-sided' (internal `diffusionBeam`, default on;
  K7.4b-a1, D45), so absorbing media (albedo below about 0.65) get scattered light under diffusion. Frames move where
  diffusion runs on such a medium: `multipleScattering: true` in either lighting, and `'neural'` / `'multi-scale'` in
  'volume' lighting (they run as diffusion there). The default ('frame' lighting, `'neural'`) and every albedo-1 medium
  are unchanged byte for byte. For his total set `diffusionBeam = false` on
  `renderer.settings` (an internal setting: set it through a cast).
- Froxel renderer: `'multi-scale'` multiple scattering now also takes the beam term (internal `diffusionBeam`, default on;
  K7.4b-a2, D52), so its lookup scatters light in absorbing media (albedo below about 0.65): on the absorbing bunny the bias
  against the multiple-scattering reference goes from −57 / −45 / −50 % to −34 / −26 / −29 % (sun / + ambient / + hemisphere,
  'frame' lighting). Frames move only where `multipleScattering: 'multi-scale'` runs on such a medium; albedo-1 media, the
  default ('frame', `'neural'`) and every other mode are unchanged byte for byte. For the 0.2.0 lookup set
  `diffusionBeam = false` (internal: set it through a cast). The WGSL `vdbFrameMultiScaleWgsl()` text gains the function
  `vdbFrameMultiScaleBeam`, and the high bits of the `VdbFrameMultiScale.levelOffset` word are now flags (bit 8 = beam);
  hosts that paste the lookup and fill the struct with `vdbFrameMultiScaleParams` need no change (beam off by default there).
- Froxel renderer: with `temporal` on (the default) the slice march now reads the density stochastically (one voxel of
  the trilinear cell per sub-step, picked with its weight; Pharr et al. 2024), and the temporal pass averages the picks
  (#4, D49). The internal `densityFilter` defaults to `'auto'`: `'stochastic'` while `temporal` is on, `'trilinear'`
  while it is off. The froxel pass is 1.7 to 3.4x faster on Metal; the bias is +0.01 to +0.08 % of the image mean, and
  the accumulated frame is within 57 to 62 dB of the trilinear one after 16 frames. Every frame with `temporal` on moves
  (single frames carry the picks' noise until the history settles); frames with `temporal` off are unchanged byte for
  byte. For the 0.2.0 frames set `densityFilter = 'trilinear'` on `renderer.settings` (an internal setting: set it
  through a cast). The shadow grid, light marches and emission probes stay trilinear.

### Added

- Module helper `'leafAddress'` (`VDBModuleHelper`, any profile, vendored reader; K4.22a-c2): `vdbLeafAddress(acc, ijk) -> u32`
  is the byte offset in the grid's image of the leaf that holds `ijk`, or 0 for a tile or the background. It is opt-in
  like every helper, so default module bytes do not move. No export name was added since 0.2.0 (the export lists of
  `@pmndrs/vdb`, `/tools` and `/three` are unchanged); the public additions are this helper and the option below.
- `pyramidBand` (`'base'` default, `'mid'`, `'narrow'`) on the core and `./three` `vdbSparseSource` options (#51, #80, D51):
  how far down the 'coarse-pyramid' LOD level 0 is read. The default is unchanged (module bytes and frames as before).
  On WDAS with the brick cache off, `'mid'` is 2.1 to 2.2x faster at 960 x 540 (about 1.0x at 1080p) for +1.0 / +0.4
  points of single-scattering bias, and `'narrow'` 5 to 7x (2x at 1080p) for +3.5 / +1.6 points. No effect on grids
  whose pyramid base is level 1 (about 256 voxels across or less) or on other lods.

### Changed

- The froxel renderer's compute kernels are about 3 % larger (minified WGSL, e.g. the dense 'volume' gather 34,033 →
  34,795 bytes; the beam term of D45 and the partial-grid rule). No behaviour change beyond the entries above.

### Fixed

- Froxel renderer: `update({ timestampWrites })` (and `passHook.timestampWrites` in `./three`) now writes the beginning timestamp on the first compute pass the update opens and the end timestamp on every pass it opens (the last one stays), instead of two empty bracket passes. Chrome 159 left the empty end pass at 0 (`gpuFrameMs` about -9.7e7) and no longer ordered passes. An update that opens no pass still writes the two empty passes (K6.T-b, #84).

- Froxel renderer on Metal (#78, K6.S2a, V480): with `temporal` on, the first write into a history texture made in the
  same update could be silently lost (about 2 page loads in 3 on Chrome for Testing 151 / Apple M5 Pro), so the next
  frame blended a zero history (whole-image bias +40 % or more, 15 to 18 dB, decaying over about 16 frames). A new
  history pair is now zeroed in a command buffer of its own, submitted at creation. No frame changes elsewhere; the
  textures are zero by WebGPU's rules anyway.

### Internal (not public API)

- Partial (still streaming) NanoVDB grids shown through the coarse-first preview as the fallback for missing leaves
  (#23, K4.22a-c1 to c9): `NvdbStreamReader` `partialGrids`, `VDBGridPool.replaceRange`, the sparse source's partial rule
  (level 0, pyramid, node-average, HDDA skip, brick-cache fill, mask / albedo / emission channels, stochastic pick),
  incremental ZIP (`ZlibInflateStream`) and BLOSC (`BloscFrameStream`) decoding, `vdbStreamCoarseFirst` partial mode and
  demo 16 `?partial=1`. All reached through `internal` entry points; nothing public changed, and without the options
  the readers and sources behave as in 0.2.0.
- Brick cache (still off by default, D46 to D48): per-volume admission (`brickAdmission`, on whenever the cache is) and
  constant pages (`brickConstant`, off).

### Documentation

- Two copyable starters (`starters/vite-three`, `starters/r3f`) on the published package, linked from the examples home.
- Demo 18 (path-traced cloud) takes an HDR environment with multiple-importance sampling and the hosted Poly Haven
  skies; the examples site ships three asset packs (`examples-assets-v1` to `v3`) pinned in the manifest.

## [0.2.0] - 2026-11-30

The froxel renderer moves into the engine-free core (WGSL compute kernels; `@pmndrs/vdb/three` becomes a thin
adapter), the core gains level-set and point passes, majorants and a lean reader, and the tools gain Half grids, Blosc
writing, a level-set mesher and partial `.wvdb` streaming. Upgrade guide:
[Migrating from 0.1 to 0.2](https://pmndrs.github.io/vdb/reference/migrating-0-2).

### Upgrading from 0.1.0: the short list

Every entry is described in full below.

| What | 0.1.0 | 0.2.0 | What to do |
|---|---|---|---|
| Core GPU names | `vdbGridStatsGpu`, `vdbDecodeToAtlasGpu`, `VDBBoxPyramidGpu(Options)` | `vdbGridStats`, `vdbDecodeToAtlas`, `VDBBoxPyramid(Options)` | Rename. Alias when you also import the `./three` function of the same name |
| Tools CPU readers | `vdbSampleTrilinear`, `vdbSampleNearest`, `vdbSampleTrilinearVec3`, `vdbReadValueF32`, `vdbReadValueVec3` | the same names with `Cpu` at the end | Rename |
| Tools helpers | `wvdbPrefixLength`, `nvdbResponseLength`, `vdbMakeFpNLeafCodec` | not exported | No replacement (internal) |
| Sequence loader type | `VDBFrameLoader` (`./three`) | `VDBSequenceFrameLoader` (core, re-exported by `./three`) | Rename |
| Froxel renderer (`./three`) | TSL passes | the core's compute kernels; several settings, members and types renamed or removed | See "K6.8" below and the migration page |
| Sources' TSL half | `vdbVolumeUniforms`, `vdbVolumeNodes`, the sparse source's pyramid and node functions | deleted | Sample a pooled grid through `VDBGridNode`; use the core sources' `wgsl()` in WGSL |
| Emission colour | `vdbFrameBlackbodyEmission(s, e)`, a TSL hook | `VDBEmissionColor` data | `emissionColor: { spectrum: s, exponent: e }` |
| Light bits | `vdbFrameLights`, `vdbFrameAllLights` | `VDB_FRAME_LIGHT_BITS`, `VDB_FRAME_ALL_LIGHTS` | Rename |
| Froxel renderer default phase | `'henyey-greenstein'` g 0.8 | `'dual-lobe'` 0.8 / −0.3 / 0.2 | `settings.phase = 'henyey-greenstein'` for 0.1's look |
| Ambient-class light on volumes | unshadowed | attenuated by the medium (`ambientOcclusion`, on) | `settings.ambientOcclusion = false` for 0.1's frames |
| Meshes shadowing volumes | none | three's light shadow maps shadow the volumes (`occlusion`, on) | `settings.occlusion = false` for 0.1's frames |
| `'neural'` multiple scattering (the default mode) | mjurczyk's weights | our own weights | None: frames with `'neural'` change a little. Other modes are unchanged |
| Overlapping volumes | blended in draw order ("over") | combined order-independently | None: frames change only where two volumes share a froxel |
| `VDB_ALL_SCALAR_TYPES` | Float, Fp4, Fp8, Fp16, FpN | adds `'half'` | A module made with it is larger; list the types you use to keep 0.1's bytes |
| Written grid and file bytes | version 32.9.1, unsigned root order, f32 stats | version 32.11.0, native's signed root order, native's f64 stats, `nameKey` set | Values are unchanged. Retake any stored hash of a built, quantized or written grid |
| `vdbQuantize` of a level set | dropped inactive tiles (the interior read as the background) | keeps them | Re-quantize level sets made with 0.1 |
| `.nvdb` of another NanoVDB major | `NvdbFormatError` | `VDBUnsupportedError` | Catch `VDBToolsError`, or check `code` |
| `.vdb` strings | latin1 | UTF-8 (latin1 fallback) | Non-ASCII grid names read correctly now |
| `VDBPoints.pointCount` | a number | also sets the drawn instance count | Set `pointCount`, never three's `count` |
| `VDBVolumeMaterial` defaults | `densityScale` 40 per index voxel, `sunIntensity` 3, a shadow ray of `shadowSteps × stepSize` voxels | `opticalDepth` 6 across the grid's longest side at its mean density (`densityScale` 0), `sunIntensity` 16, a shadow ray of `shadowReach` 0.3 of that side | `{ densityScale: 40, sunIntensity: 3, shadowReach: 0 }` for 0.1's frames |

### Breaking (0.2.0, D36: naming)

- `@pmndrs/vdb` (core): no name carries a `Gpu` suffix any more; the GPU is the default and `Cpu` marks the CPU twin of a
  GPU function (`@pmndrs/vdb/tools`). The names 0.1.0 published: `vdbGridStatsGpu` → `vdbGridStats`,
  `vdbDecodeToAtlasGpu` → `vdbDecodeToAtlas`, `VDBBoxPyramidGpu(Options)` → `VDBBoxPyramid(Options)`. A core name may
  equal a `./three` name (the import path tells them apart; `./three` wraps the core object): alias when you import
  both.
- The same rule renamed names that were only ever on `main` between 0.1.0 and 0.2.0 (never on npm; listed for anyone
  who built from the repository): `vdbSparseSourceGpu` / `VDBSparseSourceGpu(Options)` / `VDBSparseVolumeGpu(Options)` /
  `VDBSparseLodGpu` → `vdbSparseSource` / `VDBSparseSource(Options)` / `VDBSparseVolume(Options)` / `VDBSparseLod`,
  `VDBFrameRendererGpu(Options)` / `VDBFrameVolumeGpu` → `VDBFrameRenderer(Options)` / `VDBFrameVolume`,
  `vdbCreateLevelSetPassGpu` / `VDBLevelSetPassGpu(Options)` → `vdbCreateLevelSetPass` / `VDBLevelSetPass(Options)`,
  `vdbCreatePointPassGpu` / `VDBPointPassGpu(Options)` → `vdbCreatePointPass` / `VDBPointPass(Options)`; the type
  `VDBFrameRendererGpu` that `@pmndrs/vdb/three` exported for a while is gone (import `VDBFrameRenderer` from
  `@pmndrs/vdb`).
- `VDBFrameLoader` (`@pmndrs/vdb/three` in 0.1.0) → `VDBSequenceFrameLoader` (core, re-exported by `./three`).
- `@pmndrs/vdb/tools`: the CPU samplers and readers take the `Cpu` suffix like `vdbReadValueCpu`: `vdbSampleTrilinear` /
  `vdbSampleNearest` / `vdbSampleTrilinearVec3` → `vdbSampleTrilinearCpu` / `vdbSampleNearestCpu` /
  `vdbSampleTrilinearVec3Cpu`, `vdbReadValueF32` / `vdbReadValueVec3` → `vdbReadValueF32Cpu` / `vdbReadValueVec3Cpu`.
- `wvdbPrefixLength`, `nvdbResponseLength` and `vdbMakeFpNLeafCodec` are no longer exported from `@pmndrs/vdb/tools`
  (they are in `tools/internal`).

### Breaking (0.2.0: defaults and outputs that change)

No name changes here; the same code gives other images or other bytes.

- `VDBVolumeMaterial` defaults (EX1a, #57): a material made without look options now draws a lit volume on a grid of
  any resolution and value range. 0.1's `densityScale` 40 was extinction per INDEX voxel (opaque after one step on any
  real grid, optical depth 360 along the 12-step shadow ray) and its sun term `3 × phase` (≈ 0.2) sat near the 0.15
  ambient: a flat, ambient-only silhouette. Now:
  - `densityScale` defaults to **0**, which means "use `opticalDepth`": the new `opticalDepth` (default 6) is the
    optical depth of a ray crossing the grid's longest index side at the new `densityReference`, the mean of the
    grid's active values (the root average statistic, read from `pool.info(id).rootAverage` at each render; 1 without
    statistics). Both follow `pool.replace`, a `gridId` change and a coarse-first swap, so a preview and its full
    grid look alike with no `voxelRatio` scale.
  - the shadow ray spans the new `shadowReach` (default 0.3) of the longest index side in `shadowSteps` midpoint
    samples, instead of `shadowSteps × stepSize` voxels (9 voxels at the defaults).
  - `sunIntensity` defaults to **16** (was 3): the sun term is `sunIntensity × phase`, and a phase is about 1 / 4π.
  Explicit values keep their 0.1 meaning and draw 0.1's frames byte for byte: `densityScale` > 0 is the extinction per
  index voxel as given, and `shadowReach: 0` steps the shadow ray by `stepSize`. Migration: pass
  `{ densityScale: 40, sunIntensity: 3, shadowReach: 0 }` for 0.1's default frames; a material that already passed
  `densityScale` and `sunIntensity` only needs `shadowReach: 0`. `densityScale = 0` no longer hides a volume (hide the
  mesh). A sequence that replaces its grid each frame is normalised per frame: pin it with a `densityReference` or
  `material.densityReferenceAuto = false`. `vdbCoarseFirstApply` / `bind.material` still scale an explicit
  `densityScale` by `voxelRatio` and leave a default material (0) alone.
- `VDB_ALL_SCALAR_TYPES` includes `'half'` (K7.H), so a WGSL module generated with it (and a `VDBGridNode` given it) is
  larger than in 0.1.0 and has the Half decoders. Modules made with an explicit type list are byte-identical to 0.1.0's.
  Migration: pass the types you add (`types: ['float', 'fp8']`) when the module's size or bytes matter.
- Froxel renderer: the default phase is `'dual-lobe'` (forward lobe g 0.8, back lobe g −0.3 of weight 0.2; D39, K7.4d),
  not `'henyey-greenstein'` g 0.8. It is mjurczyk/openvdb's default since v0.30 and the phase of his demos and of ours.
  Every volume drawn with the default phase changes: the back lobe returns light toward the light's side, so a volume seen
  from there gets brighter (+2 to +27 % luminance on our report scenes) and one seen against the light a little darker
  around the light's direction. Why: with one forward lobe every multiple-scattering mode (they add scattered light
  isotropically) overshoots views that look into the missing back lobe, up to +194 % against a path-traced reference;
  with dual-lobe the worst report scene is 32 % off (K7.4: median error 19.9 % against 37.3 %). `phaseG`, `phaseBackG`
  and `phaseBackWeight` keep their defaults (0.8, −0.3, 0.2), and the measured media (`setMedium`) set their own phase as
  before. The default `'neural'` network was trained for Henyey-Greenstein g 0.8; it is still the best network we have
  for dual-lobe media (K7.4d). Migration: `settings.phase = 'henyey-greenstein'` gives 0.1's frames.
- Froxel renderer: three's light shadow maps shadow the volumes (`settings.occlusion`, default `true`, K6.5b). 0.1 had no
  mesh → volume shadows, so a scene with a `castShadow` light, a shadow-casting mesh and a lit receiver now darkens the
  volumes behind the mesh. Migration: `settings.occlusion = false` gives 0.1's frames.
- Froxel renderer: `ambientOcclusion` is on by default, the `'neural'` network is our own, overlapping volumes combine
  order-independently (0.1 blended them in draw order; one volume per froxel renders the same), and the shadowed
  ambient-class light is weighted by the phase function in both lightings (see "K6.8" and "Changed" below).
  `ambientOcclusion = false` restores 0.1's ambient-class light in both lightings; the phase weight and the network have no
  public switch back.
- Froxel renderer (K6.Q1d-a, D41, #26): `'frame'` lighting weights distant light (ambient, hemisphere, light probe, the
  `'outward'` environment) by the phase function too, as `'volume'` lighting does. Which frames move: `'frame'` lighting
  with such a light, `ambientOcclusion` on and `multipleScattering` `false` or `'octaves'`; they get darker where the
  medium faces the camera (the smoke + hemisphere test scene: up to 11 / 255, about 10 % of its pixels). Scenes with the
  default `'neural'` (or any other multiple-scattering mode) are byte-identical. The old look: the setting behind it
  (`ambientPhase`) is internal, so there is no supported switch for the unweighted shadowed light;
  `settings.ambientOcclusion = false` turns the shadowing of distant light off altogether (0.1's frames), as in
  `'volume'` lighting. Memory: +8 bytes per shadow-grid voxel (+24 with `spectral`) in the scenes that move, nothing
  elsewhere.
- Froxel renderer with `spectral` on: `'neural'` (the default mode) runs once per colour channel in `'frame'` lighting
  instead of falling back to 1D diffusion (K7.4a; "Changed" below). Those frames get brighter (0.1's were 11–57 % darker
  than the grey render of the same medium on the report scenes). No switch back; `multipleScattering: true` is the 1D
  diffusion.
- Tools: the bytes of built, quantized, collapsed and written grids change (values do not). Our writers stamp NanoVDB
  32.11.0 instead of 32.9.1 into every grid and file header (K7.5a, the version of OpenVDB v14's `PNanoVDB.h`); the root
  table and upper nodes are in native's signed-origin order; node average and standard deviation follow native's f64
  update; `writeNvdb` sets the FileMetaData `nameKey` to `io::stringHash(name)` (0.1 wrote 0, so native `io::hasGrid`
  missed our grids); `vdbQuantize` keeps inactive tiles ("Fixed" below). Migration: retake stored digests or golden
  files; files written by 0.1 still read.
- Core: a grid's brick-majorant range in the pool buffer now starts with a 32-byte header (origin, flags, `"VDBM"`)
  before the bounds (P1.3). No 0.1 WGSL module read the range, but a host shader of your own that read the bounds at the
  record's majorant offset must skip the header (or use the `majorant` profile). The pool layout version stays 1.
- Three: `VDBFrameEmissionLight.castShadow` is always `true` (an accessor; the light casts no shadow). Setting it does
  nothing (K6.8b).
- Three: `VDBPoints.pointCount` sets the drawn instance count (K3.7b); a host that set three's `count` itself should set
  `pointCount` instead.

### Breaking (0.2.0, K6.8: `./three` is a thin adapter over the core frame renderer)

- `@pmndrs/vdb/three`: `VDBFrameRenderer` draws every frame with the core frame renderer (compute kernels on three's
  device; D34). The TSL pass materials, their shader chunks and the internal `backend` switch are deleted.
  - `settings` is the core's `VDBFrameSettings` (his names and defaults, plus `occlusion`,
    `multiScaleLevels`, `ambientOcclusion`, `ambientOcclusionPairs`, `ambientOcclusionSteps`; the multi-scale A/B
    settings `multiScaleEdge` and `multiScaleSigma` stay internal).
    `VDBFrameRendererSettings` is removed; `VDBFramePhase` → `VDBFramePhaseName`, `VDBFrameMultipleScattering` →
    `VDBFrameMultipleScatteringMode` (the core's declarations, re-exported).
  - `neuralNetwork` → `mlp` (EXPERIMENTAL: the generic small-MLP data, `VDBFrameMlp`; default our trained weights; null
    runs 'neural' / 'mlp' as 1D diffusion).
  - The default network of `'neural'` / `'mlp'` is **our own**, trained on procedural media only (K6.N; D36): scenes that
    select `'neural'` (the default mode) change a little. His weights are no longer shipped.
  - `renderFroxels()` / `holdFroxels` → `froxels` (false keeps the last froxels: the core's `update(…, { froxels })`).
  - `passHook` is `{ timestampWrites?, begin?, end? }`: timestamp writes bracket the kernels of each core update
    (`VDBFramePass` is removed).
  - `redrawStats` is the core's `VDBFrameRedrawStats` (with `volumeShadows`); `environment` / `environmentLights` (the
    TSL readback) are removed: the core extracts environment lights on the GPU.
  - New `VDBFrameRenderer.core`: the `VDBFrameRenderer` (its `outputs`, after the first render).
  - `VDBFrameVolume.emissionColor` takes `VDBEmissionColor` data (`'white'`, `{ spectrum: 'planck' | 'soot', exponent }`,
    `{ lut }`, `{ wgsl }`); `vdbFrameBlackbodyEmission(s, e)` and `VDBFrameBlackbodyHook` are removed (use
    `{ spectrum: s, exponent: e }`). A TSL hook throws `VDB_BAD_OPTION`.
  - `vdbFrameLights` / `vdbFrameAllLights` → the core's `VDB_FRAME_LIGHT_BITS` (`ambient`, `point`, `directional`, `spot`,
    `hemisphere`, `environment`) / `VDB_FRAME_ALL_LIGHTS`, re-exported.
  - `VDBFrameVolume` drops `sourceUniforms`, `volumes` and the pass-material fields; its box is `boxMatrix`.
    `vdbVolumeUniforms` / `vdbVolumeNodes` are deleted (K6.11, below).
  - `ambientOcclusion` is **on by default** (4 direction pairs; D35): ambient, hemisphere, light-probe and environment
    light is attenuated by the medium (about 35 to 148 % too bright in single scattering without it, against the K6.R
    reference). `ambientOcclusion: false` gives 0.1's unshadowed light exactly; scenes without such lights do not change.
  - Overlapping volumes in a froxel always combine order-independently; 0.1.0 blended them in draw order (his "over"
    blend, gone with D35). One volume per froxel renders the same. The setting `froxelMix` of the 0.2 development builds
    (never on npm) is deleted; its `'mixture'` is the behaviour now.
  - The internal A/B setting `ambientProbe` (`VDBFrameInternalSettings`, `'irradiance'` | `'radiance'`) is deleted with
    no deprecation (K6.Q1b): the light probe's sky up / down terms are three's irradiance along ± the sky, as the
    default always was ('radiance' moved the K6.R reference by at most 2 points). A cast that set it does nothing now.
  - `vdbVolumeUniforms`, `vdbVolumeNodes` and their types (`VDBVolumeNodes`, `VDBVolumeNodesOptions`, `VDBVolumeUniforms`,
    `VDBVolumeUniformParameters`, `VDBThreeSourceFactory`) are deleted with the sources' TSL half, with no deprecation
    cycle (D35): `vdbDenseTextures` / `vdbSparseSource` are handles with no GPU object. Gone from them: the dense
    source's `textures` (`VDBDenseChannelTextures`), the sparse source's `pyramid`, `pyramidBuilds`, `refreshPyramid()`,
    `nodeAverageFn()`, `skipEmptyFn()`, `createUniforms()`, `createNodes()`, `VDBSparsePyramid`,
    `VDBSparseVolumeUniforms` and the `pyramidBuild` option; a sparse source's `gpuBytes` is `{ pool }`. A custom TSL
    material uses `VDBGridNode`; custom WGSL or compute the core sources' `wgsl()`.
- `VDBSequence` moves to the core (`@pmndrs/vdb`; engine-free); `@pmndrs/vdb/three` re-exports it.

### Added

- `VDBVolumeMaterial` (EX1a): parameters and uniforms `opticalDepth`, `densityReference` and `shadowReach`, and the
  member `densityReferenceAuto` (see "Breaking: defaults" above). `pool.info(id).rootAverage` (core): the root node's
  average statistic, the mean of the grid's active values (NaN for an image without one).

Every export new since 0.1.0 (`packages/vdb/test/api-surface/*.txt` against the 0.1.0 tag), by entry point. The entries
after the list describe them.

- `@pmndrs/vdb`: values `vdbCreateFrameRenderer`, `vdbFrameDefaultSettings`, `vdbFrameDefaultVolumeParams`,
  `vdbFrameIntegrateWgsl`, `vdbFrameIntegrateEntries`, `vdbVolumeShadowWgsl`, `vdbEmissionProbeWgsl`, `vdbSparseSource`,
  `vdbCreateLevelSetPass`, `vdbLevelSetSurfaceWgsl`, `vdbCreatePointPass`, `vdbPointSpriteWgsl`, `VDBSequence`,
  `vdbGridStats` and `vdbDecodeToAtlas` (the renamed `…Gpu` functions), `VDB_FRAME_LIGHT_BITS`, `VDB_FRAME_ALL_LIGHTS`,
  `VDB_VOLUME_SHADOW_MAX_CASCADES`, `VDB_VOLUME_SHADOW_VIEW`, `VDB_EMISSION_GRID`. Types: the frame renderer's
  (`VDBFrameRenderer`, `VDBFrameRendererOptions`, `VDBFrameVolume`, `VDBFrameVolumeParams`, `VDBFrameInput`,
  `VDBFrameCamera`, `VDBFrameLight`, `VDBFrameEnvironment`, `VDBFrameOccluder`, `VDBFrameTargets`, `VDBFrameSettings`,
  `VDBFrameEmissionLightSettings`, `VDBEmissionColor`, `VDBFrameMlp`, `VDBFrameMlpLayer`, `VDBFramePhaseName`,
  `VDBFrameMultipleScatteringMode`, `VDBFrameWrap`, `VDBFrameMat4`, `VDBFrameVec3`, `VDBFrameOutputs`,
  `VDBFrameEmissionProbes`, `VDBFrameUpdate`, `VDBFrameUpdateOptions`, `VDBFrameRedrawStats`, `VDBFrameTimestamps`,
  `VDBFrameIntegrateWgslOptions`, `VDBFroxelLayout`, `VDBVolumeShadowMap`, `VDBVolumeShadowRequest`,
  `VDBVolumeShadowDrawn`), the sparse source's (`VDBSparseSource`, `VDBSparseSourceOptions`, `VDBSparseSourceUpdate`,
  `VDBSparseVolume`, `VDBSparseVolumeOptions`, `VDBSparseVolumeGrids`, `VDBSparseLod`, `VDBSparseIndexBox`,
  `VDBVolumeSlot`), the passes' (`VDBLevelSetPass`, `VDBLevelSetPassOptions`, `VDBLevelSetPassFrame`,
  `VDBLevelSetPassDraw`, `VDBLevelSetPassPool`, `VDBPointPass`, `VDBPointPassOptions`, `VDBPointPassFrame`,
  `VDBPointPassData`), the sequence's (`VDBSequenceOptions`, `VDBSequenceFrameLoader`, `VDBSequenceTarget`,
  `VDBSequencePoolLike`, `VDBSequenceRange`, `VDBSequenceLoopMode`, `VDBSequenceStats`), `VDBBoxPyramid`,
  `VDBBoxPyramidOptions` and `VDBBrickMajorantOptions`.
- `@pmndrs/vdb/tools`: values `vdbLevelSetMesh`, `vdbLevelSetMeshChunks`, `vdbLevelSetMeshDecimate`, `vdbTreeNodes`, `vdbBrickMajorant`, `vdbBrickAtlas`,
  `vdbValueRange`, `vdbMajorantWalk`, `vdbDeltaTrack`, `vdbRatioTrack`, `vdbFloatToHalf`, `vdbHalfToFloat`, `vdbRoundToHalf`, `VDB_HALF_LEAF_CODEC`, `vdbPointRenderDataTransfer`,
  `wvdbDensePartialVolume`, `wvdbDenseResolve` and the five renamed `…Cpu` readers. Types `VDBLevelSetMesh`,
  `VDBLevelSetMeshOptions`, `VDBLevelSetMeshChunk`, `VDBLevelSetMeshChunkOptions`, `VDBLevelSetMeshDecimateOptions`, `VDBTreeNode`, `VDBTreeNodesOptions`, `VDBBrickMajorant`,
  `VDBBrickMajorantOptions`, `VDBBrickAtlas`, `VDBBrickAtlasOptions`, `VDBValueRange`, `VDBValueRangeOptions`,
  `VDBMajorantSegment`, `VDBMajorantWalkOptions`, `VDBCollision`, `VDBTransmittance`, `VDBDeltaTrackOptions`,
  `VDBRatioTrackOptions`, `VDBPointRenderAttribute`,
  `VDBPointRenderDataProgress`, `ParseVdbOptions`, `VdbGridDescriptor`, `WvdbDenseFill`, `WvdbDensePartialFill`,
  `WvdbDensePartialOptions`.
- `@pmndrs/vdb/three`: `VDBLevelSetPhysicalMaterial` (`VDBLevelSetPhysicalMaterialParameters`, `VDBLevelSetBackdrop`),
  `VDB_FRAME_LIGHT_BITS`, `VDB_FRAME_ALL_LIGHTS`, and the types `VDBFrameSettings`, `VDBFramePhaseSettings` (the phase
  fields a volume may override), `VDBFramePhaseName`, `VDBFrameMultipleScatteringMode`, `VDBEmissionColor`,
  `VDBFrameMlp`, `VDBFrameMlpLayer`, `VDBFrameTimestamps`, `VDBFrameUpdate`, `VDBSequenceFrameLoader`.

- `@pmndrs/vdb/three` and core (K6.5b): meshes shadow volumes. `./three` passes the shadow maps three draws for its
  directional, spot and point lights to the core as occluders (`VDBFrameInput.occluders`, `VDBFrameOccluder`: a depth
  map and the view-projection it was drawn with), with no frame of lag; `settings.occlusion` (default `true`) turns it
  off. three draws a light's map only when a lit mesh with `receiveShadow` is in the scene.
- Froxel renderer (K7.3, K6.3): `multipleScattering: 'multi-scale'` (diffusion from blurred mips of the shadow grid,
  `settings.multiScaleLevels`, `'frame'` lighting) and `'mlp'` (the generic evaluator under its own name).
- `@pmndrs/vdb/tools` (K7.12): `writeNvdb(images, { segments: 'per-grid' })` and `vdbBakeCoarseFirst(source, { segments:
  'per-grid' })` write one `.nvdb` segment per grid, as `io::writeGrids` and `nanovdb_convert` with several inputs do, so
  native NanoVDB v14 `io::readGrid(file, n)` reads every grid (it misreads grid n >= 1 inside a multi-grid segment,
  K7.13). The default stays `'one'` (one segment: a stream reader knows the full grid's size and type at the preview).
  `NvdbFile`, `NvdbStreamReader` and `vdbStreamCoarseFirst` read both layouts; with per-grid segments the stream learns
  of the full grid when its segment starts (the swap moves the grid, and `voxelRatio` is 1 until then).
- `@pmndrs/vdb/tools` (G14b): `vdbToWvdb` bakes point data grids as `.wvdb` points grids (positions and `Cd`, every n-th
  point above `maxPoints`, his §3.5 LOD order), in file order beside the float grids, as his `wvdb` CLI does. Our bake of
  `sphere_points.vdb` equals his `sphere_points.wvdb` in the header and two of three chunks; the third differs in two
  coordinates by one 16-bit code (our P decode follows native OpenVDB, DIVERGES V202). `pnpm fixtures:points-wvdb` bakes
  the local point samples (the 157 MB waterfall becomes a 14 MiB `.wvdb` of 3.2 M points).
- Examples (G14b): demo 14 streams a `.wvdb` points bake LOD by LOD (`?source=wvdb`, `WvdbStreamReader` with partial
  LODs, `VDBPoints.fromWvdbGrid` / `addWvdbLevel`): every 64th point first, filling in to the full cloud as pages arrive;
  `?stream=<KiB>` paces the stream per frame.
- Examples (G13c-a1): demo 13 antialiases its traced level sets while the camera rests: 16 frames jittered over a 4×4
  sub-pixel grid, averaged in linear colour before tone mapping (`examples/src/demos/jitter-accumulator.ts`; "antialias
  at rest" toggle, `?aa=0` off). The converged frame is the 4×4 supersampled one, so the teapot lid's specks (a groove
  narrower than a pixel, G13c-a) go; a moving camera shows the plain frame. No library change.
- CI (K7.14, K7.C4): a weekly `Native parity` workflow (`.github/workflows/native-parity.yml`) runs `pnpm parity:native`
  against a cached native OpenVDB / NanoVDB v14 build (or the K7.7 image on `workflow_dispatch`). `parity:native` gains
  the sections `blosc` (the K7.C1 frame oracle `blosc_frames` and the whole-file checks) and `stats` (Welford node stats
  equal native); `native-order.test.ts` runs in its `tests` section; the native build and the image build `blosc_frames`.
- `@pmndrs/vdb/three` (G13c): `VDBLevelSetPhysicalMaterial` option `backdrop: 'object'` (type `VDBLevelSetBackdrop`)
  copies the frame before each draw of the material, so glass sees the glass drawn behind it (three copies once per
  render; `'render'` stays the default). With `renderer.shadowMap.transmitted = true` the material casts a coloured
  shadow, the light it lets through (`transmission · color · (1 − F0)² ·` Beer attenuation over `thickness`), as its
  `castShadowNode` unless one is set; `material.shadowTintNode` holds the colour.
- `@pmndrs/vdb/three` (G13c): `specularAntialiasing` on both level-set materials (default off): geometric specular
  antialiasing of the traced normal (Tokuyoshi and Kaplanyan), so low-roughness highlights and clearcoats on sharp
  creases spread over the pixel instead of hitting a few pixels with extreme values. The materials set `roughnessNode`
  (and `clearcoatRoughnessNode`) for it.
- `@pmndrs/vdb/three` (G13c-a1b, D42 (3)): new export `VDBLevelSetVelocityNode`, the velocity of a traced level set's
  hit for temporal antialiasing and upscalers. three's `velocity` gives the proxy box's motion, which makes a temporal
  resolve worse than no antialiasing (ACES error on the teapot lid 0.0110, the plain frame 0.0084, with the hit's
  velocity 0.0048). Put one node in the scene pass's (or the renderer's) MRT as `velocity`: it writes
  `ndc(current) − ndc(previous)` of the hit for `VDBLevelSetMaterial` and `VDBLevelSetPhysicalMaterial`, and three's
  own `velocity` for every other material. It tracks the previous view-projection per camera and each grid's placement
  (`pool.setTransform`: a moving level set gets its own motion), reads three's TRAA's unjittered projection or one
  given with `setProjectionMatrix`, and `reset()` drops the previous frame at a cut or a resize. The package gains no
  dependency: the node serves three's TRAA, `@pmndrs/upscaler` or a pass of your own. Docs: "Temporal antialiasing
  and upscalers" on the level-sets page. Demo 13's demo-local node is gone (it uses this one).
- `@pmndrs/vdb/three`, core level-set pass and helper (G13c-a): `normalStep: 0` shades with the exact gradient of the
  trilinear cell the trace hits (the surface the trace found; it never faces away from the ray, but it jumps across
  cell faces). Opt-in; the default stays the central difference at 1 voxel. The `'levelSet'` helper's module grows by
  96 bytes (minified).
- `@pmndrs/vdb/tools` (K3.7c): `vdbLevelSetMesh(image, options)` meshes a level set's zero surface (table-free surface
  nets over the sparse leaves; world or index space, optional normals, iso value, clip box) for collision and export.
  Replaces mjurczyk's `LevelSetMesh`.
- `@pmndrs/vdb/tools` (K3.7c-a): `vdbLevelSetMeshChunks(image, { chunkSize })` meshes in index-space chunks, one chunk
  in memory at a time; seam vertices are bit-identical, so the chunks joined on equal positions are the
  `vdbLevelSetMesh` result (types `VDBLevelSetMeshChunk`, `VDBLevelSetMeshChunkOptions`). New `vdbLevelSetMesh` options,
  all off by default (the default mesh is unchanged byte for byte): `project` (vertices onto the cell's trilinear iso
  surface), `relax` (iterations of Gibson's cell-constrained relaxation, for binary-like data or better-shaped
  triangles with `project`) and `tiles` (also mesh where tiles meet tiles or the background: fog volumes, and an
  `isoValue` outside a level set's band when its tiles hold other values; a clamped band still throws there).
- `@pmndrs/vdb/tools` (K3.7c-b, #55): `vdbLevelSetMeshDecimate(image, mesh, { error, isoValue, targetTriangles })`
  reduces a `vdbLevelSetMesh` mesh or one chunk of `vdbLevelSetMeshChunks` by edge collapses in quadric-error order,
  each accepted only while the changed triangles stay within `error` voxels (default 0.1) of the grid's trilinear iso
  surface, keep their side and are not needles (type `VDBLevelSetMeshDecimateOptions`). The result's vertices are a
  subset of the input's (positions and normals bit for bit); boundary and seam vertices are kept, so decimated chunks
  still join. The bound is checked at sample points on each changed triangle; between them up to 9 % more was
  measured on a 0.05-voxel lattice (7 % on an Fp8 torus, 9 % beside a box's edges). Sphere 17,424 → 1,874 triangles, whole teapot 3.37 M → 108 k at 0.1 voxel. No new
  dependency (meshoptimizer is a devDependency of the comparison test only).
- `@pmndrs/vdb/tools` (K3.7c-b2, #56): three options of `vdbLevelSetMeshDecimate`, all off by default (the default
  result is the same bytes): `creases` (also accept a collapse that leaves the surface where it is, so vertices merge
  inside flat faces and along straight creases: the test box goes to 6 % of its triangles instead of 23 %, no
  farther from the level set than the input mesh was), `repair` (split the mesher's saddle edges into two sheets by
  the field's side, adding copies of their vertices, and let collapses replace triangles that face against the
  field: the clipped teapot's 11 saddle edges go, its inward-facing triangles drop from 16 to 4) and
  `bound: 'hard'` (the bound holds at every point of each changed triangle, from per-cell gradient intervals of the
  trilinear field; 7 to 63 % more triangles and about three times the field samples). The decimator also caches each
  triangle's field check and samples a triangle from its middle outward: the same result for 6 to 25 % fewer field
  samples.
- `@pmndrs/vdb/tools` (EX1b, #58): `vdbTreeNodes(image, { leaves, tiles, internalNodes })` is a generator over a scalar
  grid image's tree: leaves (`origin`, `activeVoxelCount`), tiles (`level`, `origin`, `size`, `value`, `active`;
  `tiles: 'active' | 'all' | 'none'`) and, with `internalNodes`, the upper and lower nodes (types `VDBTreeNode`,
  `VDBTreeNodesOptions`). Float, Half, Fp4, Fp8, Fp16 and FpN grids. Examples: demo 06's leaf boxes and demo 04's
  leaf-or-tile check use it, so both demos import the public API only.

- `@pmndrs/vdb` (P1.3, P1.4): the `majorant` WGSL profile for delta and ratio tracking. `vdbMajorantInit(g, o, d, tMin,
  tMax)` / `vdbMajorantNext(&it)` walk a piecewise-constant bound of the sampled field along an index-space ray;
  `majorant: 'brick'` (default; a DDA over the grid's brick bounds), `'global'` (one segment, `valueMax`) or `'nodeMax'`
  (an HDDA bounded by node stats); `minima: true` adds `vdbMajorantMinimum`; `vdbMajorantGlobal(g)` in every mode.
  `VDBBrickMajorant` takes optional `origin` and `minima`; `pool.info()` reports `majorantOrigin` and `majorantMinima`.
- `@pmndrs/vdb/tools` (P1.2): `vdbBrickMajorant(image, { brickLog2, minima, align, outside, resolution })` builds the
  brick bounds for `pool.setMajorant`; `align: 'pathtracer'` lays them out as pmndrs/pathtracer's `brickMajorants`.
- `@pmndrs/vdb` (P1.15): `pool.buildMajorant(id, options)` builds a grid's brick majorant on the GPU (the options of
  `vdbBrickMajorant`, `brickLog2` up to 6): the next `update(encoder)` records a compute pass into your encoder that fills
  the majorant range, equal to `vdbBrickMajorant` bit for bit; `replace` rebuilds it for the new image (sequences).
  `pool.info()` reports `majorantBuilt` (true for a majorant the pool builds, false for one set from data); core re-exports `VDBBrickMajorantOptions`. Both builders now store a bound of
  -0 as +0.
- `@pmndrs/vdb/tools` (P1.17): `vdbBuildFromDense(values, dims, { layout: 'x-fastest' })` reads an array laid out
  `x + nx·(y + ny·z)` (a 3D texture's order) in place, with no transposed copy; the image equals the one built from the
  transposed array byte for byte. The default (`'x-major'`) is unchanged. `nvdbPoolType(metadataOrGridType)` gives the
  pool / module type name (`'float'`, `'fp8'`, ...) of a `.nvdb` grid type (`'Float'`, `'Fp8'`, ...), or `null`. New
  type `VDBDenseLayout`.
- `@pmndrs/vdb` (EX1f-a): `pool.setValueMax(id, valueMax | null)` sets a grid's global value bound (what
  `vdbMajorantGlobal(g)` returns and the `'global'` majorant walk uses) after `add`, or returns to the default; only the
  record is written. `pool.unboundedGrids` lists the grids with no finite bound (an image without statistics and no
  `valueMax`), and `vdbCheckModule(pool, options)` now throws `VDB_NO_STATS` when a `majorant` module would walk one of
  them on its global bound (`'global'`, `'brick'` without brick bounds, `'nodeMax'` without statistics): a shader cannot
  step with an infinite bound. The default bound is unchanged (`max(root max, background)`).
- `@pmndrs/vdb/tools` (EX1f-a): `vdbValueRange(image, { outside })` returns the exact `{ min, max }` of the field a
  shader samples inside the grid's support box, for `pool.setValueMax`. The default bound counts the root background,
  which a fog volume converted from a level set stores as 3 while its field never passes 1: three times the tentative
  collisions of a tracker on the global bound.
- `@pmndrs/vdb` (EX1f-b): four opt-in helpers for the `majorant` WGSL profile, so a path-tracing host stops copying
  the tracking loops. `helpers: ['majorantWorld']` gives `vdbMajorantInitWorld(g, o, d, tMin, tMax)` (a world-space
  ray); `'majorantGlobal'` gives `vdbMajorantInitGlobal(…)`, the one-segment walk on the global bound whatever brick
  bounds the grid has (bricks or the global bound per ray, at run time, in one module); `'deltaTrack'` gives
  `vdbDeltaTrack(&it, &acc, sigma, maxLookups) -> VdbCollision` and `'ratioTrack'` gives
  `vdbRatioTrack(&it, &acc, sigma: vec3f, cutoff, maxLookups) -> VdbTransmittance` (per-channel transmittance under one
  shared majorant, with Russian roulette). The trackers call the host's random function by name: the new module option
  `random: '<name>'` (a `fn <name>() -> f32` in the same shader). Every walk (`'brick'`, `'global'`, `'nodeMax'`) and the
  lean reader take them; modules without them are byte-identical to before (about 1.9 KiB for all four).
- `@pmndrs/vdb/tools` (EX1f-b): the profile's CPU twins are public: `vdbMajorantWalk(image, majorant, origin,
  direction, options)` (the segments of `vdbMajorantInit` / `vdbMajorantNext`; `worldToIndex` for the world init,
  `mode: 'global'` for the global one), `vdbDeltaTrack` and `vdbRatioTrack` (same draws in the same order as the WGSL
  helpers, f32 in the shader's evaluation order), with `VDBMajorantSegment`, `VDBMajorantWalkOptions`, `VDBCollision`,
  `VDBTransmittance`, `VDBDeltaTrackOptions` and `VDBRatioTrackOptions`.
- `@pmndrs/vdb/tools` (P1.12): `vdbBrickAtlas(image, { resolution })` builds pmndrs/pathtracer's V3.2 sparse brick atlas
  and indirection from a grid's leaves and tiles, bit-identical to its `buildBrickAtlas` on the same field.
- `@pmndrs/vdb` (P1.5): `reader: 'lean'` module option, a compact reader with the same API and values: `read` for Float
  is 3.1 KiB instead of 17.1, `sample` 5.1 KiB instead of 19.7 (profiles `read`, `sample`, `majorant` brick/global).
- `@pmndrs/vdb/tools` (K7.C1): `writeNvdb(images, { codec: 'blosc' })` writes NanoVDB's `Codec::BLOSC`: LZ4 Blosc
  frames (byte shuffle, 1 MiB blocks of four 256 KiB streams, a frame per 1 GiB), byte-identical to native NanoVDB v14 for
  the same image, so native tools and NVIDIA Warp read them. A pure-TypeScript LZ4 block compressor (a port of LZ4 1.9.4,
  BSD-2-Clause) backs it; no new dependency. `vdbBakeCoarseFirst({ codec: 'blosc' })` too.
- `@pmndrs/vdb/tools` (K7.H1): Half grids are sources: `vdbQuantize(half, mode)` for every mode, a new `'float'` mode
  (widens a Half grid exactly; Half → Float → Half is the identity), `vdbCollapseGrid(half)` (stays Half),
  `transformLeafValues(half, fn)` (results rounded to the nearest binary16) and core `vdbApplyValueTransform` on a Half
  pool grid. They threw `VDB_UNSUPPORTED_GRID_TYPE` before.
- Three (G13a): `VDBLevelSetPhysicalMaterial`, the level-set trace on three's `MeshPhysicalNodeMaterial`: transmission
  (real glass, refracted from the traced hit, `thickness` in world units), `ior`, attenuation, dispersion, clearcoat (on
  the traced normal), sheen, iridescence. Same options, nodes and validation as `VDBLevelSetMaterial`.
- Tools (G14a): `vdbPointRenderData` takes `attributes` (other point attributes, e.g. `['v']`, in the output order),
  `order: 'prefix'` (every prefix of k tenths is an even subsample: `prefix[k]` points) and `onProgress` (decode per
  leaf, then the copy), and returns `bounds`. `vdbPointRenderDataTransfer(data)` lists the buffers for a worker's
  `postMessage`. `VdbPointDataGrid.points({ onProgress })` reports the decode per leaf.
- Three (K3.7b): `.wvdb` points LOD streaming into `VDBPoints`: `VDBPoints.fromWvdbGrid(header)` and
  `addWvdbLevel(level)` (uploads only the new range, draws the points that have arrived). `VDBPoints` gains `capacity`,
  `writePoints(first, positions, colors?)`, and `pointCount` now sets the drawn instance count.
- K4.22, partial `.wvdb` LODs while streaming: `@pmndrs/vdb/tools` `wvdbDensePartialVolume(reader.file, event, options)`
  turns any `WvdbStreamReader({ partialLods: true })` event into a dense volume. With `fill: 'upsample'` (default) the
  bricks stored but not decoded yet show the coarser LOD, upsampled as mjurczyk's loader does; `'background'` leaves
  them empty. The core's `vdbDenseSource` (and so `VDBFrameRenderer`'s dense volumes) fills them on the GPU in one
  compute pass on `replace`, and builds the mip atlas from the result; level 1 of a pending brick is the coarser LOD itself
  (`fillMips: 'coarse'`, default; `'box'` is his). `wvdbDenseResolve(volume)` is the CPU twin (same bytes) for hosts
  without the core; `vdbDenseSource(device, volume, { fill: 'cpu' })` uses it. New types `WvdbDenseFill`,
  `WvdbDensePartialFill`, `WvdbDensePartialOptions`; `WvdbDenseTexture.fill`, `WvdbVolumeLevel.decoded` (one bit per
  decoded brick), `VDBDenseSource.fills` and `.revision`, and `VDBVolumeSourceInfo.revision` (optional). Gallery demo 16
  has a `.wvdb` mode (`?format=wvdb&partial=upsample|upsample-box|background|off`).
- `@pmndrs/vdb/tools`: `parseVdb(buffer, { select })` lists a `.vdb`'s grids without decoding them and decodes only
  the ones you pick. `VdbFile.descriptors` (`VdbGridDescriptor`: name, grid type, on-disk value type, class, compression
  flags, transform, index bounding box and an `unsupported` reason) covers every grid; with `select`, a grid the parser
  cannot read is reported there instead of thrown, and `select: () => false` is a listing pass that decompresses
  nothing. Without `select`, `parseVdb` behaves as in 0.1.
- Core internals (issue #2; not in the published API, as the frame setting `densityFilter` that uses it):
  `VDBVolumeSourceWgslInternalOptions.stochastic` (`src/core/internal.ts`) asks a volume source for
  `vdbSrcDensityStochastic(v, uvw, lod, xi)`, the level-0 density from ONE voxel picked with probability equal to its
  trilinear weight (stochastic texture filtering; its mean over uniform `xi` is `vdbSrcDensity`). A sparse source
  reads one tree value instead of eight; a dense source returns its trilinear sample. Off by default (module bytes
  unchanged).
- Core (0.2.0, K6): the frame renderer `vdbCreateFrameRenderer` (`VDBFrameRenderer`: `addVolume`, `update`, `render`,
  `prepare`, `outputs`, `mlp`) with its input and output types; `vdbSparseSource` (one source per pool);
  `vdbFrameIntegrateWgsl` / `vdbFrameIntegrateEntries` (the composite in a host pass, `{ spectral }`),
  `vdbVolumeShadowWgsl` (`vdbVolumeShadow`, `vdbVolumeShadowCube`, `vdbVolumeShadowRgb`, `vdbVolumeShadowCubeRgb`;
  `VDB_VOLUME_SHADOW_VIEW`), `vdbEmissionProbeWgsl` (`VDB_EMISSION_GRID`); the level-set and point passes
  (`vdbCreateLevelSetPass`, `vdbLevelSetSurfaceWgsl`, `vdbCreatePointPass`, `vdbPointSpriteWgsl`);
  `VDBFrameUpdateOptions.timestampWrites`.
  - The defaults and limits: `vdbFrameDefaultSettings()` (the settings object, his defaults), `vdbFrameDefaultVolumeParams()`
    (a volume's parameters), `VDB_VOLUME_SHADOW_MAX_CASCADES`, `VDB_FRAME_LIGHT_BITS` / `VDB_FRAME_ALL_LIGHTS`.
  - The renderer's input types: `VDBFrameInput`, `VDBFrameCamera`, `VDBFrameLight`, `VDBFrameEnvironment`,
    `VDBFrameOccluder`, `VDBFrameTargets`, `VDBFrameSettings`, `VDBFrameVolumeParams`, `VDBFrameEmissionLightSettings`,
    `VDBEmissionColor`, `VDBFrameMlp` / `VDBFrameMlpLayer`, `VDBFramePhaseName`, `VDBFrameMultipleScatteringMode`,
    `VDBFrameWrap`, `VDBFrameMat4`, `VDBFrameVec3`; its outputs `VDBFrameOutputs`, `VDBFrameEmissionProbes`,
    `VDBFrameUpdate`, `VDBFrameRedrawStats`, `VDBFrameTimestamps`; `VDBFrameVolume`, `VDBFrameRendererOptions`.
  - `multipleScattering: 'neural'` (the default, our trained network) and `'mlp'` run the EXPERIMENTAL generic small MLP;
    its data shape (`VDBFrameMlp`) may change before 1.0.
  - `settings.shadowResolutionMax` (K6.Q1b; default 0, off): a size-adaptive 'frame' shadow grid. Above
    `shadowResolution`, the grid grows (in steps of 16, up to the max and the device's limits) until a cell spans at most
    16 of a caster's voxels and 2 optical depths at its mean density; a small thin medium keeps `shadowResolution`. On
    the K6.R reference it takes the WDAS cloud (side 80) and the absorbing bunny (96) from the 64³ grid's
    single-scattering error (+22 %, −28 %) to 'volume' lighting's (+1 %, −12 %), at 2× and 3.4× the grid memory.
    `VDBFrameRenderer.shadowGridResolution` reports the side the last update used.

- NanoVDB **Half** grids (`GridType::Half` = 9, raw IEEE binary16 values; implemented in NanoVDB 13.2, OpenVDB PR 2335), end
  to end (K7.H). Core: grid type `'half'` (`VDBGridTypeName`, `VDB_GRID_TYPE_IDS.half`, in `VDB_ALL_SCALAR_TYPES`); the pool
  holds Half images (binary16 background and root min/max decoded); `vdbModuleWgsl({ types: ['half'] })` decodes them
  with `unpack2x16float` at every level and reads binary16 min/max stats. Modules without `'half'` are byte-identical to
  0.1.0's. Tools: `vdbQuantize(image, 'half')`, `VDB_HALF_LEAF_CODEC`, `vdbFloatToHalf` / `vdbHalfToFloat` /
  `vdbRoundToHalf` (NanoVDB `math/HalfLite.h` rounding), `NvdbFile` loads Half grids (`NVDB_SUPPORTED_GRID_TYPES`), and
  the CPU readers and samplers decode them. Three: `VDBGridNode` and `vdbSparseSource` take `types: ['half']`. Values and
  min/max match native NanoVDB v14.0.0 (`createNanoGrid<…, nanovdb::Half>`) bit for bit on the fixtures
  (`pnpm fixtures:bake-half`).
- Tools: `NvdbFile` and `NvdbStreamReader` / `readNvdbStream` read `.nvdb` files with the BLOSC codec: NanoVDB's
  LZ4 frames (`nanovdb_convert -b/--blosc`, now built by default in OpenVDB v14) in any chunking, and NVIDIA Warp's
  BloscLZ frames (which NanoVDB 14 reads too). Hostile-input checks run before allocating. `writeNvdb` still writes
  NONE and ZIP.
- Tools: the Blosc decoder reads BloscLZ frames (also inside `.vdb` files).
- Tools: `parseVdb` reads OpenVDB 13+ `HalfGrid`s (`Tree_half_5_4_3`) under every codec. Values widen to f32
  exactly; the grid reports `valueType: 'float'` (its `gridType` stays `Tree_half_5_4_3`), so `buildFromVdb` makes a
  NanoVDB Float grid from it.

### Changed

- Core (K7.4a): with `settings.spectral` on, `multipleScattering: 'neural'` (the default) and `'mlp'` run the network
  once per colour channel in `'frame'` lighting, on that channel's extinction, albedo and optical depth (his renderer and
  ours ran them as 1D diffusion when spectral). A grey medium now renders the same with `spectral` on or off (before,
  spectral 'neural' was the diffusion frame: 11–57 % darker on the K7.4 report scenes). Spectral `'frame'` frames with
  `'neural'` / `'mlp'` change; grey frames, `'volume'` lighting and spectral `'multi-scale'` (still 1D diffusion) do not.
  The spectral 'mlp' keeps a second feature mip chain (the absorption rgb) beside the first.
- Core (K7.4a-3): with `settings.spectral` on, `multipleScattering: 'multi-scale'` runs K7.3's multi-scale lookup once
  per colour channel in `'frame'` lighting (it ran as 1D diffusion when spectral): two rgba16float mip chains, of the
  extinction rgb and the absorption rgb stacks, replace the grey rg16float chain. A grey medium renders the same with
  `spectral` on or off. Spectral `'frame'` frames with `'multi-scale'` change; nothing else does. No spectral mode falls
  back to diffusion now.
- Core (K4.22a): the dense source's `vdbSrcMaxIn` returns `1.0`, the bound of its `r8unorm` texels, instead of
  `stats.max` baked into the WGSL; a `replace` whose max moved (every page of a streamed `.wvdb` LOD) rebuilt every frame
  kernel. `source.stats.max` is unchanged. No frame kernel reads `vdbSrcMaxIn`: frames are byte-identical.
- Core (K6.Q1d, D38 (1)): in `'volume'` lighting the shadowed ambient, hemisphere and light-probe light is weighted by the
  medium's phase function (a dipole fit of the ambient-occlusion pairs: a position scatters toward the camera mostly the
  light that crossed the medium behind it). Against a path-traced reference this removes most of the ambient-class error of
  forward-scattering media (WDAS cloud + ambient +18.9 → +3.7 %, + light probe +27.8 → +5.0 %); small media move to their
  sun-only error. `'volume'` frames with ambient-class light and multiple scattering off or `'octaves'` change; with
  multiple scattering on (the `'volume'` default, diffusion) nothing changes.
- Core (K6.Q1d-a, D41, #26): `'frame'` lighting does the same from a dipole stored per shadow-grid voxel (one more
  rgba16float target per cascade in the transmittance stack; `spectral`: three). The targets are allocated only while a
  gather reads them: `'frame'` lighting, `ambientOcclusion`, distant light in the frame and `multipleScattering` `false` or
  `'octaves'`. They are freed at the next update after a setting turns them off and after 120 updates in a row without
  distant light; the grid-resolution clamp counts them only while allocated. Against a path-traced reference (single
  scattering): WDAS cloud + ambient +45 → +24 % at the default grid and +18 → +2 % with `shadowResolutionMax` 200; distant
  light alone, mean |bias| 92 → 26 % (grid 64) and 69 → 9 % (side 128). Small media move to their sun-only error (smoke +
  ambient +4.5 → −7.1 %). One internal `ambientPhase: 'isotropic' | 'dipole'` (`VDBFrameInternalSettings`) now serves both
  lightings; the preview-only `ambientPhaseFrame` and `'dipole-ms'` are deleted (no deprecation: never public).
- Core (K6.Nb): `multipleScattering: 'neural'` keeps its network's feature reaches at the side-64 voxel whatever the shadow
  grid side (`shadowResolution`, `shadowResolutionMax`): feature level k reads the mip level of the same world reach (the
  internal setting `mlpReach: 'world'`; `'grid'` is the former behaviour). At the default side 64 every frame is
  byte-identical; at larger sides 'neural' moves (the K6.N reference groups: mean |bias| 10.9 % against 11.5 % at the
  adaptive side, 11.1 % against 11.9 % at 128). The network's feature mip chain runs to one voxel. Networks may carry an
  anisotropy input (`VDBFrameMlp.extra: 'g'`, EXPERIMENTAL like `frameRenderer.mlp`: the phase's mean cosine after the
  features; the default network has none).
- Core (K6.Nb2): a network may take the phase's two lobes as inputs (`VDBFrameMlp.extra: 'phase'`, EXPERIMENTAL: g₁, g₂, w
  after the features, `vdbFrameMlpPhaseInputs` in tools internals), in the grey and the spectral evaluator. The shape
  uniform holds up to four extra input values (`'g'` moved there from the reach's last lane); the default network has no
  extra input and every default frame is unchanged.
- Core (K6.Q1c, D37 (5)): with `ambientOcclusion`, `jitter` and `temporal` all on, the shadowed ambient's direction ring no
  longer turns per frame (K6.Q1a did; it averaged to the same picture within 0.1 points against the reference and left a
  small frame-to-frame shimmer). Jittered + temporal frames with ambient, hemisphere or light-probe light change a little;
  static frames are byte-identical. The internal A/B setting `ambientOcclusionRing` is deleted.
- Tools (K7.C1 / K7.H1): built and re-encoded grids now equal native NanoVDB byte for byte (GridData checksum and version
  aside) on every native fixture: the root table and upper nodes are in native's signed-origin order again (0.1's unsigned
  key order put grids with negative coordinates out of breadth-first order, which NanoVDB v14's `nanovdb_validate`
  rejects), and node average/standard deviation use NanoVDB GridStats' f64 Welford update (they differed by up to 4 f32 ulp;
  a node holding ±∞ now gets NaN, as native). A node whose values are all +∞ stores the type's largest finite value as
  its minimum, as native. Image bytes of such grids change; values do not.

- Tools: an `.nvdb` from another NanoVDB major version (not 32.x) throws `VDBUnsupportedError` (`VDB_UNSUPPORTED`)
  instead of `NvdbFormatError`. A `.vdb` newer than file version 225 still throws `VDBUnsupportedError`, now saying
  it was written by a newer OpenVDB.
- Tools: point data grids get OpenVDB v14's read-time checks: an attribute array of size 0, a constant stride whose
  `size × stride` passes 2^32, a total size below the point count, a zero-byte paged array and a page header of
  i32 minimum are `VdbFormatError`s.
- Tools: a raw `NanoVDB1` grid buffer whose `mGridSize` is below 736 bytes or unrepresentable is an
  `NvdbFormatError` (a 0 size used to loop over empty grids).
- Tools: for `.nvdb` files whose FileMetaData leaves `indexBBox` and `voxelCount` zero (Warp writes them so),
  `NvdbGridMetadata` takes them from the grid image.
- Three (K6.8a, K6.11): `vdbSparseSource` / `vdbDenseTextures` are handles with no GPU object; `VDBFrameVolume` reads them
  into the core's own sources (no second texel upload, no second pyramid; the TSL half is deleted, see Breaking).
- Three (K6.8a): the volume shadow receivers on meshes call the core's `vdbVolumeShadowWgsl` (one implementation),
  binding the map's `view` buffer through a storage stand-in; `VDBVolumeShadowMap.view` gains `STORAGE` usage.
- Three (K6.8b): `VDBFrameEmissionLight` lights meshes with the core's `vdbEmissionProbeWgsl` (one implementation; frames
  unchanged), binding the probe `grid` buffer through a storage stand-in; `VDBFrameEmissionProbes.grid` gains `STORAGE`
  usage. The light's `castShadow` is always `true` (it casts no shadow): three r187 rebuilds the receivers of a
  `castShadow` light when its node changes, which the light needs when the core makes a new probe stack.
- Core frame renderer (K7.15, mjurczyk's VDB-167): 'frame' lighting's transmittance pass skips the sky up / down marches
  when nothing reads them (no light probe, hemisphere light or 'outward' environment, and no ambient-occlusion pairs);
  those entries hold 1. Frames are byte-identical.
- Core frame renderer (K7.16, mjurczyk's VDB-168): textures of features that are turned off are freed at the next
  `update()`: the temporal history (`temporal` off), the transmittance and environment grids in 'volume' lighting (the
  shadow grid too without `castShadows`), the 'neural' / 'multi-scale' mips in other modes. The extra spectral slot
  groups and the partial sums of a second source group go after 120 updates in a row without them. Turning a feature on
  makes its textures again and redraws them. Frames are byte-identical.
- Core frame renderer (K7.16a): the froxel textures (scatter, integrated prefix, temporal history, partial sums,
  spectral alpha pair) are freed after 120 updates in a row with no visible volume in view; `outputs.froxels` becomes
  null then (`outputs.version` moves). The next update that draws a volume makes them again, empty, and renders as a
  renderer that kept them (k6-frames byte-identical).

### Fixed

- Core frame renderer (K7.4a-3): with `spectral` on, `'neural'` / `'mlp'` retired their feature mips at every update
  (K7.16's release kept them for grey media only), so a static spectral scene made new mips and redrew its
  transmittance every frame. They are kept now, and the absorption chain goes with the extinction one.
- Tools (K7.17): `parseVdb` reads grid names and `string` metadata as UTF-8, with a one-char-per-byte (latin1)
  fallback for bytes that are not valid UTF-8 (his VDB-173). It decoded latin1 before, so a non-ASCII grid name such as
  `dichte_ü` came out as `dichte_Ã¼` and `buildFromVdb` → `writeNvdb` wrote it double-encoded.
- Tools (K3.7b): `vdbQuantize` kept no inactive tiles, so a quantized (Fp8, FpN, …) level set's interior read as the
  background and traced in the wrong place. Inactive tiles whose value differs from the fill are kept, and a level set
  keeps its root background.
- Core frame renderer: a same-size dense `replace` (a sequence frame, or a streamed page) kept the shadow grid and the
  emission probes of the previous content, since their redraw keys read only the source's `version` (bumped for new
  textures). Volume sources now have an optional content `revision` (the dense source bumps it on every `replace`), and
  the keys read it too (K4.22).

- Three (K6.8b): changing a `VDBFrameEmissionLight`'s `resolution` mid-run left plain lit materials (`MeshLambertMaterial`,
  `MeshStandardMaterial`) bound to the retired, destroyed probe stack ("Destroyed texture … used in a submit", and a wrong
  frame after); the same class as K6.10 finding 8. Receivers now bind placeholders while the core has no probes and
  rebuild when it makes a new stack or grid.

- Three (K6.8a): a shadow light whose core map went away (hidden for a few renders, or out of the camera's layers) and
  came back left its mesh receivers bound to the retired, destroyed map texture ("Destroyed texture … used in a
  submit", and a wrong shadow; K6.10 finding 8). Receivers now bind placeholders while a light has no map, and rebuild
  when the core makes a new map. Point-light receivers no longer log `CubeTextureNode: Mapping not supported`.

- Core frame renderer (K6.10a): `settings.shadowResolution` whose transmittance stack does not tile in
  `maxTextureDimension3D` (above 1024 with one cascade, 1024 with 3–4) clamps with a one-time warning; it threw a
  `RangeError` on every update. Volume shadow maps (`castShadowMapSize`, `VDBFrameLight.shadow.size`) clamp to
  `maxTextureDimension2D` and to a texture whose zero-fill staging fits `maxBufferSize` (a point light's 6 faces count),
  warned once; a 4096 point map asked for 805 MB.
- Core (K6.10a): replaced textures and buffers (the frame renderer, the level-set and point passes, `vdbSparseSource`,
  `vdbDenseSource.replace` with a new size) are destroyed in a later task, so several updates recorded into one encoder
  before its submit no longer submit a destroyed texture. `vdbDenseSource.replace` destroyed the old textures at once.
- Tools: the unknown-codec error names the real `nanovdb_convert` flags (`-z/--zip`, `-b/--blosc`); it suggested
  `--codec=zip`, which doesn't exist.
- Three: volume shadows of spot and point lights on meshes (`frameRenderer.settings.castShadows`) read each map with
  the light state it was drawn with, not three's current shadow coordinates, so a map that waits for
  `castShadowUpdatesPerFrame` no longer slides off its shadow when the light moves (mjurczyk/openvdb 62a6e3e). The
  update budget now counts only shadow lights in the scene being rendered; a light of another scene, or one removed
  mid-frame, no longer delays the rendered scene's maps (c13f2d5) (K7.1).

### Internal (not public API)

Settings and options behind `src/{core,tools,three}/internal.ts`. They are not exported by the package, default to
the behaviour described above and may change or go in any release. Listed for people who build from the repository.

- Core (K7.4c, internal A/B setting, default off): `msExit: 'isotropic' | 'dipole' | 'hg'` (`VDBFrameInternalSettings`,
  `core/internal`) weights the scattered part of a scene light (total − direct, every multiple-scattering mode but octaves,
  both lightings, grey and spectral) by its exit toward the camera: a small-angle estimate of the scattered light's mean
  cosine along the light, then the K6.Q1c dipole form or the HG convolution. Default `'isotropic'` is his isotropic exit;
  frames do not move. The reference A/B (K7-4bc handoff) keeps it off by default.
- Core (K7.4a-2, internal, default off): `msExit: 'hg-chroma'` applies only the chromatic part of the `'hg'` exit (each
  channel's factor over the green channel's), for spectral media whose phase g differs per channel; grey media and the
  green channel exit as before. Frames do not move by default (K7-4a-2 handoff).
- Core (K3.2f, internal): the sparse source takes an internal `brickCache: 'f32' | 'f16'` option (`core/internal`
  `VDBSparseSourceInternalOptions`; `./three` passes it through): level-0 density samples read a dense atlas of the
  8³ blocks the frames touch (9³ bricks with the +x/+y/+z apron, a page table, least recently used bricks evicted)
  instead of walking the tree. `'f32'` is bit-identical to the tree sampler; `'f16'` is one hardware-filtered fetch
  within `vdbBrickHalfBound` of it. Off by default (it waits for the K6.T timing A/B); off, the WGSL and the frames are
  unchanged.
- Core (K3.2f-e, internal): two more internal brick-cache options. `brickKernels: 'all' | 'gather-marks' | 'gather-only'`
  picks which frame kernels read and mark the cache (default `'all'`, the K3.2f behaviour and WGSL byte for byte; the
  others leave the grid density and emission direction passes reading through without marking, or on the tree).
  `brickMarkStats` gives every kernel its own section of the marks buffer and counts the marks per kernel
  (`vdbSparseBrickCacheInfo(source).kernelMarks`) without changing the residency or the images. The frame kernels name
  themselves to the source (`source.wgsl({ brickKernel })`, internal). Off, nothing changes.
- Core (K7.4d-a, internal A/B setting, default off): `mlpFeatures: 'voxel' | 'cubic'` (`VDBFrameInternalSettings`,
  `core/internal`). The inputs of `multipleScattering: 'neural'` / `'mlp'` are box means at one length per level (h 2^k,
  h the largest voxel side of the last shadow-grid cascade), but the boxes were 2^k voxels per axis, and the cascade's
  voxels are not cubes when the casters' box is not (each axis snaps to its own power of two). `'cubic'` starts the
  feature chain with an anisotropic step, so every level is a cube of side h 2^k, and reads level 0 from the chain too
  (grey and spectral, both evaluators). Default `'voxel'` is the former chain: frames do not move. With cubic voxels the
  two are the same chain (K7-4d-a handoff).
- Internal, no API change (K6.R2): the K6.R reference renderer (`core/internal`) samples an equirect environment map by
  next-event estimation combined with the phase-sampled escape (multiple importance sampling; setting
  `environmentSampling`, default `'mis'`): his sky-midday reference converges ~600–2000× faster per sample. The
  reference report (repo script) adds LDR-FLIP, ported from NVIDIA's reference and checked against their published test.

### Documentation

- JSDoc on every public export of `core`, `tools` and `three`: a summary line on each export, a doc on each option,
  prop and member, and `@param` tags on functions, methods and constructors. No signature changed.
- Installation: how each bundler loads `@pmndrs/vdb/pnanovdb.wgsl`. New page on level sets (shadow-map cost) and points.
- Docs link the live examples, and the examples link back. `THIRD_PARTY_NOTICES.md` now credits three.js and `@webgpu/types`.

## [0.1.0] - 2026-11-24

First public release (0.1.0). Our earlier v1 unscoped packages were never published (the npm `webvdb` package is mjurczyk's, not ours);
`@pmndrs/vdb` is the first published name. MIT licensed. Peer: `three` r187 (optional, only for `@pmndrs/vdb/three`).
The renderer, `.wvdb` format and level-set and point code derive from
[mjurczyk/openvdb](https://github.com/mjurczyk/openvdb) (MIT); the WGSL traversal derives from
emcfarlane/webgpu-nanovdb (Apache-2.0). See `THIRD_PARTY_NOTICES.md`.

### Added

One package with three entry points plus `@pmndrs/vdb/pnanovdb.wgsl`: `@pmndrs/vdb` (engine-free WebGPU core),
`@pmndrs/vdb/tools` (pure-TS CPU tools, no GPU, no `three`) and `@pmndrs/vdb/three` (three.js adapter).

**Core (`@pmndrs/vdb`)**

- `VDBGridPool`: one storage buffer holding a grid table and any number of NanoVDB grid images (add, replace,
  remove, setTransform, grow, version and revision counters, host-buffer mode, dispose) with a versioned GPU layout.
- Generated WGSL modules (`vdbModuleWgsl`, `vdbModuleEntries`, `vdbCheckModule`) per profile (`read`, `sample`,
  `march`) for Float, Fp4, Fp8, Fp16 and FpN grids, every symbol prefixed `vdb`, slot and buffer binding modes, with
  a size budget guarded in CI. Opt-in helpers: `fastTrilinear`, `levelSet`, `cellBoundTrilinear`, `hddaCellEnd`,
  `rayClipSupport`, `nodeAverage`.
- GPU compute: `vdbGridStatsGpu`, `vdbDecodeToAtlasGpu`, the box pyramid `vdbCreateBoxPyramid`, and
  `vdbApplyValueTransform`; `vdbDenseSource` for dense volume sources.
- `VDBError` with stable `code`s.

**Tools (`@pmndrs/vdb/tools`)**

- `parseVdb`: OpenVDB `.vdb` files including Blosc and zlib compression, active tiles, vector grids, point grids
  and half-float storage.
- Build and quantize: `vdbBuildFromDense`, `buildFromVdb`, `vdbBuildFromLeavesDetailed`, `vdbQuantize` to Fp4, Fp8,
  Fp16 and FpN; `vdbResampleGrid`, `vdbCollapseGrid`, `vdbTransform`, `vdbInspect`. `vdbBuildFromDense` and
  `vdbBuildFromLeavesDetailed` take `voxelSize` as a number or `[x, y, z]` (an anisotropic, diagonal Map; G15a).
- `.nvdb`: `NvdbFile` (NONE and ZIP codecs), `NvdbStreamReader` / `readNvdbStream` (emits each grid as it
  completes), `writeNvdb` (with the ZIP codec), and coarse-first baking with `vdbBakeCoarseFirst`.
- `.wvdb` (mjurczyk/openvdb spec): `readWvdb`, `writeWvdb`, `WvdbStreamReader`, `bakeWvdb`, and converters
  (`vdbToWvdb`, `nvdbToWvdb`, `wvdbDenseToNvdb`).
- CPU reads, samplers, stats and atlas: `vdbReadValueCpu`, `vdbReadValueF32`, `vdbSampleTrilinear`,
  `vdbSampleNearest`, `vdbGridStatsCpu`, `vdbDecodeToAtlasCpu`.
- Medium presets (`vdbFrameMediumPresets`, `vdbFrameMediumFromMeasurements`) and blackbody colours from an analytic
  CIE 1931 fit (`vdbFrameBlackbodyColor`, `vdbCie1931Fit`).
- One error hierarchy: `VDBToolsError` with `VdbFormatError`, `NvdbFormatError`, `WvdbFormatError` and
  `VDBUnsupportedError`.

**three.js adapter (`@pmndrs/vdb/three`)**

- `getDevice(renderer)` and `getGPUTexture` so tools share one GPU device; `VDBGridNode` with the `vdbSample` and
  `vdbReadValue` TSL helpers.
- `VDBVolumeMaterial` (with `vdbProxyGeometry`), `VDBSequence` (frame playback on `pool.replace`), and compute
  wrappers (`vdbGridStats`, `vdbDecodeToAtlas`).
- Coarse-first streaming: `vdbStreamCoarseFirst` and `vdbCoarseFirstApply`, with `bind` to update material, mesh and
  node after each swap.
- Coarse-first into the froxel renderer without a rebuild (G16a): `vdbSparseSource(..., { followImage: true })`
  re-reads its boxes and rebuilds its pyramid after a `pool.replace` changes the grid's box (boxes, sizes and LOD levels
  are uniforms then), and a `VDBFrameVolume` whose box is the source's follows it. `VDBCoarseFirstEvent.types` lists
  the family's grid types for `new VDBGridNode(renderer, pool, { types })`, so one node, source and volume take the
  preview and the full grid with no shader or pipeline built at the swap.
- The froxel renderer, ported from mjurczyk/openvdb and re-based on the sparse pool: `VDBFrameVolume` and
  `VDBFrameRenderer` (`vdbFrameRenderer`) with `'volume'` and `'frame'` lighting, temporal accumulation, phase
  functions including Lorenz-Mie, multiple scattering (two-sided, octaves, neural), spectral media and measured
  presets (`vdbFrameMedium`), mesh shadows, and emission light (`VDBFrameEmissionLight`, blackbody).
- Volume sources with LOD: `vdbDenseSource` / `vdbDenseTextures` (dense) and `vdbSparseSource` (coarse pyramid,
  node-average LOD, optional HDDA empty-space skipping).
- `VDBLevelSetMaterial` (sphere-traced level-set surfaces lit by three's lights and shadows) and `VDBPoints`.
- Froxel renderer API (K5.9): one place for the phase (the renderer's `settings.phase*` is every volume's; a volume's
  `phase*` props are optional `'volume'`-lighting overrides, `volume.getPhase()`); `volume.setMedium(name | props |
  null)` applies a measured medium in one call (albedo, extinction spectrum, the renderer's phase, spectral on);
  `densityMean` fixes the mean `normalizeDensity` divides by (one mean for a sequence); `volume.bbox` is the resolved
  box; the volume follows a `source.replace()` by itself (`syncSource`, per draw).
- `VDBSequence<TFrame>` plays any frame type; `start({ source })` swaps dense `.wvdb` frames into a
  `vdbDenseTextures` source. A dense `replace` reads a channel the frame lacks as its absent value (emission 0, mask
  and albedo 1) and ignores a channel the source lacks. A `seek` while stopped shows the frame once decoded.
- `VDBSequence` frame range and ping-pong: `range: [start, end]` (inclusive; default all frames) limits playback, and
  `loopMode: 'once' | 'repeat' | 'pingpong'` (default `'repeat'`) holds, wraps or turns around at the range end (each
  end frame shown once per turn). `setRange()` / `setLoopMode()` change them while playing; the prefetch ring follows
  the playback order. New types `VDBSequenceRange`, `VDBSequenceLoopMode`.
- `wvdbDenseToNvdb(...).sparseSourceOptions` (`@pmndrs/vdb/tools`): the index box, dense stats and box that line a
  sparse copy of a `.wvdb` level up with the dense source, spread into `vdbSparseSource`.

### Changed

- `vdbDecodeToAtlasGpu` / `vdbDecodeToAtlas` / `vdbDecodeToAtlasCpu` sample voxel centres: cell `i` reads index
  position `min + (i + 0.5) * (max - min + 1) / n - 0.5`, so at full resolution it is voxel `min + i` (v1 sampled
  half a voxel past, and the last cell read the background). Atlases span the box `[min - 0.5, max + 0.5]` instead
  of `[min, max + 1]`.
- `VDBSequence` has one loop knob: the `loop: boolean` option and getter are gone; `loopMode: 'once' | 'repeat' |
  'pingpong'` (default `'repeat'`, as `loop: true` was; `'once'` is the old `loop: false`, holding at the range end)
  is settable while playing with `setLoopMode()`. A ping-pong keeps its direction across `stop()` / `resume()`,
  `seek()` and `setRange()` (RV).

### Fixed

- `VDBSequence` ping-pong paused on the way back resumed forward, onto a frame its prefetch ring had evicted (a
  stall and a dropped frame); it now resumes on the way back (RV).
- `VDBSequence`: a frame the clock made due, still decoding at `stop()`, was shown when its decode landed; now only a
  frame asked for (`start`, `seek`, `setRange`, `setLoopMode`) lands while stopped (RV).
- `vdbSparseSource` with `followImage`: a new image whose grid type the `VDBGridNode` does not compile read 0 silently;
  it now throws `VDB_TYPE_NOT_COMPILED` naming `VDBCoarseFirstEvent.types` as the fix (as does making a source over
  such a grid) (RV).
- `vdbSparseSource` kept a stats listener (and, with `followImage`, a layout listener) for every `VDBFrameVolume` made
  over it, for the source's lifetime (RV).
- `vdbSparseSource` with `followImage` destroyed the old pyramid textures at once on a swap (three r187's
  `texture.dispose()` destroys the GPU texture), though a pass recorded in the same render could still bind them; they
  are now destroyed once the queue's submitted work is done (RV).
- A `VDBFrameVolume` over a dense source kept the first frame's box: a `VDBSequence` frame with another `.wvdb` box was
  stretched into it. The box now follows the frame's box unless the volume was given a `bbox`, as mjurczyk's WVDB
  sequences give each frame its own box (RV).
- `wvdbDenseToNvdb` gave the grid one voxel size (the x side's), so a `.wvdb` level with non-cubic voxels (any
  default bake: each side's texel count rounds on its own) read back shifted and stretched in world space. Each axis
  now gets its own voxel size; smoke.vdb's default 128 bake measures 42.3% with `vdbResampleError` (was 45.4%; a
  `dimensions: [128, 128, 128]` bake 37.4%, was 92.4%) (G15a).
- `VDBFrameVolume.densityScale` had no effect on a sparse source: the density uniform's per-render stats refresh
  overwrote the per-draw value. A new mean from a replaced image is now applied once, when its readback lands (K5.9a).
- Mesh shadows with `multipleScattering: 'neural'` and temporal/jitter in `'frame'` lighting failed WGSL validation
  in `VDBFrameTransmittanceMaterial` ("unresolved value 'nodeUniform0'"): the network's layout function is now built
  per material build (K5.9b).

### Notes

- `vdbReadValueCpu` returns the exact f64 decode; `vdbReadValueF32` matches the GPU evaluation order. The two can
  differ by 1 ulp on Fp grids.
- Public names follow D32: library API is `VDB*` / `VDB_*` / `vdb*`; anything bound to one file format keeps its
  prefix (`Vdb*` for `.vdb`, `Nvdb*` for `.nvdb`, `Wvdb*` for `.wvdb`). Each entry point exports only the
  user-facing API.
- The `majorant` WGSL profile is not in 0.1 (`VDB_BAD_OPTION`).
- `@webgpu/types` is a dependency so the shipped declarations type-check in your project.
- The vendored `pnanovdb.wgsl` keeps its Apache-2.0 licence and NOTICE, shipped in the package, as does
  `THIRD_PARTY_NOTICES.md`.
