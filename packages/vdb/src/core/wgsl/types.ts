import type { VDBGridTypeName, VDBSlot } from "../types.js";

/**
 * Generator profiles; each includes the previous one, except that `majorant`
 * (P1.3) is `sample` plus the majorant walk, and includes `march` only with
 * `majorant: 'nodeMax'`.
 */
export type VDBModuleProfile = "read" | "sample" | "march" | "majorant";

/**
 * Opt-in WGSL helpers (K1.7a). None is emitted unless listed in `helpers`, so
 * a module without them is byte-identical to one generated before they
 * existed.
 *
 * - `'cellBoundTrilinear'` (`march`): `vdbCellBoundTrilinear(acc, ijk, dim) -> f32`,
 *   the max of `vdbNodeMax` over the 2x2x2 block of `dim`-cells starting at
 *   the cell that holds `ijk`: a bound for every trilinear sample whose base
 *   voxel `floor(p)` lies in that cell.
 * - `'hddaCellEnd'` (`march`): `vdbHddaCellEnd(h: ptr<function, VdbHdda>) -> f32`,
 *   the ray `t` where the HDDA's current cell ends (`min(next, tmax)`).
 * - `'nodeAverage'` (`march`): `vdbNodeAverage(acc, ijk, dim) -> f32`, the box
 *   mean of the aligned `dim`-cell (8: leaf, 128: lower) holding `ijk` from the
 *   node's average statistic (K3.2, the `'node-average'` LOD of the sparse
 *   volume source): a tile's value; a leaf's `ave * activeVoxels / 512`
 *   (inactive voxels count as 0, the fog background); a lower node's `ave`
 *   (the mean of its ACTIVE voxels; also for `dim > 128`). Without stats, the value at `ijk`.
 * - `'rayClipSupport'` (`sample`+): `vdbRayClipSupport(g, o, d, t) -> bool`,
 *   `vdbRayClip` against the sampler's support box: `[min - 1, max + 1)` for
 *   trilinear, `[min - 0.5, max + 0.5)` for nearest.
 * - `'fastTrilinear'` (`sample`+, sampler `'trilinear'`; K3.2d): `vdbSampleFast(acc, xyz) -> f32`,
 *   bit-identical to `vdbSample`: it takes the base voxel's lower node (the
 *   accessor's cached one, else one descent) and reads each of the 8 taps as
 *   one lower-node child lookup, the same work in every lane (no per-tap tree
 *   walk, no leaf-cache thrash where the cell straddles leaves); a base on a
 *   lower node's +x/+y/+z face (or, with `outside: 'zero'`, whose taps leave
 *   the index bbox) calls `vdbSample`. Reuse the accessor across samples to
 *   keep its cached lower node.
 * - `'levelSet'` (`march`, K3.7): `vdbLevelSetHit(g, o, d, t, sdfToIndex, maxSamples) -> bool`,
 *   the first zero crossing of a level set's trilinear SDF along an index-space
 *   ray (HDDA skip of tile and background cells above 0, sphere trace, bisection
 *   + secant), `vdbLevelSetGradient(acc, xyz, h) -> vec3f` (central differences,
 *   index space) and `vdbLevelSetNormal(g, xyz, h) -> vec3f` (world unit normal).
 *   CPU twins: `tools` `levelSetHit`, `levelSetGradient`, `levelSetNormal`.
 * - `'majorantWorld'` (`majorant`, EX1f-b): `vdbMajorantInitWorld(g, o, d, tMin, tMax) -> VdbMajorantIter`,
 *   `vdbMajorantInit` for a world-space ray. `d` is not renormalized, so `t` stays the caller's world parameter.
 * - `'majorantGlobal'` (`majorant` with `'brick'` or `'global'`): `vdbMajorantInitGlobal(g, o, d, tMin, tMax)`, the
 *   one-segment walk on the grid's global bound whatever brick bounds it has: pick bricks or the global bound per
 *   ray at run time, in one module.
 * - `'deltaTrack'` (`majorant`; needs the `random` option): `vdbDeltaTrack(it, acc, sigma, maxLookups) -> VdbCollision`
 *   (`t`, `density`, `hit`, `truncated`, `steps`, `lookups`), delta tracking over the rest of a walk: the next real
 *   collision of the medium whose extinction is `sigma * vdbSample`.
 * - `'ratioTrack'` (`majorant`; needs `random`): `vdbRatioTrack(it, acc, sigma, cutoff, maxLookups) -> VdbTransmittance`
 *   (`value`, `truncated`, `steps`, `lookups`), ratio tracking over the rest of a walk: an unbiased transmittance for
 *   the per-channel extinctions `sigma.rgb * vdbSample` under one shared majorant; Russian roulette below `cutoff`.
 *   CPU twins of the walk and the trackers: `tools` `vdbMajorantWalk`, `vdbDeltaTrack`, `vdbRatioTrack`.
 * - `'accessorUnchecked'` (`reader: 'lean'`, P1.16): `vdbAccessorInitUnchecked(g) -> VdbAccessor`, `vdbAccessorInit`
 *   without the liveness and type checks, for a grid id the host KNOWS is live and of a compiled type (a dead or
 *   foreign id reads unrelated words as a tree). It reads 2 pool words (3 in a module of several types; 6 more
 *   with `outside: 'zero'`) where `vdbAccessorInit` reads 5 (15). For a kernel that cannot keep one accessor per
 *   ray; keeping one is cheaper still.
 * - `'leafAddress'` (any profile, vendored reader; K4.22a-c2): `vdbLeafAddress(acc, ijk) -> u32`, the byte offset
 *   in the grid's image of the leaf that holds `ijk` (the address `vdbGetDim` walks to), or 0 when `ijk` lies in a
 *   tile or the background (0 is GridData, never a leaf). The partial-grid rule of the sparse source tests it
 *   against the bytes that have arrived. CPU twin: `tools` `leafAddress` (internal).
 * With `reader: 'lean'` and a `cache` of `'lower'` or `'lowerLeaf'`, `'fastTrilinear'` emits `vdbSampleFast` as
 * `vdbSample` itself (its taps already are lower-node lookups), so one kernel text serves both readers.
 */
export type VDBModuleHelper =
  | "cellBoundTrilinear"
  | "hddaCellEnd"
  | "levelSet"
  | "nodeAverage"
  | "rayClipSupport"
  | "fastTrilinear"
  | "majorantWorld"
  | "majorantGlobal"
  | "deltaTrack"
  | "ratioTrack"
  | "accessorUnchecked"
  | "leafAddress";

/** Options every binding mode shares. */
export interface VDBModuleCommonOptions {
  /**
   * Grid types to decode; others compile out and read 0. At least one.
   *
   * A module must be generated for every type the host may ever add to the
   * pool, or regenerated (and its pipeline rebuilt) when a new type arrives:
   * `pool.types` only lists the grids present now. Pass
   * `VDB_ALL_SCALAR_TYPES` to never rebuild (the largest module), and call
   * `vdbCheckModule(pool, options)` after each `add`.
   */
  readonly types: Iterable<VDBGridTypeName>;
  /** Which functions the module includes (see {@link VDBModuleProfile}). */
  readonly profile: VDBModuleProfile;
  /** `sample`+: `'trilinear'` (default) or `'nearest'` (rounds to the closest voxel). */
  readonly sampler?: "trilinear" | "nearest" | undefined;
  /** `read`+: `false` drops `vdbIsActive`. Default `true`. */
  readonly isActive?: boolean | undefined;
  /**
   * `sample`+: `'background'` (default, NanoVDB: the tree's background value)
   * or `'zero'`: sample the field that is 0 outside the index bbox `[min, max]`
   * (voxels). Trilinear is then 0 outside `[min - 1, max + 1)`, nearest outside
   * `[min - 0.5, max + 0.5)` (voxel centres at integers).
   */
  readonly outside?: "background" | "zero" | undefined;
  /** Opt-in helpers ({@link VDBModuleHelper}); a set: order and duplicates don't matter. Default none. */
  readonly helpers?: Iterable<VDBModuleHelper> | undefined;
  /**
   * `majorant` profile only (P1.3, P1.4): the walk `vdbMajorantInit` / `vdbMajorantNext` compile.
   * - `'brick'` (default): the DDA over the grid's brick-majorant cells (`pool.setMajorant` with
   *   `tools` `vdbBrickMajorant`); a grid without them walks as `'global'`.
   * - `'global'`: one segment over the sampler's support box, bounded by the record's `valueMax`.
   * - `'nodeMax'`: an HDDA over the tree bounded by node stats (needs `HAS_MIN_MAX`; adds the march
   *   layer, so the module is about 10 KiB larger).
   * Every mode also has `vdbMajorantGlobal(g) -> f32`, the scalar bound.
   */
  readonly majorant?: "brick" | "global" | "nodeMax" | undefined;
  /**
   * `majorant` profile only: also emit `vdbMajorantMinimum(it) -> f32`, the lower bound of the last
   * segment (the brick minima when the grid's majorant has them, else 0). Default false.
   */
  readonly minima?: boolean | undefined;
  /**
   * The voxel reader (P1.5): `'vendored'` (default; the audited PNanoVDB accessor) or `'lean'`, a
   * compact descent with a one-leaf cache, about a fifth of the size (`read` / Float ≤ 4 KiB), for kernels
   * near a compiler's size limit. Same public functions and values. Profiles `read`, `sample` and
   * `majorant` with `'brick'` / `'global'`; no march layer, and of the helpers only `'rayClipSupport'` and
   * the majorant profile's (`'majorantWorld'`, `'majorantGlobal'`, `'deltaTrack'`, `'ratioTrack'`).
   */
  readonly reader?: "vendored" | "lean" | undefined;
  /**
   * Helpers `'deltaTrack'` / `'ratioTrack'` only (EX1f-b), and required by them: the name of the host's random
   * function, `fn <name>() -> f32`, declared anywhere in the same shader, returning uniform numbers in [0, 1). The
   * trackers call it by name; the module declares no random state of its own. A plain WGSL identifier that does
   * not start with `vdb` (the module's own prefix).
   */
  readonly random?: string | undefined;
  /**
   * `reader: 'lean'` only (P1.16): what the accessor remembers between reads. Same values in every mode; they
   * differ in the pool words a read loads (docs: "Reads per lookup").
   * - `'leaf'` (default): the last leaf. A read in it loads 1 word, any other read walks the tree from the root
   *   (8 words). The 8 taps of a trilinear sample that straddles a leaf face in x walk 8 times.
   * - `'lower'`: the last lower node (a 128-voxel block). Every read in it is one child lookup and the value,
   *   3 words, the same work for every tap of every sample (the `vdbSampleFast` design, K3.2d).
   * - `'lowerLeaf'` (experimental): both. 1 word in the cached leaf, 3 in the cached lower node: the fewest
   *   words. Its values equal the CPU twins' on SwiftShader and on Apple Metal, but a wrong image was seen on
   *   Apple Metal in one large host kernel (issue #74: pmndrs/pathtracer's 56 KB megakernel; the reader's values
   *   were right, other variables of the kernel were not, and `'lower'` fails the same way there once its read
   *   function is a few statements longer). Use `'lower'`, and compare a large kernel's image with a reference on
   *   Metal after any change of the reader options.
   *
   * A zero-valued accessor (`var acc: VdbAccessor;`, not yet from an init function) is the null accessor in every
   * mode and both readers: `acc.ok` is false, and `vdbReadValue`, `vdbSample` and `vdbIsActive` return 0 / false.
   * A kernel may declare one and assign `vdbAccessorInit(g)` at the first lookup.
   */
  readonly cache?: "leaf" | "lower" | "lowerLeaf" | undefined;
  /**
   * Keep only these public functions and what they call (P1.16): a kernel near a compiler's size limit lists the
   * functions it calls, e.g. `['vdbAccessorInit', 'vdbSample', 'vdbMajorantInit', 'vdbMajorantNext']`, and the
   * module drops the rest (transforms, `vdbRayClip`, `vdbIsActive`, ...). Each name must be a `vdb*` function the
   * module would otherwise have. Default: everything. It shortens the module's text; a host that already removes
   * unreachable functions from its shader (a tree-shaking bundler of WGSL) gains nothing from it.
   */
  readonly keep?: Iterable<string> | undefined;
}

/** `slot` mode: the module declares `@group(g) @binding(b) var<storage, read> vdbPool: array<u32>;`. */
export interface VDBSlotModuleOptions extends VDBModuleCommonOptions {
  /** The same `VDBSlot` that `vdbModuleEntries(slot)` and `pool.bindGroupEntry(slot)` take. */
  readonly slot: VDBSlot;
  /** Absent in slot mode. */
  readonly buffer?: undefined;
}

/**
 * `buffer` mode: the module declares nothing and reads the host's
 * `array<u32>` through this WGSL expression (engine adapters, e.g.
 * `'vdbPool.value'` from three's TSL).
 */
export interface VDBBufferModuleOptions extends VDBModuleCommonOptions {
  /** WGSL expression of the host's `array<u32>` the module reads. */
  readonly buffer: string;
  /** Absent in buffer mode. */
  readonly slot?: undefined;
}

/**
 * Options of `vdbModuleWgsl` (docs/dev/design/K1-core.md §3.1): exactly one of
 * `slot` / `buffer`. Annotate a host's options as `VDBSlotModuleOptions` to
 * read `options.slot` without a non-null assertion.
 */
export type VDBModuleOptions = VDBSlotModuleOptions | VDBBufferModuleOptions;

/**
 * The type/layout-only form of `vdbCheckModule`'s options: the types a module
 * decodes and, optionally, the pool layout it targets (default
 * `VDB_GPU_LAYOUT_VERSION`). No binding or profile needed.
 */
export interface VDBModuleTypeCheck {
  /** Grid types the module decodes. */
  readonly types: Iterable<VDBGridTypeName>;
  /** Pool layout the module targets. Default `VDB_GPU_LAYOUT_VERSION`. */
  readonly layoutVersion?: number | undefined;
}

/** What `vdbCheckModule` needs from a pool (structural, so tests and adapters can pass plain objects). */
export interface VDBModulePoolLike {
  /** Grid types the pool holds now. */
  readonly types: Iterable<VDBGridTypeName>;
  /** The pool's layout version. */
  readonly layoutVersion: number;
  /**
   * Optional (`VDBGridPool` has it; EX1f-a): the live grids whose global value bound is not finite. With it,
   * `vdbCheckModule` throws `VDB_NO_STATS` for a `majorant` module that would walk one of them on that bound.
   */
  readonly unboundedGrids?: Iterable<{ readonly id: number; readonly hasStats: boolean; readonly hasBrickMajorant: boolean }> | undefined;
}
