# Pathtracer integration guide, full version (P1.7, P1.8, P1.9, P1.10, P1.11, P1.13)

Appendix of [P1-15-12](./P1-15-12.md) (2026-11-29). Drafted by a read-only pass over pmndrs/pathtracer main `06488fa`;
nothing here was run in that repo. The handoff has the short version.

**Corrected 2026-11-30 (P1.17, issue #70)** against what the integration built
([pmndrs/pathtracer PR #73](https://github.com/pmndrs/pathtracer/pull/73), branch `nanovdb-grid-source`). Four errors of
the first version are fixed in place and marked "P1.17": the slab check (1.8), the browser / Node split of the
`vdb-nanovdb` module (1.7, 2), the `PtNanovdbSync` sketch (1.5) and the reference PFMs of the gate (3). The rest is the
draft as written; where it and PR #73 disagree, the PR is right.

Audience: a coding session working IN pmndrs/pathtracer, on top of main `06488fa`. Nothing here edits `@pmndrs/vdb`.
Line numbers are `main:<file>` at `06488fa` (read with `git show main:<file>`); they will drift, so grep the quoted text.
The pathtracer's `CLAUDE.md` rules apply (kernel text byte-identical when the setting is off: `node bench/size-snapshot.ts <dir>` before and after, then `diff -rq`; `--args` takes one `k=v` token each; no timings from a loaded machine).

## 0. What you get from @pmndrs/vdb (names to use)

Released in the 0.2.0 line (unreleased today; see P1.11 for how to consume it before the publish):

- `@pmndrs/vdb/tools`: `parseVdb`, `vdbBuildFromDense(values /* x-major */, dims, opts?)`, `writeNvdb(images, { codec })`, `NvdbFile.fromArrayBuffer(buf).gridImage(i)`, `vdbBrickMajorant(image, { brickLog2, minima, align: 'pathtracer', outside: 'zero', resolution })`, `vdbReadValueF32Cpu(image, [i, j, k])`, `vdbSampleTrilinearCpu`.
- `@pmndrs/vdb` (core): `VDBGridPool.create(device)`, `pool.add(image, { label, majorant })`, `pool.flush()`, `pool.update(encoder)`, `pool.version`, `pool.bindGroupEntry({ group, firstBinding })`, `pool.types`, `vdbModuleWgsl(options)`, `vdbModuleEntries(slot)`, `vdbCheckModule(pool, options)`.
- WGSL (module `profile: 'majorant'`): `vdbAccessorInit(g)`, `vdbSample(&acc, xyz)`, `vdbMajorantInit(g, o, d, tMin, tMax)`, `vdbMajorantNext(&it) -> vec3f(t0, t1, bound)`, `vdbMajorantMinimum(&it)`, `vdbMajorantGlobal(g)`.
- Added by P1.15 / P1.12 (this handoff): `pool.buildMajorant(id, options)` (GPU build, same options as `vdbBrickMajorant`, recorded into the next `pool.update(encoder)`, bit-equal to the CPU builder, rebuilt on `pool.replace`) and `vdbBrickAtlas(image, { resolution })` in `@pmndrs/vdb/tools` (your `BrickAtlas` shape, bit-identical to `buildBrickAtlas`). `pool.info(id).majorantBuilt` is `true` for a majorant the pool builds and `false` for one set from `vdbBrickMajorant` data (the field was `majorantOnGpu` before 0.2.0). Both are optional: everything below works with the CPU `vdbBrickMajorant`.

Contract facts (P1-ours handoff, verified by our tests): a `vdbBuildFromDense` image of your `vdb-smoke.f32` (transposed) equals it bit for bit at every voxel centre; `vdbSample` with module `outside: 'zero'` equals your `gridDensity` at 10k index points (worst |delta| 0); `align: 'pathtracer'` majorants equal your `brickMajorants` (max and minima); our brick walk equals your `ddaSegments` (zero-length segments dropped) to 1e-5 in t.

---

## 1. P1.7 `volumes.gridSource: 'nanovdb'`

### 1.1 Design decisions (read first)

1. Setting name and plumbing follow V3.2's `gridLayout`: `PtVolumeOptions.gridSource?: 'dense' | 'nanovdb'` (volume.ts, next to `gridLayout?` at line 136), adapter setting `volumeGridSource`, page arg `pt_grid_source=nanovdb`. Default `'dense'` leaves every kernel byte-identical (gated blocks must emit the OLD text when off: CLAUDE.md line 394 and 404 rules on template strings).
2. The library stays free of a hard dependency on `@pmndrs/vdb`. Two pure/structural pieces cross the boundary:
   - `volumes.nanovdb: { wgsl: string }`: the text of `vdbModuleWgsl(...)`, appended inside the `bind` part. `ptVolumeWgsl` stays a pure string function (its unit tests need no GPU; the options object is `JSON.stringify`-compared in `ptVolumeMediaCompatible`, which is fine for a string).
   - kernel option `volumeNanovdb: PtNanovdbPool` (structural: `version`, `update(encoder)`, `bindGroupEntry(slot)`), so `VDBGridPool` satisfies it without an import. The kernel never owns or destroys the pool (the creator disposes it).
   Suggestion for the module text: the bench/adapter builds it (it already imports bench-only helpers); optional later: a `@pmndrs/pathtracer` helper behind an optional peer dependency on `@pmndrs/vdb` (the V3.4 row in TASKS already suggests that shape).
3. Binding: reuse `PT_VOLUME_BINDING` (16) for the pool. In nanovdb mode the density texture, the majorant texture (17), the indirection (21) and the sampler (20) are all absent, so 16 is free, and `ioBindings` (wavefront.ts:205) already puts 16 into the intersect and shadow kernels only when `extra.volumeGrid`. Only the layout entry type changes (texture -> `read-only-storage` buffer). Alternative (a new constant, e.g. 23): clearer in dumps, costs an extra branch in `ioBindings`; I recommend reuse.
4. One pool, grid id per medium: the id rides in the medium table's `info` row (see 1.5). Several grid media can share the binding (P1.6 is proven on our side), but `sceneVolumes` (bench/scenes/volumes.ts:11-14, throw at ~line 40) allows ONE grid medium per scene today. Multi-grid scenes are a follow-up, not part of P1.7's acceptance.
5. Refuse combinations that have no meaning with a pool: `gridLayout: 'atlas'`, `densityFilter: 'hardware'`, `volumeGrid.format` `r16float`/`r8unorm` (the pool holds f32 NanoVDB images). Supported: `majorant: 'global' | 'brick'`, `shadowTracking` `residual`/`telescoping`, `freeFlight: 'decomposition'` (they need minima: build with `minima: true`), VSPG, forced NEE, emission (global majorant only, as today).

### 1.2 Group-2 bindings today (main)

Constants at volume-wgsl.ts:25-33. Megakernel layout entries at megakernel.ts:392-396, bind group entries at megakernel.ts:621-625; wavefront entries at wavefront.ts:356, resources at wavefront.ts:897-901.

| Binding | Constant | Content | Present when |
| --- | --- | --- | --- |
| 16 | `PT_VOLUME_BINDING` | density `texture_3d<f32>` (`r32float` / `r16float` / `r8unorm`; the ATLAS with `gridLayout: 'atlas'`) | grid medium |
| 17 | `PT_VOLUME_MAJORANT_BINDING` | brick majorant `texture_3d<f32>` (`r32float` max, or `rg32float` max,min) | `majorant: 'brick'` |
| 20 | `PT_VOLUME_SAMPLER_BINDING` | linear sampler | `densityFilter: 'hardware'` |
| 21 | `PT_VOLUME_INDIRECTION_BINDING` | `r32uint` brick indirection | `gridLayout: 'atlas'` |
| 22 | `PT_VOLUME_MEDIA_BINDING` | medium table uniform | `runtimeParams` |

Nanovdb mode: only 16 remains, now `@group(2) @binding(16) var<storage, read> vdbPool: array<u32>` (declared by the module in slot mode: `slot: { group: 2, firstBinding: 16 }`).

### 1.3 Storage-buffer budget (10 per stage on Apple GPUs; CLAUDE.md:440)

The pool adds ONE storage buffer to a kernel and removes three textures, which do not count against the storage limit. Counts below are from `IO_BINDINGS` (wavefront.ts:99; binding 0 is a uniform, 3-7 are storage), `rtModuleStorageBuffers` (walk 3, `walkIndexed` 4, `STORAGE_BUFFER_BUDGET` in raytracer/src/trace/constants.ts:69-73) and `rtSceneCopyLayoutEntries` (1 packed, 2 split).

| Kernel | walk | scene copy | io storage | pool | total (typical) |
| --- | ---: | ---: | ---: | ---: | ---: |
| wavefront intersect (`[0,3,4,5,6]`) | 3 | 0 (1-2 with alpha MASK) | 4 (+1 accum with `volumeOutputs`) | 1 | 8 (9-10 MASK, +1 outputs) |
| wavefront shadow (`[0,1,5,6,7]`) | 3 | 0 (1-2 exact alpha shadow) | 4 | 1 | 8 (9-10) |
| wavefront shade | 0 (stripped) | 2 | 7 | 0 (no 'bind' part) | 9, unchanged |
| megakernel | 3 | 1-2 | 1 (accum; +restir 3, frame 1, counters 1, fuzz 1) | 1 | 6-7 before options |

Worst cases to refuse or test: `triangleLeaves: 'indexed'` (walk 4) + split scene + alpha MASK + `volumeOutputs` + pool = 4+2+4+1+1 = 12 on the intersect kernel. Add a unit test that sums these per kernel for the option sets the bench uses and asserts <= 10 (the existing printout is `node bench/runner/run.ts --page pt-outputs-check --args check=budget`, pt-outputs-check.ts:494-543; extend it by one buffer for volume scenes).

### 1.4 WGSL map: your functions to ours

| Yours (volume-wgsl.ts) | Ours | Notes |
| --- | --- | --- |
| `ptVolDensity(m, p)` (330-390, manual 8 taps / hw / atlas) | `var acc = vdbAccessorInit(id); vdbSample(&acc, gx)` with `gx` = your `w0..w2` affine of `p` | `outside: 'zero'` in the module = your zero outside `[0, n-1]`. Keep `if (m.info.x == 0.0) { return 1.0; }`. The accessor starts cold per call; hoisting it across tentative collisions needs `ptr<private>` -> `ptr<function>` copies (CLAUDE trap) and is a later A/B, not P1.7. |
| `struct PtDda` + `ptDdaInit` (379-431) | `VdbMajorantIter` + `vdbMajorantInit(g, a, b, 0.0, tmax)` | Cells, origin (-1), `floor((n+8)/8)` count and the entry clip are the same (`align: 'pathtracer'`). |
| `ptDdaNext(s)` -> `vec3f(t0,t1,dens)` / `vec4f(..., minorant)` (433-460) | `vdbMajorantNext(it)` -> `vec3f(t0,t1,bound)`; minorant = `vdbMajorantMinimum(it)` | Same end test `t1 <= t0`. One difference: our walk never emits a zero-length corner segment, yours can (its twin `ddaSegments` includes them) and your loops `break` on one (`if (!(sg.y > sg.x)) break;` at 466, 579), ending the ray early at an exact corner crossing. Measure-zero, so images are not bit-equal; acceptance is relMSE, not bit-identity. |
| minorant `mm.y` (rg32float `.y`) | `vdbMajorantMinimum(&it)` after `vdbMajorantNext` | Requires module `minima: true` and a range built with `minima: true`; a range without minima returns 0. |
| scalar `m.mu` for VSPG / emission / global free flight (table row 0 `.w`, `ptMediumMajorant` = `densityMax x max sigmaT`, volume.ts:284) | keep the table constant (`densityMax` from the image: its stats max) | `vdbMajorantGlobal(g)` (stats `valueMax`, clamped at 0 with `outside: 'zero'`) returns the same `densityMax` for a fresh image; use it only when the table is not compiled in (`runtimeParams` with a swapped image). No WGSL change needed for the first version. |
| callers `ptVolSampleBrick` (463), `ptVolTrBrick` (575), `ptVolTele` (526) | unchanged | They do `var dda = ptDdaInit(...)` / `ptDdaNext(&dda)` with inferred types, so a different struct type is transparent. |
| `forced-wgsl.ts:83` `ptVolDensity(m, vo + d * t)` | unchanged | Goes through the new `ptVolDensity`. |

### 1.5 Medium table: the grid id

`mediumRows` (volume-wgsl.ts:87-103) row 2 is `grid ? [max sigmaT x scale, ...resolution] : ...` (line 95). In nanovdb mode `resolution` is not read by any WGSL (it is read by the dense DDA and the dense lookups only), so reuse it: `[max sigmaT x scale, gridId, 0, 0]`. Pros: the table stride and every default kernel byte stay unchanged. Cons: `info.yzw` means two things; mitigate with a named getter `ptVolGridId(m)`. The alternative is a 7th row like lobes/emission (stride change, more text, only for nanovdb kernels); I do not recommend it.

```diff
--- a/packages/pathtracer/src/volume/volume.ts
+++ b/packages/pathtracer/src/volume/volume.ts
@@ PtMediumGrid (line 23)
   resolution: readonly [number, number, number];
   worldToIndex: readonly number[];
   densityMax: number;
+  /** P1.7 (`volumes.gridSource: 'nanovdb'`): the grid's id in the host's `VDBGridPool`. The table then carries it in `info.y` instead of the resolution. */
+  gridId?: number;
@@ PtVolumeOptions, after gridLayout (line 136)
   gridLayout?: 'dense' | 'atlas';
+  /**
+   * P1.7: where the density lives. `'dense'` (default, kernel text unchanged): the 3D texture / atlas of `volumeGrid`. `'nanovdb'`: a NanoVDB image in a `@pmndrs/vdb` `VDBGridPool`
+   * bound at group 2 binding `PT_VOLUME_BINDING` as ONE storage buffer (kernel option `volumeNanovdb`); `nanovdb.wgsl` is the `vdbModuleWgsl` text for slot `{ group: 2, firstBinding: 16 }`
+   * (profile `majorant` for `majorant: 'brick'`, else `sample`; `outside: 'zero'`; `reader: 'lean'`). Every grid medium then carries `grid.gridId`.
+   * Not with `gridLayout: 'atlas'` or `densityFilter: 'hardware'`.
+   */
+  gridSource?: 'dense' | 'nanovdb';
+  nanovdb?: { wgsl: string };
```

```diff
--- a/packages/pathtracer/src/volume/volume-wgsl.ts
+++ b/packages/pathtracer/src/volume/volume-wgsl.ts
@@ ptVolumeValidate, replace the shared-resolution check (lines 72-76)
-  const grids = v.media.filter((m) => m.grid);
-  if (grids.length > 1) {
+  const grids = v.media.filter((m) => m.grid);
+  if (v.gridSource === 'nanovdb') {
+    if (!v.nanovdb?.wgsl) throw new RangeError("integrator.volumes: gridSource 'nanovdb' needs `nanovdb.wgsl` (vdbModuleWgsl text)");
+    if (v.gridLayout === 'atlas' || v.densityFilter === 'hardware') throw new RangeError("integrator.volumes: gridSource 'nanovdb' does not combine with gridLayout 'atlas' or densityFilter 'hardware'");
+    for (const m of grids) if (!Number.isInteger(m.grid!.gridId) || (m.grid!.gridId as number) < 0) throw new RangeError("integrator.volumes: gridSource 'nanovdb' needs grid.gridId (the pool id) on every grid medium");
+  } else if (grids.length > 1) {
     const [a] = grids;
     for (const m of grids) if (m.grid!.resolution.join() !== ...) throw ...
   }
@@ mediumRows (line 95)
-    grid ? [Math.max(...m.sigmaT) * k, ...grid.resolution] : ...
+    grid ? [Math.max(...m.sigmaT) * k, ...(grid.gridId !== undefined ? [grid.gridId, 0, 0] : grid.resolution)] : ...
@@ ptVolumeMediaCompatible (line ~127): also compare gridId
+    if (a.grid && b.grid && a.grid.gridId !== b.grid.gridId) bad(`medium ${i} grid id`);
@@ ptVolumeWgsl (line 157+)
   const atlas = grid && v.gridLayout === 'atlas';
+  const nano = grid && v.gridSource === 'nanovdb';
@@ 'bind' chunk (lines 191-197): the pool replaces the textures
-    chunks.push(`${grid ? `@group(2) @binding(${PT_VOLUME_BINDING}) var ptVolGrid: texture_3d<f32>;
-` : ''}${atlas ? ... : ''}${hw ? ... : ''}${brick ? `@group(2) @binding(${PT_VOLUME_MAJORANT_BINDING}) var ptVolMaj: texture_3d<f32>;
-` : ''}`);
+    chunks.push(nano ? `${v.nanovdb!.wgsl}
+fn ptVolGridId(m: PtVolMedium) -> u32 {
+    return u32(m.info.y);
+}
+` : `${grid ? ...existing text unchanged... : ''}`);
```

`ptVolGridId` uses `PtVolMedium`, which is declared in the `tables` part (line ~244). WGSL allows any order of module-scope declarations, but keep the function in the `density` part (before `ptVolDensity`) to stay with the part rules (`density` needs `bind`; `bind`-only kernels such as the wavefront's `['seedOf','bind','tables','density',...]` already include both).

```diff
@@ 'density' chunk (line 330): add a nanovdb branch ahead of the dense text
   if (has('density')) chunks.push(/* wgsl */ `
+${nano ? `fn ptVolDensity(m: PtVolMedium, p: vec3f) -> f32 {
+    if (m.info.x == 0.0) {
+        return 1.0;
+    }
+    let gx = vec3f(dot(m.w0.xyz, p) + m.w0.w, dot(m.w1.xyz, p) + m.w1.w, dot(m.w2.xyz, p) + m.w2.w);
+    var acc = vdbAccessorInit(u32(m.info.y));
+    return vdbSample(&acc, gx);
+}
+` : `
 fn ptVolDensity(m: PtVolMedium, p: vec3f) -> f32 {
 ...existing...
 }
+`}
@@ the `${brick ? `struct PtDda ...` block (lines 379-461): nanovdb variant of ptDdaInit / ptDdaNext
+${brick && nano ? `
+fn ptDdaInit(m: PtVolMedium, o: vec3f, d: vec3f, tmax: f32) -> VdbMajorantIter {
+    let a = vec3f(dot(m.w0.xyz, o) + m.w0.w, dot(m.w1.xyz, o) + m.w1.w, dot(m.w2.xyz, o) + m.w2.w);
+    let b = vec3f(dot(m.w0.xyz, d), dot(m.w1.xyz, d), dot(m.w2.xyz, d));
+    return vdbMajorantInit(u32(m.info.y), a, b, 0.0, tmax);
+}
+fn ptDdaNext(s: ptr<function, VdbMajorantIter>) -> ${minima ? 'vec4f' : 'vec3f'} {
+    let sg = vdbMajorantNext(s);
+${minima ? '    return vec4f(sg, vdbMajorantMinimum(s));' : '    return sg;'}
+}
+` : brick ? `...existing struct PtDda, ptDdaInit, ptDdaNext...` : ''}
 fn ptVolSampleBrick(...)    // unchanged
```

Mind the existing structure: `ptVolSampleBrick` and `ptVolTrBrick` live inside the same `${brick ? ...}` template as the DDA, so split the template at the DDA's end rather than wrapping the callers. Back-ticks inside WGSL comments break the template literal (CLAUDE trap); do not copy backticks into WGSL comments.

Other `ptVolMaj` references: with `nano` the `brick` flag must NOT emit the `ptVolMaj` binding (above) and no code reads `textureLoad(ptVolMaj, ...)` (it lives inside the replaced `ptDdaNext`).

Also add `PtNanovdbPool` (new file `packages/pathtracer/src/volume/nanovdb.ts`, exported from `src/index.ts` next to the volume exports):

```ts
/** What a kernel needs of a `@pmndrs/vdb` `VDBGridPool` (structural: no import of @pmndrs/vdb). */
export interface PtNanovdbPool {
  readonly version: number;
  update(encoder: GPUCommandEncoder): void;
  bindGroupEntry(slot: { group: number; firstBinding: number }): GPUBindGroupEntry;
}
export const PT_NANOVDB_SLOT = { group: 2, firstBinding: 16 /* PT_VOLUME_BINDING */ } as const;

/** Keeps a kernel's io bind group in step with the pool: update first, rebuild when the buffer changed. */
export class PtNanovdbSync {
  private seen: number | null = null;
  constructor(readonly pool: PtNanovdbPool) {}
  /** Call at the top of `encode`, before any bind group is built or reused this frame. True = rebuild the io group. */
  update(encoder: GPUCommandEncoder): boolean {
    this.pool.update(encoder); // CLAUDE trap (vdb): update BEFORE building bind groups; a growth replaces pool.buffer
    const moved = this.seen !== null && this.pool.version !== this.seen;
    this.seen = this.pool.version;
    return moved;
  }
}
```

P1.17: the first version of this sketch started with `seen = -1` and so reported "moved" on the first frame: the io
group, which the kernel builds lazily on that frame anyway, was thrown away and built twice. `null` means "no group
built against this pool yet"; only a later change of `version` (a growth replaced the buffer) asks for a rebuild.

### 1.6 Megakernel and wavefront

```diff
--- a/packages/pathtracer/src/integrator/megakernel.ts
+++ b/packages/pathtracer/src/integrator/megakernel.ts
@@ options, after volumeGrid (lines 93-94)
+  /** P1.7 (`volumes.gridSource: 'nanovdb'`): the host's pool of NanoVDB images (replaces `volumeGrid`, binding `PT_VOLUME_BINDING`). Not owned: the kernel never destroys it. */
+  volumeNanovdb?: PtNanovdbPool;
@@ create (353-369)
-    if (volumeGrid && !options.volumeGrid) throw new Error('PtMegakernel: integrator.volumes has a grid medium: pass the `volumeGrid` option (resolution + density)');
+    const nano = volumeGrid && options.integrator?.volumes?.gridSource === 'nanovdb';
+    if (nano && !options.volumeNanovdb) throw new Error("PtMegakernel: gridSource 'nanovdb' needs the `volumeNanovdb` option (a VDBGridPool)");
+    if (volumeGrid && !nano && !options.volumeGrid) throw new Error('PtMegakernel: integrator.volumes has a grid medium: pass the `volumeGrid` option (resolution + density)');
@@ (369) the brick majorant check lives in the pool now
-    if (volumeGrid && options.integrator?.volumes?.majorant === 'brick' && !options.volumeGrid?.majorant) throw ...
+    if (volumeGrid && !nano && options.integrator?.volumes?.majorant === 'brick' && !options.volumeGrid?.majorant) throw ...
@@ layout entries (392-396)
-          ...(volumeGrid && options.integrator?.volumes?.majorant === 'brick' ? [{ binding: PT_VOLUME_MAJORANT_BINDING, ... }] : []),
-          ...(volumeGrid ? [{ binding: PT_VOLUME_BINDING, visibility: COMPUTE, texture: { ... } }] : []),
+          ...(volumeGrid && !nano && options.integrator?.volumes?.majorant === 'brick' ? [{ binding: PT_VOLUME_MAJORANT_BINDING, ... }] : []),
+          ...(nano ? [{ binding: PT_VOLUME_BINDING, visibility: COMPUTE, buffer: { type: 'read-only-storage' as const } }] : volumeGrid ? [{ binding: PT_VOLUME_BINDING, ... }] : []),
@@ textures (414-431): no texture, no majorant texture
-    if (volumeGrid && options.integrator?.volumes?.gridLayout === 'atlas') {
+    if (nano) kernel.nanovdb = new PtNanovdbSync(options.volumeNanovdb!);
+    else if (volumeGrid && options.integrator?.volumes?.gridLayout === 'atlas') {
 ...
-    if (volumeGrid && options.integrator?.volumes?.majorant === 'brick') {   // line 427
+    if (volumeGrid && !nano && options.integrator?.volumes?.majorant === 'brick') {
@@ class fields (~285)
+  private nanovdb: PtNanovdbSync | null = null;
@@ encode (598): top, after the argument checks, BEFORE `this.ioGroup ??=` (607) and `beginComputePass`
+    if (this.nanovdb?.update(encoder)) this.ioGroup = null;
@@ io group entries (621-625)
-        ...(this.volumeTexture ? [{ binding: PT_VOLUME_BINDING, resource: this.volumeTexture.createView({ dimension: '3d' }) }] : []),
+        ...(this.nanovdb ? [this.nanovdb.pool.bindGroupEntry(PT_NANOVDB_SLOT)] : this.volumeTexture ? [{ binding: PT_VOLUME_BINDING, resource: ... }] : []),
```

`ptVolumeGridWithMajorant` (volume.ts:265, called at megakernel.ts:354 and wavefront.ts:331) returns its input when `volumeGrid` is undefined, so it needs no change. `ptWarnVolumeCapRisk` (megakernel.ts:364) falls back to the grid's `densityMax` when no brick values are passed: conservative, leave it.

```diff
--- a/packages/pathtracer/src/wavefront/wavefront.ts
+++ b/packages/pathtracer/src/wavefront/wavefront.ts
@@ PtwfExtraBindings (213-226)
+  /** P1.7: `volumes.gridSource: 'nanovdb'` (binding 16 is a storage buffer, no majorant / indirection / sampler texture). */
+  volumeNanovdb?: boolean;
@@ extra (line 339): volumeMajorant must be false when nano (the bricks live in the pool)
-  ...(ptVolumeHasGrid(resolved.volumes) && resolved.volumes?.majorant === 'brick' ? { volumeMajorant: true } : {}),
+  ...(ptVolumeHasGrid(resolved.volumes) && resolved.volumes?.gridSource === 'nanovdb' ? { volumeNanovdb: true } : {}),
+  ...(ptVolumeHasGrid(resolved.volumes) && resolved.volumes?.gridSource !== 'nanovdb' && resolved.volumes?.majorant === 'brick' ? { volumeMajorant: true } : {}),
@@ 341-343 checks: same split as the megakernel (`volumeGrid` / `majorant` not needed when nano)
@@ ioEntries (356): add before the PT_VOLUME_BINDING texture case
+   : binding === PT_VOLUME_BINDING && extra.volumeNanovdb ? { binding, visibility: COMPUTE, buffer: { type: 'read-only-storage' } }
@@ create, texture creation (395-404): skip when extra.volumeNanovdb; `kernel.nanovdb = new PtNanovdbSync(options.volumeNanovdb!)`
@@ encode (635) and encodeIterations (747): first statement after the setScene/setFilm checks
+    if (this.nanovdb?.update(encoder)) this.ioGroups = null;
@@ makeIoGroups resources (897)
-      [PT_VOLUME_BINDING]: this.volumeTexture ? this.volumeTexture.createView({ dimension: '3d' }) : undefined,
+      [PT_VOLUME_BINDING]: this.nanovdb ? this.nanovdb.pool.bindGroupEntry(PT_NANOVDB_SLOT).resource : this.volumeTexture ? ... : undefined,
```

`encode` of the wavefront (line 635) has a refill branch that delegates to `encodeIterations` (line ~640); calling the sync in both is safe (the second `update` is a no-op). `finish()` (840) also goes through `encodeIterations`.

### 1.7 Frame loop: pool, update, bind group

Your loops (`render()` in the adapter, adapters/pt-megakernel/index.ts:518+, and `wf-p5-check.ts` `render`) do `encoder = createCommandEncoder(); kernel.encode(encoder, n); queue.submit([encoder.finish()])`. That is exactly the vdb pattern: `pool.update(encoder)` records into the same encoder before the compute pass, then the bind group is built or reused by `pool.version`. Two kernels (megakernel and wavefront in `wf-p5-check`) may share one pool: `update` of an empty queue is cheap and idempotent.

Pool lifetime lives in the adapter (it owns `device`: `load()` line 359, `gpu.device` at 518):

P1.17: this module is loaded by the browser pages, so it must import nothing from Node (`node:fs`, `node:path`): the
script that writes `.nvdb` files is a separate Node-only file, `vdb-nanovdb-bake.ts` (section 2), which imports from
this one. The first version of this guide put both halves in `vdb-nanovdb.ts`.

```ts
// bench/scenes/volumes/vdb-nanovdb.ts (new; browser-safe: no node: imports)
import { VDBGridPool, vdbCheckModule, vdbModuleWgsl, type VDBSlotModuleOptions } from '@pmndrs/vdb';
import { NvdbFile, vdbBrickMajorant, vdbBuildFromDense } from '@pmndrs/vdb/tools';
import type { SceneVolumes } from '../volumes.ts';

/**
 * x fastest (`i + nx (j + ny k)`, the pathtracer's arrays) -> x-major (`(i ny + j) nz + k`, vdbBuildFromDense).
 * With a @pmndrs/vdb that has P1.17 this copy is not needed: `vdbBuildFromDense(density, res, { layout: 'x-fastest' })`
 * reads the array in place and gives the same image byte for byte.
 */
export function toXMajor(density: Float32Array, [nx, ny, nz]: readonly [number, number, number]): Float32Array {
  const out = new Float32Array(density.length);
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) out[(i * ny + j) * nz + k] = density[i + nx * (j + ny * k)]!;
  return out;
}

export interface NanovdbBuild { pool: VDBGridPool; wgsl: string; gridId: number; options: VDBSlotModuleOptions }

/** `nvdb`: the bytes of the scene's `.nvdb` asset when there is one (P1.8), else the image is built from the dense array. */
export async function buildNanovdb(device: GPUDevice, grid: NonNullable<SceneVolumes['grid']>, o: { brick: boolean; minima: boolean; nvdb?: ArrayBuffer }): Promise<NanovdbBuild> {
  const res = grid.resolution as [number, number, number];
  const image = o.nvdb ? NvdbFile.fromArrayBuffer(o.nvdb).gridImage(0) : vdbBuildFromDense(toXMajor(grid.density, res), res);
  const pool = await VDBGridPool.create(device, { label: 'pt nanovdb pool' });
  const majorant = o.brick ? vdbBrickMajorant(image, { align: 'pathtracer', resolution: res, minima: o.minima, outside: 'zero' }) : undefined;
  const gridId = pool.add(image, { label: 'pt grid', ...(majorant ? { majorant } : {}) });
  // With pool.buildMajorant (P1.15): pool.add(image) then pool.buildMajorant(gridId, { align: 'pathtracer', resolution: res, minima: o.minima, outside: 'zero' }).
  pool.flush();
  const options: VDBSlotModuleOptions = {
    slot: { group: 2, firstBinding: 16 }, // PT_VOLUME_BINDING
    types: [...pool.types],
    profile: o.brick ? 'majorant' : 'sample',
    ...(o.brick ? { majorant: 'brick' as const, minima: o.minima } : {}),
    outside: 'zero',
    reader: 'lean', // 8.3 KiB brick + minima + zero for Float, against ~20 KiB for the vendored accessor
  };
  vdbCheckModule(pool, options);
  return { pool, wgsl: vdbModuleWgsl(options), gridId, options };
}
```

Adapter changes (index.ts):

```diff
--- a/bench/adapters/pt-megakernel/index.ts
+++ b/bench/adapters/pt-megakernel/index.ts
@@ settings (after line 60)
+  /** P1.7: `'nanovdb'` reads the grid from a @pmndrs/vdb pool (`volumes.gridSource`); default dense. Page arg `pt_grid_source`. */
+  volumeGridSource?: 'dense' | 'nanovdb';
@@ config echo (line 304)
+        ...(settings.volumeGridSource === 'nanovdb' ? { volumeGridSource: 'nanovdb' } : {}),
@@ load(), after `volumes` is final (line 483) and before kernelOptions (485)
+    const nanoOn = this.settings.volumeGridSource === 'nanovdb' && !!volumes?.grid;
+    if (nanoOn && (this.settings.volumeGridFormat === 'r16float' || this.settings.volumeGridFormat === 'r8unorm' || this.settings.volumeGridLayout === 'atlas' || this.settings.volumeDensityFilter === 'hardware')) throw new Error("pt-megakernel: volumeGridSource 'nanovdb' does not combine with volumeGridFormat r16float/r8unorm, volumeGridLayout atlas or volumeDensityFilter hardware");
+    const minima = this.settings.volumeShadow === 'residual' || this.settings.volumeShadow === 'telescoping' || this.settings.volumeFreeFlight === 'decomposition';
+    const nano = nanoOn ? await buildNanovdb(device, volumes!.grid!, { brick: this.settings.volumeMajorant === 'brick', minima }) : null;
+    this.nanoPool?.dispose();
+    this.nanoPool = nano?.pool ?? null;
@@ kernelOptions (485): no `volumeGrid`, add the pool
-    const kernelOptions = { ...(volumes?.grid ? { volumeGrid: { ...volumes.grid, ... } } : {}), ...
+    const kernelOptions = { ...(volumes?.grid && !nano ? { volumeGrid: { ...volumes.grid, ... } } : {}), ...(nano ? { volumeNanovdb: nano.pool } : {}), ...
@@ the `volumes: { ...volumes.options, ... }` literal inside it
-      ...(this.settings.volumeGridLayout === 'atlas' ? { gridLayout: 'atlas' as const } : {}),
+      ...(this.settings.volumeGridLayout === 'atlas' ? { gridLayout: 'atlas' as const } : {}),
+      ...(nano ? { gridSource: 'nanovdb' as const, nanovdb: { wgsl: nano.wgsl }, media: volumes!.options.media.map((m) => (m.grid ? { ...m, grid: { ...m.grid, gridId: nano.gridId } } : m)) } : {}),
@@ dispose() (line 635)
+    this.nanoPool?.dispose();
```

(`media` is placed after `...volumes.options` in that literal, so it overrides the spread value; check the order when you apply it.) The `.nvdb` bytes: fetch `${benchAssets}/generated/volumes/vdb-smoke.nvdb` when it exists (P1.8) and pass `nvdb`; otherwise the dense array is converted in the page. cloud256 is 16.7M voxels: the transpose copies 64 MB and `vdbBuildFromDense`'s time on it is unmeasured on our side, so bake a `.nvdb` asset for big grids (the P1.8 script does this for any `.f32` + `.json` pair).

`competitor.ts` (line 81 area) and `wf-p5-check.ts` (cases at 73-80):

```diff
--- a/bench/pages/competitor.ts
+++ b/bench/pages/competitor.ts
@@ after the pt_grid_layout line (81)
+    ...(args['pt_grid_source'] === 'nanovdb' ? { volumeGridSource: 'nanovdb' as const } : {}),
--- a/bench/pages/wf-p5-check.ts
+++ b/bench/pages/wf-p5-check.ts
@@ cases
+  'vol-vdb-smoke-nanovdb': { scene: 'vol-vdb-smoke', settings: { volumeGridSource: 'nanovdb' } },
+  'vol-vdb-smoke-nanovdb-brick': { scene: 'vol-vdb-smoke', settings: { volumeGridSource: 'nanovdb', volumeMajorant: 'brick' } },
+  'vol-grid-cloud-nanovdb-residual': { scene: 'vol-grid-cloud', settings: { volumeGridSource: 'nanovdb', volumeMajorant: 'brick', volumeShadow: 'residual', volumeTrRoulette: true } },
```

`wf-p5-check` builds its wavefront from `lastKernelOptions` (adapter lines 243/260/495), so the pool rides in the options of both kernels.

### 1.8 Tests and acceptance commands

- Text level (`volume-wgsl.test.ts`, pattern of lines 41-60): nanovdb text contains `@group(2) @binding(16) var<storage, read> vdbPool`, `vdbSample(`, (brick) `vdbMajorantInit(`, no `texture_3d`, no `ptVolMaj`, `balanced()`, `declaredIdentifiers` not in `RESERVED`; `build(gridded)` and `build(bricked)` text equals the pre-change text (no new `ptVolGridId` in dense mode). The test needs a module text: add `@pmndrs/vdb` as a devDependency of `packages/pathtracer` and call `vdbModuleWgsl`, or paste a fixed small module in a test constant.
- Default kernels byte-identical: `node bench/size-snapshot.ts /tmp/before` on main, apply, `node bench/size-snapshot.ts /tmp/after`, `diff -rq` (empty except new variant files from 1.9).
- `vol-grid-slab` closed form (`expected` mean 0.49703 in the scene, tolerance in scenes/volumes/index.ts; `docs/internal/design/volumes.md:60-70`): `node bench/adapters/matrix.ts --renderers pt-megakernel --scenes vol-grid-slab --spp 1024 --name nvdb-slab --extra pt_grid_source=nanovdb`, then `node bench/adapters/nanovdb-check.ts --expect nvdb-slab` (the scene's analytic expectation, `expectationOf` of `pt-agreement.ts`). Repeat with `pt_volume_majorant=brick`. P1.17: the first version said `pt-agreement.ts --report nvdb-slab`; that throws on `vol-grid-slab`, because `--report` loads the 4096 spp pbrt and Mitsuba PFMs of every cell and this scene's Mitsuba reference is not usable (its `gridvolume` clamps outside the cell centres: 0.49222 against the closed form 0.49703). PR #73 added `nanovdb-check.ts` for scenes without references; its `--pair <a>,<b>` is the relMSE of two grid sources.
- `vol-cl-cloud256` same seed, dense vs nanovdb, relMSE <= 1e-5: `node bench/scenes/volumes/cloud-grid.ts`, then `matrix.ts --scenes vol-cl-cloud256 --spp 64 --name nvdb-cl-a --extra pt_volume_majorant=brick` and `--name nvdb-cl-b --extra pt_volume_majorant=brick,pt_grid_source=nanovdb`, then `node bench/metrics/compare.ts <a>.pfm <b>.pfm` (prints relMSE). Do not expect bit-identity (corner segments, summation order); the wavefront-vs-megakernel gate is separate (`wf-p5-check`, 1.9).
- Storage buffers: 1.3 table; `pt-outputs-check check=budget`.

### 1.9 Ambiguities, with a suggestion

- Reuse of binding 16 vs a new constant (1.1.3): reuse. Con: a dump shows a buffer where a texture used to be.
- Grid id in `info.y` vs a new row (1.5): `info.y`.
- Where the module text is built (bench vs a library helper with an optional peer dependency): bench for P1.7; revisit with P1.11.
- Accessor per `ptVolDensity` call (cold cache) vs hoisted: per call first. Its A/B is the leaf-cache effect and belongs to P1.10 / our P1.5a.
- `pool.buildMajorant` (GPU) vs `vdbBrickMajorant` (CPU): CPU for a static scene (works today). Switch when released; same bytes, recorded by the same `pool.update(encoder)` that `PtNanovdbSync` already calls. It matters for sequences (`pool.replace` rebuilds it), which no pathtracer scene does yet.

---

## 2. P1.8 `vdb-smoke.nvdb` that keeps the pbrt references valid

The references (`bench/references/vol-vdb-smoke/{pbrt-v4-cpu,mitsuba3-llvm_ad_rgb}-*spp.pfm`) were rendered from the dense `vdb-smoke.f32` (60 x 115 x 60, peak 5.38671875 before normalisation; `vdb-smoke.json`). The `.nvdb` must reproduce those 414,000 f32 voxels exactly, in the same index space: `vdbBuildFromDense` with the default `origin [0,0,0]` and `background 0` puts voxel `(i, j, k)` of the array at index `(i, j, k)`, so `gridWorldToIndex(resolution, bounds, transform)` (volume.ts:442) is unchanged and the pool's own map is never used.

Script `bench/scenes/volumes/vdb-nanovdb-bake.ts` (P1.17: its own Node-only file, not the CLI half of the browser module in 1.7, which cannot import `node:fs`; it follows `vdb-grid.ts` conventions: main guarded by `import.meta.url === process.argv[1]`, output into `GENERATED_DIR`, git-ignored derivative of the CC BY-SA sample):

```ts
// node bench/scenes/volumes/vdb-nanovdb-bake.ts [<name> ...]     default: vdb-smoke   (reads generated/volumes/<name>.{f32,json}, writes <name>.nvdb)
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { NvdbFile, vdbBuildFromDense, vdbReadValueF32Cpu, writeNvdb } from '@pmndrs/vdb/tools';
import { GENERATED_DIR } from './vdb-grid.ts';
import { toXMajor } from './vdb-nanovdb.ts'; // the browser-safe module of 1.7 (this file is the only one with node: imports)

export function bakeNvdb(name: string): { file: string; voxels: number; bytes: number } {
  const meta = JSON.parse(readFileSync(join(GENERATED_DIR, `${name}.json`), 'utf8')) as { resolution: [number, number, number] };
  const raw = readFileSync(join(GENERATED_DIR, `${name}.f32`));
  const density = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
  const [nx, ny, nz] = meta.resolution;
  if (density.length !== nx * ny * nz) throw new Error(`${name}: ${density.length} values for ${nx} x ${ny} x ${nz}`);
  const image = vdbBuildFromDense(toXMajor(density, meta.resolution), meta.resolution, { gridName: 'density' }); // FogVolume, background 0, collapse on (values read back identically)
  const file = join(GENERATED_DIR, `${name}.nvdb`);
  const bytes = writeNvdb([image], { codec: 'zip' }); // 'none' also reads everywhere; zip keeps big grids small (needs no native tools to read: NvdbFile decodes it)
  writeFileSync(file, Buffer.from(bytes));
  // The bit-equality check, from the file just written, at EVERY voxel centre.
  const back = NvdbFile.fromArrayBuffer(bytes).gridImage(0);
  let diff = 0;
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++)
    if (!Object.is(vdbReadValueF32Cpu(back, [i, j, k]), density[i + nx * (j + ny * k)]!)) diff++;
  if (diff !== 0) throw new Error(`${name}: ${diff} of ${density.length} voxel centres differ from the .f32`);
  return { file, voxels: density.length, bytes: bytes.byteLength };
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  for (const name of process.argv.length > 2 ? process.argv.slice(2) : ['vdb-smoke']) console.log(JSON.stringify(bakeNvdb(name)));
}
```

Notes: `Object.is` so a `-0` or NaN cannot slip through (the f32 values are non-negative, zeros are +0). Run order: `node bench/scenes/volumes/vdb-grid.ts` then `node bench/scenes/volumes/vdb-nanovdb-bake.ts vdb-smoke`. Put the same check in a vitest (`vdb-nanovdb-bake.test.ts`, `describe.skipIf(!existsSync(<f32>))`, in-process: no child process is needed once P1.11 lands) and add `P1.8` to your TASKS. Our own test of the same property is `packages/vdb/test/p1/contract.test.ts` ("P1.8 (our side)"), which also compares our rebuild of the `.f32` with your generated one (bit for bit). `vdbReadValueF32Cpu` is public in `@pmndrs/vdb/tools` since 0.2.0 (renamed from `vdbReadValueF32`; CHANGELOG "Breaking (0.2.0, D36)").

---

## 3. P1.9 gate `vol-vdb-smoke`

Acceptance (TASKS P1.9): at 4096 spp relMSE vs pbrt <= 4.84e-5, image mean within 2 SE, ONE storage binding for grid data, wavefront vs megakernel per pixel <= 7e-5. Baseline today (dense): ours vs pbrt 3.8e-5, relBias 0.00%, against a pbrt-vs-Mitsuba floor of 4.8e-5 (docs/internal/design/volumes.md:80). So 4.84e-5 is the floor, not a regression allowance.

How such gates run here:

0. References (P1.17: the first version did not say this). The 4096 spp PFMs `bench/references/vol-vdb-smoke/{pbrt-v4-cpu,mitsuba3-llvm_ad_rgb}-4096spp.pfm` are git-ignored and may be absent in a fresh checkout or worktree: steps 3 and 4 then fail on a missing file, not on the gate. Render them first with `node bench/references/render.ts --scenes vol-vdb-smoke --renderers pbrt,mitsuba --spp 4096` (needs pbrt-v4 and Mitsuba 3 installed), or copy them from a checkout that has them. Re-rendered references have their own noise: quote the pbrt-vs-Mitsuba floor of the set you used (PR #73 re-rendered on 2026-11-30 and kept 4.84e-5).
1. Assets: `node bench/scenes/volumes/vdb-grid.ts` (the `.f32`), `node bench/scenes/volumes/vdb-nanovdb-bake.ts` (the `.nvdb`).
2. Own render at 4096 spp with snapshots (the competitor page; settings by `--extra pt_*`):
   `node bench/adapters/matrix.ts --renderers pt-megakernel --scenes vol-vdb-smoke --spp 4096 --snapshots 16,64,256,1024 --name vdb-smoke-nvdb --extra pt_grid_source=nanovdb,pt_volume_outputs=1`
   (`pt_volume_outputs=1` adds the per-pixel `stdError` plane, `ptDecodeVolumeOutputs`, used for the SE below; it keeps the beauty image bit-identical.)
3. Agreement table (relMSE with eps 1e-2 against pbrt and Mitsuba 4096 spp, the floor, relBias): `node bench/adapters/pt-agreement.ts --report vdb-smoke-nvdb` (needs both PFMs of step 0). Gate: `relMSE(pbrt) <= 4.84e-5`. As built, `node bench/adapters/vdb-gate.ts --report vdb-smoke-nvdb` runs this gate and step 4 together; it needs the pbrt PFM (it says how to render it when missing) and prints the Mitsuba rows only when that PFM exists.
4. Mean within 2 SE: not computed by `pt-agreement.ts`. Add a small script `bench/adapters/vdb-gate.ts` next to `vdb-eqspp.ts` (same `compareImages` / `readPFM` imports, same `bench/references/vol-vdb-smoke/pbrt-v4-cpu-4096spp.pfm`). Sketch: `se = sqrt(sum_p stdError_p^2) / P` per channel from the decoded outputs (ours), `|mean_ours - mean_pbrt| <= 2 * se` per channel. Ambiguity: pbrt's own noise at 4096 spp is ignored by that SE; the suggestion is to add the pbrt-vs-Mitsuba floor in quadrature or to also gate against the mean of the two references (as `vdb-eqspp.ts` does). Pros/cons: ignoring it is stricter on us; adding it hides a small bias. Pick one and write it in the gate's header.
5. One storage binding: the text test of 1.8 (exactly one `var<storage` in group 2 for grid data, no `texture_3d`) plus the layout test: `createBindGroupLayout` entries of the io group contain a single `buffer.type === 'read-only-storage'` at binding 16 for volume data.
6. Wavefront vs megakernel per pixel: `node bench/runner/run.ts --page wf-p5-check --args cases=vol-vdb-smoke-nanovdb,vol-vdb-smoke-nanovdb-brick variants=plain,inline spp=16 tol=7e-5` (the page's metric is the pixel's largest |difference| over its largest component; `tol` default is 1e-5; CLAUDE.md:449 quotes 7e-5 as the allowed worst case, 1e-6 typical). Same page: `timing=1 rounds=5` for the ABBA ratio (best effort; the quiet pass owns numbers).
7. Record in TASKS and `bench/results/VOLUMES.md` (table row "vol-vdb-smoke nanovdb"), and add the case to `bench/adapters/tier1-coverage` only if that matrix lists volume scenes (check before adding).

---

## 4. P1.10 A/B (both repos), one paragraph

Counters first, timing only in the quiet pass. Per scene (`vol-vdb-wdas-cloud`, `vol-vdb-bunny-cloud`, `vol-cl-cloud256`; assets from `vdb-grid.ts` / `cloud-grid.ts`), count per ray: DDA segments, accessor/density lookups, tentative (null) collisions, and the null share = (integral of bound - integral of density) / integral of bound. Ours: `node --experimental-strip-types scripts/p1/majorant-counters.mjs` (brick vs global vs nodeMax; first numbers in P1-ours: brick 0.251 / 0.853 / 0.405 null share against nodeMax 0.338 / 0.917 / 0.606 on sphere_fog / vdb-smoke / wdas, brick ~5x fewer lookups). Yours: expected collisions per path from `ptWarnVolumeCapRisk` / cap-risk.ts and the `integrator.counters` buffer if the kernel is built with it. Settings matrix (same scene copy, seed, spp; ABBA, `wf-p5-check timing=1 rounds=5` for megakernel/wavefront ratios): A = dense + `pt_volume_majorant=brick` (today), B = `pt_grid_source=nanovdb,pt_volume_majorant=brick`, C = `pt_grid_source=nanovdb` (global), D = `pt_grid_layout=atlas,pt_volume_grid=r16float` (V3.2 reference for memory: `atlasMemory`, 0.37x dense on cloud256) against `pool.usedBytes` / `pool.info(id)` byte sizes for memory, and nodeMax (ours; needs the vendored `march` module, ~30 KiB, not the lean one, so measure it in the wavefront kernels only). Include the lean vs vendored reader (`reader: 'lean'` off) once as the K1.8 / P1.5a question. Quiet-machine rules and device/browser naming are mandatory (their CLAUDE.md "This Mac is shared" trap: `sysctl vm.loadavg`, gpu-process count, quote min..max). DECISIONS change only after the A/B.

---

## 5. P1.11 consume `@pmndrs/vdb/tools` from npm, fix the stale trap, non-cubic voxels

### 5.1 What depends on our sibling checkout today

| Where | What |
| --- | --- |
| `bench/scenes/volumes/vdb-grid.ts:2-3, 12-14, 26-29, 34` | `WEBVDB_DIR` / `~/Developer/WebVDB`, `nodeImport` of `packages/vdb/dist/tools/index.js`, default input `fixtures/vdb-samples/smoke.vdb` |
| `bench/scenes/volumes/vdb-grid.test.ts:10-13, 16-19` | `webvdb` path, `have` guard on `dist/tools/index.js`, a child process (vitest cannot import the sibling) |
| `bench/scenes/volumes/vdb-worker.ts:2-3, 24` | `import(toolsUrl)` by `/@fs/` URL |
| `bench/scenes/volumes/vdb-browser.ts:3, 9-15, 38-40` | `__BENCH_WEBVDB__`, `WEBVDB_TOOLS_PATH`, `defaultWebVdbToolsUrl`, `toolsUrl` |
| `bench/pages/vdb-browser.ts:2-9, 17-20, 23-25` | fixture fetched from `${__BENCH_WEBVDB__}/fixtures/vdb-samples/smoke.vdb` |
| `bench/runner/server.ts:58-67` (`webVdbRoot`), `152` (`define __BENCH_WEBVDB__`), `160` (`fs.allow`) | the Vite plumbing for the above |
| `CLAUDE.md:917` (stale: names `packages/vdb-web-tools/dist/`, "not built on this Mac 2026-11-21"), `928`, `929` (already says "the old vdb-web-tools is gone"), `961` (Windows: `~/Developer/WebVDB`) | docs / traps |
| `TASKS.md:230` (P5.v7), `283`, `290`; `DIVERGES.md:164` (V244); `docs/internal/design/volumes.md:47` | history; leave the rows, add the P1.11 row; fix volumes.md:47 prose |

(`@pmndrs/vdb` is also not yet an npm dependency anywhere: `bench/package.json` has `@pmndrs/bvh`, `@pmndrs/downsampler` from npm and `@pmndrs/upscaler` as `link:../../upscaler`.)

### 5.2 Dependency

Our exports (`vdbBrickMajorant`, `vdbBuildFromDense`, `writeNvdb`, `NvdbFile`, the `Cpu`-suffixed readers) are in the 0.2.0 line, unreleased (package.json says 0.1.0; CHANGELOG `[Unreleased]` lists the breaking renames). `parseVdb` itself is in 0.1.0's `/tools`. So:

```diff
--- a/bench/package.json
+++ b/bench/package.json
   "dependencies": {
     "@pmndrs/bvh": "^0.1.0",
     "@pmndrs/downsampler": "^0.1.0",
+    "@pmndrs/vdb": "^0.2.0",
```

Until 0.2.0 is published, use the sibling's built package the way `@pmndrs/upscaler` is used: `"@pmndrs/vdb": "link:../../WebVDB/packages/vdb"` in `devDependencies`, after `pnpm build` in the WebVDB checkout (its published exports point at `dist/` only). Switch to `^0.2.0` in the commit that follows the release; the lockfile must not keep a `link:` (CI has no sibling). Vite: `server.ts:152` `optimizeDeps: { noDiscovery: true, ... exclude: ['@pmndrs/bvh'] }` has no pre-bundling, so add `'@pmndrs/vdb'` to `exclude` (ESM with relative `.js` imports is served as is); for the `link:` interim also add a `linkedVdbRoot()` like `linkedBvhRoot()` to `server.fs.allow` (line 160). No `development` export condition exists in our package, so there is nothing to override.

### 5.3 Diffs

```diff
--- a/bench/scenes/volumes/vdb-grid.ts
+++ b/bench/scenes/volumes/vdb-grid.ts
-import { homedir } from 'node:os';
-import { dirname, join, resolve } from 'node:path';
-import { fileURLToPath, pathToFileURL } from 'node:url';
+import { dirname, join, resolve } from 'node:path';
+import { fileURLToPath } from 'node:url';
+import { parseVdb } from '@pmndrs/vdb/tools';
 import { convertVdbFile, type VdbConvertOptions, type VdbDense, type VdbFileLike } from './vdb-convert.ts';
-/** A plain Node `import()` (Vitest's module graph would try to resolve a file outside the repository). */
-const nodeImport = new Function('p', 'return import(p)') as (p: string) => Promise<unknown>;
+/** The OpenVDB sample (bench/assets/MANIFEST.json, `node bench/assets/fetch.ts --only vdb-smoke-sample`); `VDB_SMOKE` overrides. */
+export const SMOKE_VDB = process.env.VDB_SMOKE ?? resolve(HERE, '..', '..', 'assets', 'downloads', 'vdb-samples', 'smoke.vdb');
 ...
 export async function convertVdb(file: string, options: VdbConvertOptions = {}): Promise<VdbDense> {
-  const webvdb = process.env.WEBVDB_DIR ?? join(homedir(), 'Developer', 'WebVDB');
-  const tools = (await nodeImport(pathToFileURL(join(webvdb, 'packages', 'vdb', 'dist', 'tools', 'index.js')).href)) as { parseVdb(b: ArrayBuffer): VdbFileLike };
   const bytes = readFileSync(file);
-  const vdb = tools.parseVdb(bytes.buffer.slice(...) as ArrayBuffer);
+  const vdb = parseVdb(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer) as unknown as VdbFileLike;
 ...
-  const file = process.argv[2] ?? join(process.env.WEBVDB_DIR ?? join(homedir(), 'Developer', 'WebVDB'), 'fixtures', 'vdb-samples', 'smoke.vdb');
+  const file = process.argv[2] ?? SMOKE_VDB;
```

`bench/assets/MANIFEST.json` entry (the `fetch.ts` format; asset CC BY-SA 4.0 from openvdb.org, hosted MIT by mjurczyk/openvdb; the pin is our own `scripts/lib/vdb-samples.mjs`): id `vdb-smoke-sample`, file `{ path: 'downloads/vdb-samples/smoke.vdb', url: 'https://raw.githubusercontent.com/mjurczyk/openvdb/2173458e3b6d646deee5401ec6493079b09c091c/examples/public/assets/smoke.vdb', sha256: '09e5727dab14d1ef46532b9b731a8d2de4c1de333a97c443516fd8ae8ca8c03b', bytes: 2511715 }`, `usedBy: ['vol-vdb-smoke']`, a `licence` block like Sponza's, and a THIRD_PARTY line. (`vdb-grid.json` already records the same sha256 as `source.sha256`.)

```diff
--- a/bench/scenes/volumes/vdb-grid.test.ts
+++ b/bench/scenes/volumes/vdb-grid.test.ts
-const webvdb = process.env.WEBVDB_DIR ?? join(homedir(), 'Developer', 'WebVDB');
-const smoke = join(webvdb, 'fixtures', 'vdb-samples', 'smoke.vdb');
-const tools = join(webvdb, 'packages', 'vdb', 'dist', 'tools', 'index.js');
-const have = existsSync(smoke) && existsSync(tools);
+import { SMOKE_VDB, convertVdb } from './vdb-grid.ts';
+const have = existsSync(SMOKE_VDB);
 ...
-    const script = fileURLToPath(new URL('./vdb-grid.ts', import.meta.url)); ... execFileSync(process.execPath, [script, smoke, 'vdb-smoke-test'] ...)
+    const out = await convertVdb(SMOKE_VDB); // in process: vitest resolves the npm package, the child process and the temp files go away
+    const meta = { resolution: out.resolution, bounds: out.bounds, peakBeforeNormalisation: out.peak, source: out.source };
+    const density = out.density;
```
(make the `it` async; keep every expectation.)

```diff
--- a/bench/scenes/volumes/vdb-worker.ts
+++ b/bench/scenes/volumes/vdb-worker.ts
+import { parseVdb } from '@pmndrs/vdb/tools';
-export interface VdbWorkerRequest { bytes: ArrayBuffer; file: string; toolsUrl: string; options?: VdbConvertOptions }
+export interface VdbWorkerRequest { bytes: ArrayBuffer; file: string; options?: VdbConvertOptions }
-    const { bytes, file, toolsUrl, options } = event.data;
+    const { bytes, file, options } = event.data;
-    const tools = (await import(/* @vite-ignore */ toolsUrl)) as { parseVdb(b: ArrayBuffer): VdbFileLike };
-    const vdb = tools.parseVdb(bytes);
+    const vdb = parseVdb(bytes) as unknown as VdbFileLike;
--- a/bench/scenes/volumes/vdb-browser.ts
+++ b/bench/scenes/volumes/vdb-browser.ts
-declare const __BENCH_WEBVDB__ ...; export const WEBVDB_TOOLS_PATH ...; export function defaultWebVdbToolsUrl() ...   (delete)
-export function loadVdbDense(bytes, file, options: VdbConvertOptions & { toolsUrl?: string } = {})
+export function loadVdbDense(bytes, file, options: VdbConvertOptions = {})
-    const request: VdbWorkerRequest = { bytes, file, toolsUrl: toolsUrl ?? defaultWebVdbToolsUrl(), options: convert };
+    const request: VdbWorkerRequest = { bytes, file, options };
--- a/bench/pages/vdb-browser.ts
+++ b/bench/pages/vdb-browser.ts
-const rel = args.file ?? 'fixtures/vdb-samples/smoke.vdb';
-const response = await fetch(`${__BENCH_WEBVDB__}/${rel}`);
+const rel = args.file ?? 'downloads/vdb-samples/smoke.vdb';
+const response = await fetch(`${benchAssets}/${rel}`);   // import { benchAssets } from '../site-paths.ts' as the adapter does
-loadVdbDense(bytes, rel, { toolsUrl: defaultWebVdbToolsUrl(), downsample: ..., border: ... })
+loadVdbDense(bytes, rel, { downsample: ..., border: ... })
--- a/bench/runner/server.ts
-export function webVdbRoot() ...                                 (lines 58-67, delete)
-__BENCH_WEBVDB__: JSON.stringify(...)  (define, line 152)      (delete)
-...(webVdbRoot() ? [webVdbRoot() as string] : [])  (fs.allow, line 160)   (delete)
+optimizeDeps exclude: ['@pmndrs/bvh', '@pmndrs/vdb']
```
Check `vdb-browser`'s `expect=<sha256 of the Node .f32>` still equals (the density bytes are unchanged); the check command in CLAUDE.md:928 stays valid.

Run: `pnpm install`, `pnpm typecheck`, `pnpm test` (vdb-grid.test with the downloaded sample), `node bench/runner/run.ts --page vdb-browser --no-lock --args expect=$(shasum -a 256 bench/assets/generated/volumes/vdb-smoke.f32 | cut -d' ' -f1)`. Acceptance "passes without `WEBVDB_DIR`": unset it and the sibling checkout path (`env -u WEBVDB_DIR`), or run on the Windows machine, which has no `~/Developer/WebVDB`.

CLAUDE.md edits: delete line 917; rewrite 928 to "`vdb-worker.ts` imports `parseVdb` from `@pmndrs/vdb/tools` (a bench dependency; the `/@fs/` sibling plumbing and `__BENCH_WEBVDB__` are gone)"; in 929 drop "WebVDB's `packages/vdb/dist/tools/index.js`" for `@pmndrs/vdb/tools`; in 961 drop the `WEBVDB_DIR` sentence (the Windows machine now needs `node bench/assets/fetch.ts --only vdb-smoke-sample` and `node bench/scenes/volumes/vdb-grid.ts`, no Mac copy).

### 5.4 `convertVdbFile`: non-cubic voxels

`vdb-convert.ts` (end of `convertVdbFile`) reads `grid.transform.voxelSize[0]` and uses it for all three axes of `bounds`. Our parser supports non-uniform `ScaleMap`/`ScaleTranslateMap` (`voxelSize` is 3 numbers; rotated or sheared maps already throw `VDBUnsupportedError` in `parseVdb`: tools/vdb/transform.ts). The averaged density array does not depend on voxel size (it is index-space), only the medium-space box does:

```diff
--- a/bench/scenes/volumes/vdb-convert.ts
+++ b/bench/scenes/volumes/vdb-convert.ts
 export interface VdbDense {
-  source: { file: string; sha256: string; grid: string; voxelSize: number; activeVoxels: number };
+  /** `voxelSize` is the x size (kept for the JSON of existing assets); `voxelSizeXYZ` has all three. */
+  source: { file: string; sha256: string; grid: string; voxelSize: number; voxelSizeXYZ: [number, number, number]; activeVoxels: number };
 ...
-  const vs = grid.transform.voxelSize[0] as number;
-  const lo = [0, 1, 2].map((a) => ((min[a] as number) - 0.5 - border * down) * vs);
-  const hi = [0, 1, 2].map((a, idx) => (lo[idx] as number) + (res[idx] as number) * down * vs);
-  return { ..., source: { file, sha256, grid: grid.name, voxelSize: vs, activeVoxels: ... } };
+  const vsz = [0, 1, 2].map((a) => Math.abs(grid.transform.voxelSize[a] as number)) as [number, number, number];
+  const lo = [0, 1, 2].map((a) => ((min[a] as number) - 0.5 - border * down) * (vsz[a] as number));
+  const hi = [0, 1, 2].map((a) => (lo[a] as number) + (res[a] as number) * down * (vsz[a] as number));
+  return { ..., source: { file, sha256, grid: grid.name, voxelSize: vsz[0], voxelSizeXYZ: vsz, activeVoxels: ... } };
```

smoke.vdb is cubic (0.4761904761904745), so its `bounds`, the `.f32` bytes and the scene's hard-coded `VDB_SMOKE.half` stay identical; add a pure unit test with a synthetic `VdbFileLike` (one leaf, `voxelSize [0.5, 1, 2]`) asserting per-axis `bounds` extents `res[a] * down * vs[a]`. The translation of the map is ignored by this function (it never read it): `bounds` are centred by the scene mesh transform. Scenes that hard-code `half` (index.ts:314-316) stay cubic-only: say so in the scene comment.

---

## 6. P1.13 DXC compile of the NanoVDB media kernels (Windows)

How the page works: `bench/pages/kernel-compile.ts` compiles every variant of `bench/kernel-variants.ts` with the real device's caps, one at a time: cold = `createShaderModule` + `await createComputePipelineAsync` on text with a unique nonce (the megakernel's live literal `vec4f(l.xyz, 1.0)` in `ptMain`; the wavefront kernels' standalone `1.0`s, `set=wavefront`), warm = the same text again. `cold_ms_per_repeat` must be flat (a 10x drop on repeats 2+ means a driver cache answered). W18 (docs/internal/WINDOWS-HANDOFF.md:103-160; TASKS V1.8, still open on D3D12) gives the commands, the Mac reference (megakernel: plain 41.6 KB / 207 ms, vol-grid 46.9 / 364, vol-grid-brick 50.1 / 443, vol-grid-brick-decomp 50.7 / 451; wavefront: media shade 35.2 / 175, grid intersect 18.4-20.9 / 140-165) and the verdict rule (heaviest media megakernel under ~3 s cold: stays the default; 3-10 s: wavefront on D3D12; over 10 s or a TDR: wavefront mandatory).

Add variants (they are text-only: the module text is a pure `vdbModuleWgsl` call, no pool or device), kernel-variants.ts lines 56-71 (megakernel) and 156-161 (wavefront):

```ts
// bench/kernel-variants.ts
import { vdbModuleWgsl } from '@pmndrs/vdb';
const nano = (brick: boolean, minima: boolean) => ({
  gridSource: 'nanovdb' as const,
  nanovdb: { wgsl: vdbModuleWgsl({ slot: { group: 2, firstBinding: 16 }, types: ['float'], profile: brick ? 'majorant' : 'sample', ...(brick ? { majorant: 'brick' as const, minima } : {}), outside: 'zero', reader: 'lean' }) },
  media: [{ ...volGrid.media[0]!, grid: { ...volGrid.media[0]!.grid, gridId: 0 } }],
});
variants['vol-grid-nanovdb'] = () => mk(caps, { format: {}, layout, integrator: { volumes: { ...volGrid, ...nano(false, false) } } } as never);
variants['vol-grid-nanovdb-brick'] = () => mk(caps, { format: {}, layout, integrator: { volumes: { ...volGrid, majorant: 'brick', ...nano(true, false) } } } as never);
variants['vol-grid-nanovdb-brick-decomp'] = () => mk(caps, { format: {}, layout, integrator: { volumes: { ...volGrid, majorant: 'brick', freeFlight: 'decomposition', ...nano(true, true) } } } as never);
// wavefrontKernelVariants: the same three as 'vol-grid-nanovdb', 'vol-grid-nanovdb-brick', 'vol-grid-nanovdb-brick-decomp' (option objects, like lines 158-160)
```

These keep the existing variants byte-identical (`size-snapshot` only gains files). Module sizes (our min bytes, Float only; P1-ours "Module sizes"): lean `sample` 5236, lean `majorant` brick + minima + zero 8481 (8.3 KiB), `majorant` global + zero 6390; with Fp8: +139 B, Float + Fp8 + FpN: 9035. For comparison the vendored `sample` module is 20,176 B. Your minifier prunes unreachable declarations, so the kernels grow by less than the module (the dense `ptVolDensity` and `ptDdaInit/Next` text it replaces is subtracted); measure with `node bench/size-snapshot.ts`, do not estimate. The auto-policy threshold is `PTWF_AUTO_KERNEL_LIMIT = 50_000` (auto-policy.ts:67); the media brick megakernels are already ~50 KB and the adapter does not route media scenes through it (`!volumes` guard, adapter line ~488).

Run on the Windows machine (quiet: plugged in, card under ~55 C, no other GPU app; W18 rules), after P1.11 so the machine needs no WebVDB checkout:

1. `node bench/runner/run.ts --page kernel-compile --gpu nvidia --timeout 3600000 --args prefix=plain,vol-grid repeat=5` (adds `vol-grid-nanovdb*` next to `vol-grid`, `vol-grid-brick`, `vol-grid-brick-decomp` and the `plain` anchor, same device and run).
2. `node bench/runner/run.ts --page kernel-compile --gpu nvidia --timeout 3600000 --args set=wavefront prefix=wf-plain,wf-vol-grid repeat=5`.
3. Cache check per W18 step 3 (`notes.table.cold_ms_per_repeat` flat, warm far below cold).
4. Runtime: `node bench/assets/fetch.ts --only vdb-smoke-sample && node bench/scenes/volumes/vdb-grid.ts && node bench/scenes/volumes/vdb-nanovdb-bake.ts && node bench/scenes/volumes/cloud-grid.ts`, then `node bench/runner/run.ts --page wf-p5-check --gpu nvidia --timeout 1800000 --args cases=vol-vdb-smoke-nanovdb,vol-vdb-smoke-nanovdb-brick,vol-grid-cloud-nanovdb-residual variants=plain,inline spp=64 timing=1 rounds=5 tol=7e-5`. W18 step 4 used to skip `vol-vdb-*` (they needed Mac-derived files); with P1.11 the machine builds them itself. If a case's megakernel/wavefront ratio is more than ~1.5x the Mac's, W18's dawn.node `--dawn vulkan` vs `--dawn d3d12` method applies, and `dump_shaders` for `vec2u` loop counters: the new loops are literal-bounded (`for (i < 4u)` in `vdbMajorantNext`, the existing 4096 caps around it), but the check is what proves it on DXC.
5. Optional: `--gpu intel`, `repeat=3`.

Judge "within its W18 class": per kernel, cold median and bytes next to the corresponding dense variant on the same run (ratio, not absolute: W18's own rule), and the three-way verdict above for the heaviest nanovdb megakernel. Record in TASKS (P1.13 and V1.8 rows): device, driver, Chrome version, load/temperature, the table (variant, bytes, cold min/median/max, warm), the step 4 ratios, one-line verdict; any new Windows trap goes into CLAUDE.md with the `Windows:` prefix.

---

## 7. Optional path B (P1.12), consumption note

Once `vdbBrickAtlas(image, { resolution })` is in `@pmndrs/vdb/tools`, `createVolumeAtlasTextures` (megakernel.ts:235-244) can take its `BrickAtlas` instead of `buildBrickAtlas(grid.resolution, grid.density)` (same fields: `resolution, cells, bricks, dims, data, indirection, occupied`), with `volumeGrid.density` no longer needed on the host when the grid arrives as `.nvdb`. The `volumes.gridLayout: 'atlas'` kernels and WGSL (`ptVolInd`, binding 21) stay as they are; the check is the existing one (atlas texels and indirection equal `buildBrickAtlas` on vdb-smoke and cloud256, then the V3.2 image comparison).
