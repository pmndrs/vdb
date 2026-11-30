/**
 * The `majorant` profile's API layer (P1.3, P1.4; docs/dev/design/K1-core.md §3.2, §5): a piecewise-constant
 * bound of the sampled field along an index-space ray, for delta and ratio tracking.
 *
 * ```wgsl
 * var it = vdbMajorantInit(g, oIdx, dIdx, tMin, tMax);   // index-space ray, d unnormalized, t the caller's
 * loop { let s = vdbMajorantNext(&it); if s.y <= s.x { break; } } // s.z bounds every sample on [s.x, s.y)
 * ```
 *
 * Segments are contiguous, never of zero length, and cover the walk's box: the brick grid's cells
 * (`'brick'`), else the sampler's support box (`[min - 1, max + 1]` trilinear, `[min - 0.5, max + 0.5]`
 * nearest). Outside it the field is 0 with `outside: 'zero'` (with `'background'` it is the tree's
 * background, which the walk does not cover: use a fog grid with background 0).
 *
 * - `'brick'`: the pathtracer's DDA (`ptDdaInit` / `ptDdaNext`) over the brick cells in cell space
 *   `(p - origin) / B`; a grid without a brick range (or a 0.1 pool's range, which has no "VDBM" header)
 *   walks as `'global'`.
 * - `'global'`: one segment with the record's `valueMax` (`vdbMajorantGlobal(g)`, the scalar a VSPG or
 *   emission estimator needs).
 * - `'nodeMax'` (needs the march layer): the vendored HDDA at leaf size 8 widening over tiles; a cell's
 *   bound is the max of `vdbNodeMax` over the 2x2x2 block of cells from its corner (the 8-leaf support of
 *   a trilinear sample). Stats bound ACTIVE values: inactive leaf voxels must be <= their leaf's max (fog).
 *
 * With `outside: 'zero'` a bound below 0 becomes 0 (a tap outside the bbox reads 0). With `minima`,
 * `vdbMajorantMinimum(&it)` is the lower bound of the segment the last `vdbMajorantNext` returned: the
 * brick minimum when the range carries minima, else 0 (a minorant of a non-negative field).
 *
 * CPU twin: `tools` `vdbMajorantWalk`. Axis-parallel rays: a direction component below 1e-20 in
 * magnitude never divides (WGSL may assume no infinities; CLAUDE.md Traps).
 *
 * Opt-in helpers (EX1f-b, {@link majorantHelpersWgsl}): `vdbMajorantInitWorld`, `vdbMajorantInitGlobal`,
 * `vdbDeltaTrack`, `vdbRatioTrack`. With a tracker the iterator also keeps the ray (`o`, `d`), so a
 * tracker takes only the iterator and an accessor.
 */
import type { ApiOptions } from "./api.js";

/** The `majorant` module option: which walk the profile compiles. */
export type VDBMajorantMode = "brick" | "global" | "nodeMax";

/** `vdb_maj_clip`: slab test with the axis-parallel guard. */
const CLIP = `fn vdb_maj_clip(lo: vec3f, hi: vec3f, o: vec3f, d: vec3f, t0: f32, t1: f32) -> vec2f {
    var t = vec2f(t0, t1);
    for (var k = 0; k < 3; k++) {
        if abs(d[k]) < 1e-20 {
            if o[k] < lo[k] || o[k] >= hi[k] {
                return vec2f(t0, t0);
            }
        } else {
            let p = (lo[k] - o[k]) / d[k];
            let q = (hi[k] - o[k]) / d[k];
            t = vec2f(max(t.x, min(p, q)), min(t.y, max(p, q)));
        }
    }
    return t;
}`;

/** Whether a tracking helper is listed: the iterator then keeps the index-space ray. */
function tracks(o: ApiOptions): boolean {
  return o.helpers.includes("deltaTrack") || o.helpers.includes("ratioTrack");
}

/** The record's global bound and the sampler's support clip, as WGSL expressions of `g`, `o`, `d`, `tMin`, `tMax`. */
function globalParts(o: ApiOptions): { vmax: string; support: string } {
  const pad = o.sampler === "nearest" ? "0.5" : "1.0";
  return {
    vmax: o.outside === "zero" ? "max(bitcast<f32>(vdb_rec(g, VDB_REC_VALUE_MAX)), 0.0)" : "bitcast<f32>(vdb_rec(g, VDB_REC_VALUE_MAX))",
    support: `vdb_maj_clip(vec3f(vdbIndexMin(g)) - vec3f(${pad}), vec3f(vdbIndexMax(g)) + vec3f(${pad}), o, d, tMin, tMax)`,
  };
}

/** The majorant layer for the normalized options (`o.majorant`, `o.minima`, `o.sampler`, `o.outside`). */
export function majorantWgsl(o: ApiOptions): string {
  const zero = o.outside === "zero";
  const { vmax, support } = globalParts(o);
  // EX1f-b: with a tracker the brick / global iterator keeps the ray (the nodeMax one always has it).
  const ray = tracks(o) ? "\n    o: vec3f,\n    d: vec3f," : "";
  const setRay = tracks(o) ? "\n    it.o = o;\n    it.d = d;" : "";
  const parts = [
    CLIP,
    `fn vdbMajorantGlobal(g: u32) -> f32 {
    if !vdb_live(g) {
        return 0.0;
    }
    return ${vmax};
}`,
  ];
  const lo = o.minima ? "\n    lo: f32," : "";

  if (o.majorant === "nodeMax") {
    parts.push(
      `struct VdbMajorantIter {
    t: f32,
    te: f32,
    o: vec3f,
    d: vec3f,
    h: VdbHdda,
    acc: VdbAccessor,${lo}
}`,
      `fn vdb_maj_bound(acc: ptr<function, VdbAccessor>, ijk: vec3i, dim: u32) -> f32 {
    var m = vdbNodeMax(acc, ijk, dim);
    for (var k = 1u; k < 8u; k++) {
        m = max(m, vdbNodeMax(acc, ijk + vec3i(vec3u(k & 1u, (k >> 1u) & 1u, k >> 2u)) * i32(dim), dim));
    }
    return ${zero ? "max(m, 0.0)" : "m"};
}`,
      `fn vdbMajorantInit(g: u32, o: vec3f, d: vec3f, tMin: f32, tMax: f32) -> VdbMajorantIter {
    var it: VdbMajorantIter;
    it.t = tMin;
    it.te = tMin;
    if !vdb_live(g) {
        return it;
    }
    let c = ${support};
    if c.x < c.y {
        it.t = c.x;
        it.te = c.y;
        it.o = o;
        it.d = d;
        var a = vdbAccessorInit(g);
        var h: VdbHdda;
        vdbHddaInit(&h, o, c.x, d, c.y, max(vdbGetDim(&a, vec3i(floor(o + d * c.x))), 8u));
        it.h = h;
        it.acc = a;
    }
    return it;
}`,
      `fn vdbMajorantNext(it: ptr<function, VdbMajorantIter>) -> vec3f {
    var h = (*it).h;
    var a = (*it).acc;
    var s = vec3f((*it).t, (*it).t, 0.0);
    for (var i = 0u; i < 16u; i++) {
        let t0 = (*it).t;
        if !(t0 < (*it).te) {
            break;
        }
        var u = 0u;
        loop {
            let w = max(vdbGetDim(&a, h.voxel), 8u);
            if w == u32(h.dim) || u >= 2u {
                break;
            }
            vdbHddaUpdate(&h, (*it).o, (*it).d, w);
            u++;
        }
        var t1 = min(min(min(h.next.x, h.next.y), min(h.next.z, h.tmax)), (*it).te);
        let v = h.voxel;
        let dim = u32(h.dim);
        if !vdbHddaStep(&h) {
            t1 = (*it).te;
        }
        if t1 > t0 {
            (*it).t = t1;
            s = vec3f(t0, t1, vdb_maj_bound(&a, v, dim));
            break;
        }
    }
    (*it).h = h;
    (*it).acc = a;${o.minima ? "\n    (*it).lo = 0.0;" : ""}
    return s;
}`,
    );
  } else {
    const brick = o.majorant === "brick";
    const fields = brick
      ? `
    mode: u32,
    cell: vec3i,
    n: vec3i,
    sgn: vec3i,
    tn: vec3f,
    dt: vec3f,
    base: u32,${o.minima ? "\n    mn: u32," : ""}`
      : "";
    parts.push(`struct VdbMajorantIter {
    t: f32,
    te: f32,
    vmax: f32,${fields}${ray}${lo}
}`);
    const brickInit = brick
      ? `
    let f = vdb_rec(g, VDB_REC_FLAGS);
    let mb = vdb_rec(g, VDB_REC_MAJORANT_OFFSET) >> 2u;
    if (f & VDB_REC_FLAG_HAS_BRICK_MAJORANT) != 0u && vdb_load(mb + VDB_MAJ_MAGIC) == VDB_MAJORANT_MAGIC {
        let s = 1.0 / f32(1u << ((f >> VDB_REC_BRICK_LOG2_SHIFT) & VDB_REC_BYTE_FIELD_MASK));
        let n = bitcast<vec3i>(vec3u(vdb_rec(g, VDB_REC_MAJORANT_DIMS), vdb_rec(g, VDB_REC_MAJORANT_DIMS + 1u), vdb_rec(g, VDB_REC_MAJORANT_DIMS + 2u)));
        let u = (o - vec3f(bitcast<vec3i>(vec3u(vdb_load(mb + VDB_MAJ_ORIGIN), vdb_load(mb + VDB_MAJ_ORIGIN + 1u), vdb_load(mb + VDB_MAJ_ORIGIN + 2u))))) * s;
        let du = d * s;
        let c = vdb_maj_clip(vec3f(0.0), vec3f(n), u, du, tMin, tMax);
        if c.x < c.y {
            let par = abs(du) < vec3f(1e-20);
            let q = select(du, vec3f(1.0), par);
            it.mode = 2u;
            it.t = c.x;
            it.te = c.y;
            it.n = n;
            it.cell = clamp(vec3i(floor(u + du * c.x)), vec3i(0), n - vec3i(1));
            it.sgn = select(vec3i(-1), vec3i(1), du > vec3f(0.0));
            it.tn = select((vec3f(it.cell + max(it.sgn, vec3i(0))) - u) / q, vec3f(1e30), par);
            it.dt = select(abs(1.0 / q), vec3f(1e30), par);
            it.base = mb + VDB_MAJORANT_HEADER_WORDS;${
              o.minima
                ? `
            if (vdb_load(mb + VDB_MAJ_FLAGS) & VDB_MAJ_FLAG_MINIMA) != 0u {
                it.mn = it.base + u32(n.x * n.y * n.z);
            }`
                : ""
            }
        }
        return it;
    }`
      : "";
    parts.push(`fn vdbMajorantInit(g: u32, o: vec3f, d: vec3f, tMin: f32, tMax: f32) -> VdbMajorantIter {
    var it: VdbMajorantIter;
    it.t = tMin;
    it.te = tMin;
    if !vdb_live(g) {
        return it;
    }
    it.vmax = ${vmax};${setRay}${brickInit}
    let c = ${support};${brick ? "\n    it.mode = 1u;" : ""}
    it.t = c.x;
    it.te = c.y;
    return it;
}`);
    const global = `(*it).t = (*it).te;${o.minima ? "\n        (*it).lo = 0.0;" : ""}
        return vec3f(t0, (*it).te, (*it).vmax);`;
    parts.push(
      brick
        ? `fn vdbMajorantNext(it: ptr<function, VdbMajorantIter>) -> vec3f {
    for (var i = 0u; i < 4u; i++) {
        let t0 = (*it).t;
        if !(t0 < (*it).te) {
            break;
        }
        if (*it).mode == 1u {
            ${global.replace(/\n {8}/g, "\n            ")}
        }
        let tn = (*it).tn;
        var k = 0;
        if tn.y < tn[k] {
            k = 1;
        }
        if tn.z < tn[k] {
            k = 2;
        }
        let t1 = min(tn[k], (*it).te);
        let c = (*it).cell;
        let n = (*it).n;
        let w = u32(c.x + n.x * (c.y + n.y * c.z));
        (*it).cell[k] = c[k] + (*it).sgn[k];
        (*it).tn[k] = tn[k] + (*it).dt[k];
        if (*it).cell[k] < 0 || (*it).cell[k] >= n[k] {
            (*it).te = t1;
        }
        if t1 > t0 {
            (*it).t = t1;${
              o.minima
                ? `
            (*it).lo = 0.0;
            if (*it).mn != 0u {
                (*it).lo = bitcast<f32>(vdb_load((*it).mn + w));
            }`
                : ""
            }
            return vec3f(t0, t1, bitcast<f32>(vdb_load((*it).base + w)));
        }
    }
    return vec3f((*it).t, (*it).t, 0.0);
}`
        : `fn vdbMajorantNext(it: ptr<function, VdbMajorantIter>) -> vec3f {
    let t0 = (*it).t;
    if !(t0 < (*it).te) {
        return vec3f(t0, t0, 0.0);
    }
    ${global.replace(/\n {8}/g, "\n    ")}
}`,
    );
  }
  if (o.minima) {
    parts.push(`fn vdbMajorantMinimum(it: ptr<function, VdbMajorantIter>) -> f32 {
    return (*it).lo;
}`);
  }
  return parts.join("\n");
}

/**
 * The `majorant` profile's opt-in helpers (EX1f-b), emitted after the layer in this order. None is emitted unless
 * listed, so a module without them keeps its bytes.
 *
 * - `'majorantWorld'`: `vdbMajorantInitWorld(g, o, d, tMin, tMax)`, `vdbMajorantInit` for a world-space ray (the
 *   record's world-to-index affine; `d` is not renormalized, so `t` stays the caller's world parameter).
 * - `'majorantGlobal'` (`'brick'` and `'global'`): `vdbMajorantInitGlobal(g, o, d, tMin, tMax)`, the one-segment walk
 *   on the grid's global bound whatever brick bounds it has: bricks or the global bound picked per ray at run time
 *   in one module.
 * - `'deltaTrack'`: `vdbDeltaTrack(it, acc, sigma, maxLookups) -> VdbCollision`, delta (Woodcock) tracking over the
 *   rest of the walk: the next real collision of the medium with extinction `sigma * vdbSample`.
 * - `'ratioTrack'`: `vdbRatioTrack(it, acc, sigma, cutoff, maxLookups) -> VdbTransmittance`, ratio tracking over the
 *   rest of the walk: an unbiased transmittance per channel for the extinctions `sigma.rgb * vdbSample`, with the
 *   majorant of the largest channel; below `cutoff` (its largest channel) the estimate plays Russian roulette: it
 *   survives with probability `w / cutoff` and is scaled so that its largest channel is exactly `cutoff` (assigned,
 *   not multiplied: a product one ulp under `cutoff` would play again at the next collision on some GPUs only).
 *
 * The trackers draw uniform numbers in [0, 1) from the host's function `o.random` (the module option `random`: the
 * name of a `fn name() -> f32` the host declares in the same shader), in this order: per tentative collision one for
 * the distance, then (delta) one for the accept test, or (ratio) one when the roulette plays. CPU twins: `tools`
 * `vdbDeltaTrack` / `vdbRatioTrack` (same draws, f32 in this evaluation order).
 */
export function majorantHelpersWgsl(o: ApiOptions): string[] {
  const out: string[] = [];
  const has = (h: ApiOptions["helpers"][number]): boolean => o.helpers.includes(h);
  if (has("majorantWorld")) {
    out.push(`fn vdbMajorantInitWorld(g: u32, o: vec3f, d: vec3f, tMin: f32, tMax: f32) -> VdbMajorantIter {
    return vdbMajorantInit(g, vdbWorldToIndex(g, o), vdbWorldToIndexDir(g, d), tMin, tMax);
}`);
  }
  if (has("majorantGlobal")) {
    const { vmax, support } = globalParts(o);
    out.push(
      o.majorant === "brick"
        ? `fn vdbMajorantInitGlobal(g: u32, o: vec3f, d: vec3f, tMin: f32, tMax: f32) -> VdbMajorantIter {
    var it: VdbMajorantIter;
    it.t = tMin;
    it.te = tMin;
    if !vdb_live(g) {
        return it;
    }
    it.vmax = ${vmax};${tracks(o) ? "\n    it.o = o;\n    it.d = d;" : ""}
    let c = ${support};
    it.mode = 1u;
    it.t = c.x;
    it.te = c.y;
    return it;
}`
        : `fn vdbMajorantInitGlobal(g: u32, o: vec3f, d: vec3f, tMin: f32, tMax: f32) -> VdbMajorantIter {
    return vdbMajorantInit(g, o, d, tMin, tMax);
}`,
    );
  }
  const rand = `${o.random ?? "vdbRandomMissing"}()`;
  if (has("deltaTrack")) {
    out.push(
      `struct VdbCollision {
    t: f32,
    density: f32,
    hit: bool,
    truncated: bool,
    steps: u32,
    lookups: u32,
}`,
      `fn vdbDeltaTrack(it: ptr<function, VdbMajorantIter>, acc: ptr<function, VdbAccessor>, sigma: f32, maxLookups: u32) -> VdbCollision {
    var r = VdbCollision((*it).t, 0.0, false, false, 0u, 0u);
    let o = (*it).o;
    let d = (*it).d;
    loop {
        let s = vdbMajorantNext(it);
        if s.y <= s.x {
            break;
        }
        r.steps += 1u;
        r.t = s.y;
        let m = s.z * sigma;
        if m <= 0.0 {
            continue;
        }
        var t = s.x;
        loop {
            t -= log(1.0 - ${rand}) / m;
            if t >= s.y {
                break;
            }
            if r.lookups >= maxLookups {
                r.t = t;
                r.truncated = true;
                return r;
            }
            r.lookups += 1u;
            let v = vdbSample(acc, o + d * t);
            if ${rand} * m < v * sigma {
                r.t = t;
                r.density = v;
                r.hit = true;
                return r;
            }
        }
    }
    return r;
}`,
    );
  }
  if (has("ratioTrack")) {
    out.push(
      `struct VdbTransmittance {
    value: vec3f,
    truncated: bool,
    steps: u32,
    lookups: u32,
}`,
      `fn vdbRatioTrack(it: ptr<function, VdbMajorantIter>, acc: ptr<function, VdbAccessor>, sigma: vec3f, cutoff: f32, maxLookups: u32) -> VdbTransmittance {
    var r = VdbTransmittance(vec3f(1.0), false, 0u, 0u);
    let o = (*it).o;
    let d = (*it).d;
    let top = max(sigma.x, max(sigma.y, sigma.z));
    loop {
        let s = vdbMajorantNext(it);
        if s.y <= s.x {
            break;
        }
        r.steps += 1u;
        let m = s.z * top;
        if m <= 0.0 {
            continue;
        }
        var t = s.x;
        loop {
            t -= log(1.0 - ${rand}) / m;
            if t >= s.y {
                break;
            }
            if r.lookups >= maxLookups {
                r.truncated = true;
                return r;
            }
            r.lookups += 1u;
            let v = vdbSample(acc, o + d * t);
            r.value *= vec3f(1.0) - sigma * (v / m);
            let w = max(r.value.x, max(r.value.y, r.value.z));
            if w < cutoff || w <= 0.0 {
                if ${rand} * cutoff >= w {
                    r.value = vec3f(0.0);
                    return r;
                }
                r.value = select(r.value * (cutoff / w), vec3f(cutoff), r.value >= vec3f(w));
            }
        }
    }
    return r;
}`,
    );
  }
  return out;
}
