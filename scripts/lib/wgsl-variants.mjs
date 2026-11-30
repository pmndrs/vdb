// The K1.4a/K1.4b generator variant matrix, a check kernel per variant, and the
// §3.5 size measure. Shared by scripts/check-wgsl-variants.mjs (browser
// compile) and packages/vdb/test/core/wgsl-generate.test.ts (static checks),
// so both cover the same variants.

import { gzipSync } from "node:zlib";

// K7.H appended ["half"] and ["float", "half"]: the ids of the older sets, and their snapshot entries, are unchanged.
export const TYPE_SETS = [["float"], ["fp4"], ["fp8"], ["fp16"], ["fpn"], ["float", "fp8", "fpn"], ["half"], ["float", "half"]];

/** The slot the check kernels use for `slot` mode, and the host binding for `buffer` mode. */
export const CHECK_SLOT = { group: 1, firstBinding: 3 };
/** What three's TSL emits for a storage node named `vdbPool` (design note §6). */
export const CHECK_BUFFER_EXPRESSION = "vdbPool.value";

/** The opt-in helpers (K1.7a) each profile can take: all of them in the matrix's helper variants. */
export const SAMPLE_HELPERS = ["rayClipSupport"];
export const MARCH_HELPERS = ["cellBoundTrilinear", "hddaCellEnd", "rayClipSupport"];
/** K3.2: the sparse volume source's module (`vdbSparseSource` with `lod: 'node-average'`). Its own variant, so the ids above keep their bytes. */
export const MARCH_FRAME_HELPERS = ["cellBoundTrilinear", "hddaCellEnd", "nodeAverage"];
/** K3.2d: vdbSampleFast, alone on `sample` and in the sparse volume source's module (its own variants, appended). */
export const FAST_HELPERS = ["fastTrilinear"];
export const MARCH_FRAME_FAST_HELPERS = [...MARCH_FRAME_HELPERS, "fastTrilinear"];
/** K3.7: `VDBLevelSetMaterial`'s module (the level-set zero-crossing finder). Its own variant, appended. */
export const MARCH_LEVEL_SET_HELPERS = ["levelSet"];

/**
 * Every generator variant that must compile: read/sample/march × type set ×
 * slot/buffer × isActive on/off, plus sample with `sampler: 'nearest'` and
 * with `outside: 'zero'`, march with `outside: 'zero'` (trilinear and
 * nearest), and sample/march with every helper they allow. Returns
 * `{ id, options }[]`.
 */
/** P1.5: the lean reader's variants per profile (appended). */
export const LEAN_EXTRAS = {
  read: [{ reader: "lean" }, { reader: "lean", isActive: false }],
  sample: [
    { reader: "lean" },
    { reader: "lean", outside: "zero" },
    { reader: "lean", outside: "zero", sampler: "nearest" },
    // P1.16: the lower-node caches, and with them the lean vdbSampleFast and the unchecked init (appended).
    { reader: "lean", outside: "zero", cache: "lower" },
    { reader: "lean", outside: "zero", cache: "lowerLeaf" },
    { reader: "lean", outside: "zero", cache: "lowerLeaf", helpers: ["fastTrilinear", "accessorUnchecked"] },
  ],
};
/** P1.16: what a tracking kernel near a size limit keeps of a lean brick module (the `keep` option). */
export const KEEP_TRACKING = ["vdbAccessorInitUnchecked", "vdbSample", "vdbMajorantInit", "vdbMajorantNext", "vdbMajorantMinimum"];
/** EX1f-b: the majorant profile's helpers (world and global inits, delta and ratio tracking); nodeMax has no global init. */
export const MAJORANT_HELPERS = ["majorantWorld", "majorantGlobal", "deltaTrack", "ratioTrack"];
export const MAJORANT_NODE_MAX_HELPERS = ["majorantWorld", "deltaTrack", "ratioTrack"];
/** The random function the check kernel declares for the trackers (the module option `random`). */
export const CHECK_RANDOM = "checkRand";
/** P1.3 / P1.4: the majorant profile's variants (a profile of its own, appended after march). */
export const MAJORANT_EXTRAS = [
  { majorant: "brick" },
  { majorant: "brick", minima: true },
  { majorant: "global" },
  { majorant: "nodeMax" },
  { majorant: "brick", minima: true, outside: "zero" },
  { majorant: "brick", minima: true, outside: "zero", reader: "lean" },
  { majorant: "global", outside: "zero", reader: "lean" },
  // EX1f-b: the profile's opt-in helpers (appended, so the ids above keep their bytes). The trackers call the
  // check kernel's own random function by name.
  { majorant: "brick", outside: "zero", helpers: MAJORANT_HELPERS, random: CHECK_RANDOM },
  { majorant: "brick", outside: "zero", reader: "lean", helpers: MAJORANT_HELPERS, random: CHECK_RANDOM },
  { majorant: "nodeMax", helpers: MAJORANT_NODE_MAX_HELPERS, random: CHECK_RANDOM },
  // P1.16: the lean brick module with the lower + leaf cache, and cut to what a tracking kernel calls (appended).
  { majorant: "brick", minima: true, outside: "zero", reader: "lean", cache: "lowerLeaf" },
  { majorant: "brick", minima: true, outside: "zero", reader: "lean", cache: "lowerLeaf", helpers: ["accessorUnchecked"], keep: KEEP_TRACKING },
];

export function variantMatrix() {
  const out = [];
  for (const profile of ["read", "sample", "march", "majorant"]) {
    for (const types of TYPE_SETS) {
      for (const mode of ["slot", "buffer"]) {
        const binding = mode === "slot" ? { slot: CHECK_SLOT } : { buffer: CHECK_BUFFER_EXPRESSION };
        const extras = profile === "majorant" ? [...MAJORANT_EXTRAS] : [{ isActive: true }, { isActive: false }];
        if (profile === "sample") extras.push({ sampler: "nearest" }, { outside: "zero" });
        if (profile === "sample" || profile === "march") extras.push({ outside: "zero", sampler: "nearest" });
        if (profile === "march") extras.push({ outside: "zero" });
        // K1.7a opt-in helpers: every helper the profile allows (appended, so the
        // ids above, and their snapshot entries, are unchanged).
        if (profile === "sample") extras.push({ helpers: SAMPLE_HELPERS });
        if (profile === "march") extras.push({ helpers: MARCH_HELPERS }, { helpers: MARCH_FRAME_HELPERS });
        if (profile === "sample") extras.push({ helpers: FAST_HELPERS });
        if (profile === "march") extras.push({ helpers: MARCH_FRAME_FAST_HELPERS });
        if (profile === "march") extras.push({ helpers: MARCH_LEVEL_SET_HELPERS });
        extras.push(...(LEAN_EXTRAS[profile] ?? []));
        for (const extra of extras) {
          const options = { ...binding, types, profile, ...extra };
          const tag = Object.entries(extra)
            .map(([k, v]) => `${k}=${Array.isArray(v) ? v.join("+") : v}`)
            .join(",");
          out.push({ id: `${profile}/${types.join("+")}/${mode}/${tag}`, options });
        }
      }
    }
  }
  return out;
}

/**
 * A complete compute shader around a generated module: the host binding for
 * `buffer` mode, an output buffer, and an entry point that calls every public
 * function of the profile so nothing is pruned before the backend compiles it.
 */
export function checkKernel(module, options) {
  const host =
    options.buffer !== undefined
      ? `struct vdbPoolStruct {
    value: array<u32>,
}
@group(${CHECK_SLOT.group}) @binding(${CHECK_SLOT.firstBinding}) var<storage, read> vdbPool: vdbPoolStruct;
`
      : "";
  // P1.16: a module cut with `keep` has only those functions; call each of them and nothing else.
  if (options.keep !== undefined) {
    const kept = new Set(options.keep);
    const lines = [
      kept.has("vdbAccessorInitUnchecked") ? "    var a = vdbAccessorInitUnchecked(g);" : "    var a = vdbAccessorInit(g);",
      "    let p = vec3f(0.5, 1.5, f32(gid.z));",
      "    let d = vec3f(0.0, 0.0, 1.0);",
      "    var s = vdbSample(&a, p);",
      "    var it = vdbMajorantInit(g, p, d, 0.0, 1.0e30);",
      "    for (var i = 0u; i < 8u; i++) {",
      "        let m = vdbMajorantNext(&it);",
      "        if m.y <= m.x {",
      "            break;",
      "        }",
      "        s += m.z * (m.y - m.x);",
      kept.has("vdbMajorantMinimum") ? "        s += vdbMajorantMinimum(&it);" : "",
      "    }",
    ].filter((l) => l !== "");
    return `${module}
${host}@group(0) @binding(0) var<storage, read_write> checkOut: array<f32>;

@compute @workgroup_size(1)
fn checkMain(@builtin(global_invocation_id) gid: vec3u) {
    let g = gid.x;
${lines.join("\n")}
    checkOut[g] = s;
}
`;
  }
  const isActive = options.isActive ?? true;
  const sample = options.profile !== "read";
  const majorant = options.profile === "majorant";
  const march = options.profile === "march" || (majorant && options.majorant === "nodeMax");
  const helpers = new Set(options.helpers ?? []);
  const helperCalls = [
    helpers.has("rayClipSupport")
      ? `    var ts = vec2f(0.0, 1.0e30);
    if vdbRayClipSupport(g, p, d, &ts) {
        s += ts.y;
    }
`
      : "",
    helpers.has("cellBoundTrilinear") ? "    s += vdbCellBoundTrilinear(&a, ijk, 8u);\n" : "",
    helpers.has("hddaCellEnd") ? "    s += vdbHddaCellEnd(&h);\n" : "",
    helpers.has("nodeAverage") ? "    s += vdbNodeAverage(&a, ijk, 8u) + vdbNodeAverage(&a, ijk, 128u);\n" : "",
    helpers.has("fastTrilinear") ? "    s += vdbSampleFast(&a, p);\n" : "",
    helpers.has("accessorUnchecked") ? "    var au = vdbAccessorInitUnchecked(g);\n    s += vdbReadValue(&au, ijk);\n" : "",
    helpers.has("majorantWorld")
      ? `    var iw = vdbMajorantInitWorld(g, vec3f(0.5, 1.5, f32(gid.z)), vec3f(0.0, 0.0, 1.0), 0.0, 1.0e30);
    s += vdbMajorantNext(&iw).z;
`
      : "",
    helpers.has("majorantGlobal")
      ? `    var ig = vdbMajorantInitGlobal(g, p, d, 0.0, 1.0e30);
    s += vdbMajorantNext(&ig).z;
`
      : "",
    helpers.has("deltaTrack")
      ? `    var id = vdbMajorantInit(g, p, d, 0.0, 1.0e30);
    let hit = vdbDeltaTrack(&id, &a, 1.0, 64u);
    s += hit.t + hit.density + f32(hit.steps + hit.lookups) + f32(hit.hit) + f32(hit.truncated);
`
      : "",
    helpers.has("ratioTrack")
      ? `    var ir = vdbMajorantInit(g, p, d, 0.0, 1.0e30);
    let through = vdbRatioTrack(&ir, &a, vec3f(1.0, 0.5, 0.25), 0.02, 64u);
    s += through.value.x + through.value.y + through.value.z + f32(through.steps + through.lookups) + f32(through.truncated);
`
      : "",
    helpers.has("levelSet")
      ? `    var tl = vec2f(0.0, 1.0e30);
    if vdbLevelSetHit(g, p, d, &tl, 1.0, 64u) {
        s += tl.x;
    }
    s += vdbLevelSetNormal(g, p, 1.0).x + vdbLevelSetGradient(&a, p, 0.5).y;
`
      : "",
  ].join("");
  return `${module}
${host}@group(0) @binding(0) var<storage, read_write> checkOut: array<f32>;
${
    options.random
      ? `
var<private> checkSeed: u32;
fn ${options.random}() -> f32 {
    checkSeed = checkSeed * 747796405u + 2891336453u;
    return f32(checkSeed >> 8u) * (1.0 / 16777216.0);
}
`
      : ""
  }
@compute @workgroup_size(1)
fn checkMain(@builtin(global_invocation_id) gid: vec3u) {
    let g = gid.x;
    var s = f32(vdbGridCount()) + f32(vdbGridType(g));
    var a = vdbAccessorInit(g);
    let ijk = vec3i(i32(gid.y), 2, 3);
    s += vdbReadValue(&a, ijk);
    s += f32(vdbIndexMin(g).x + vdbIndexMax(g).y);
${isActive ? "    if vdbIsActive(&a, ijk) {\n        s += 1.0;\n    }\n" : ""}${
    sample
      ? `    let p = vdbWorldToIndex(g, vec3f(0.5, 1.5, f32(gid.z)));
    let d = vdbWorldToIndexDir(g, vec3f(0.0, 0.0, 1.0));
    s += vdbIndexToWorld(g, p).x + vdbIndexToWorldDir(g, d).y;
    s += vdbSample(&a, p);
    var t = vec2f(0.0, 1.0e30);
    if vdbRayClip(g, p, d, &t) {
        s += t.x;
    }
`
      : ""
  }${
    march
      ? `    var h: VdbHdda;
    vdbHddaInit(&h, p, t.x, d, t.y, vdbGetDim(&a, ijk));
    for (var i = 0u; i < 8u; i++) {
        let dim = max(vdbGetDim(&a, h.voxel), 8u);
        if vdbHddaUpdate(&h, p, d, dim) {
            continue;
        }
        s += vdbNodeMax(&a, h.voxel, dim) + h.tmin;
        if !vdbHddaStep(&h) {
            break;
        }
    }
    if vdbHasStats(g) {
        s += vdbValueMax(g);
    }
`
      : ""
  }${
    majorant
      ? `    var it = vdbMajorantInit(g, p, d, 0.0, 1.0e30);
    for (var i = 0u; i < 8u; i++) {
        let m = vdbMajorantNext(&it);
        if m.y <= m.x {
            break;
        }
        s += m.z * (m.y - m.x);
${options.minima ? "        s += vdbMajorantMinimum(&it);\n" : ""}    }
    s += vdbMajorantGlobal(g);
`
      : ""
  }${helperCalls}    checkOut[g] = s;
}
`;
}

/**
 * §3.5 size measure: "min" = comments stripped, whitespace collapsed (and
 * dropped next to punctuation), no identifier mangling; "gz" = gzip -9 of min.
 */
export function minifyWgsl(code) {
  return code
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .replace(/\/\/[^\n]*/g, "")
    .replace(/\s+/g, " ")
    .replace(/ ?([{}()[\];,:=<>+\-*/%&|^!~.@]) ?/g, "$1")
    .trim();
}

export function wgslSizes(code) {
  const min = minifyWgsl(code);
  return {
    raw: Buffer.byteLength(code),
    min: Buffer.byteLength(min),
    gz: gzipSync(Buffer.from(min), { level: 9 }).length,
  };
}
