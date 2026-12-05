/**
 * WGSL module generator (docs/dev/design/K1-core.md §3, task K1.4a).
 *
 * Roots for the profile and options (the vendored names the API layer uses)
 * -> closure over the declaration table extracted from the unmodified vendored
 * `pnanovdb.wgsl` -> generation transforms -> `pnanovdb_`→`vdb_` rename ->
 * append the API layer -> prepend one SPDX line.
 *
 * Generation transforms (each one is a row in vendor/VENDOR.md, "Generation
 * transforms"; none edits the vendored file):
 *   1. `pnanovdb_buf_read_uint32` reads through `vdb_load`, the module's single
 *      buffer access site (§2).
 *   2. The 27-row `pnanovdb_grid_type_constants` array becomes
 *      `fn vdb_gtc(grid_type)` returning only the compiled types' rows; its
 *      `[grid_type]` call sites become `vdb_gtc(grid_type)`.
 *   3. `pnanovdb_read_float_typed` keeps only the compiled types' branches, so
 *      the other decoders drop out of the closure.
 *   4. Declarations unreachable from the profile's roots are not emitted (the
 *      `pnanovdb_sample_trilinear_{float,fp8,fpn}` wrappers among them).
 *   5. Every `pnanovdb_` / `PNANOVDB_` becomes `vdb_` / `VDB_`.
 *   6. Comments are dropped (done at extraction).
 *   7. `pnanovdb_leaf_get_stat_float` keeps only the compiled types' branch
 *      (the Fp leaf-stats decode, K1.4b), so a Float-only module has no
 *      uint16 decoder.
 *   8. Half min/max stats (K7.H): without `half`, calls to
 *      `pnanovdb_read_minmax_float` / `pnanovdb_leaf_get_minmax_float` are
 *      rewritten to the plain readers they wrap (so modules without `half` are
 *      byte-identical to those generated before Half existed); with `half`,
 *      the two keep only the compiled types' branch.
 *
 * Output is deterministic: the same options give the same bytes, and `types`
 * is a set (order and duplicates do not matter).
 */

import { VDBError } from "../errors.js";
import { VDB_GPU_LAYOUT_VERSION, vdbPoolLayoutWgsl } from "../pool/layout.js";
import { VDB_GRID_TYPE_IDS, VDB_GRID_TYPE_NAMES, type VDBGridTypeName, type VDBSlot } from "../types.js";
import { apiPublicFunctions, apiWgsl, hasMarch, pruneApiWgsl, type ApiOptions } from "./api.js";
import type { VDBMajorantMode } from "./majorant.js";
import { WGSL_KEYWORDS, WGSL_RESERVED_WORDS } from "./reserved.js";
import { PNANOVDB_CHUNKS, type PnanovdbChunk } from "./pnanovdb.chunks.generated.js";
import type { VDBModuleHelper, VDBModuleOptions, VDBModulePoolLike, VDBModuleProfile, VDBModuleTypeCheck } from "./types.js";

/** First line of every generated module (§3.3). */
export const VDB_MODULE_BANNER =
  "// SPDX-License-Identifier: Apache-2.0 AND MIT. Derived from PNanoVDB.h (OpenVDB) via emcfarlane/webgpu-nanovdb; see NOTICE.";

/** Name of the storage binding `slot` mode declares. */
export const VDB_POOL_BINDING_NAME = "vdbPool";

/** Profiles in inclusion order (`majorant`, P1.3, takes the march layer only with `majorant: 'nodeMax'`). */
const PROFILES: readonly VDBModuleProfile[] = ["read", "sample", "march", "majorant"];
const MAJORANT_MODES: readonly VDBMajorantMode[] = ["brick", "global", "nodeMax"];

/** `GPUShaderStage.FRAGMENT | GPUShaderStage.COMPUTE` (0x2 | 0x4); the global does not exist in Node. */
const SHADER_STAGE_FRAGMENT_COMPUTE = 0x2 | 0x4;

/** Opt-in helpers in canonical order, with the lowest profile rank each needs. */
const HELPERS: Readonly<Record<VDBModuleHelper, { readonly rank: number }>> = {
  cellBoundTrilinear: { rank: 2 },
  hddaCellEnd: { rank: 2 },
  levelSet: { rank: 2 },
  nodeAverage: { rank: 2 },
  rayClipSupport: { rank: 1 },
  fastTrilinear: { rank: 1 },
  // EX1f-b, the majorant profile's helpers (appended: the canonical order of the older ones is unchanged).
  majorantWorld: { rank: 3 },
  majorantGlobal: { rank: 3 },
  deltaTrack: { rank: 3 },
  ratioTrack: { rank: 3 },
  // P1.16, the lean reader's unchecked init (appended).
  accessorUnchecked: { rank: 0 },
  // K4.22a-c2, the leaf address of a voxel (appended).
  leafAddress: { rank: 0 },
};
/** Helpers that never touch the vendored accessor (the lean reader takes them). */
const LEAN_HELPERS: readonly VDBModuleHelper[] = ["rayClipSupport", "majorantWorld", "majorantGlobal", "deltaTrack", "ratioTrack", "accessorUnchecked"];
const LEAN_CACHES = ["leaf", "lower", "lowerLeaf"] as const;
const TRACK_HELPERS: readonly VDBModuleHelper[] = ["deltaTrack", "ratioTrack"];
const WGSL_IDENTIFIER = /^[A-Za-z_][A-Za-z0-9_]*$/;
const HELPER_NAMES = Object.keys(HELPERS) as VDBModuleHelper[];

const IDENTIFIER = /[A-Za-z_][A-Za-z0-9_]*/g;
const BUFFER_EXPRESSION = /^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$/;

type Binding = { readonly kind: "slot"; readonly slot: VDBSlot } | { readonly kind: "buffer"; readonly expression: string };

interface NormalizedOptions extends ApiOptions {
  readonly profile: VDBModuleProfile;
  readonly profileRank: number;
  readonly binding: Binding;
  /** P1.16: the public functions to keep (sorted), or null for all. */
  readonly keep: readonly string[] | null;
}

function bad(message: string): VDBError {
  return new VDBError("VDB_BAD_OPTION", message);
}

function checkSlot(slot: unknown, where: string): VDBSlot {
  const s = slot as Partial<VDBSlot> | null | undefined;
  if (
    s === null ||
    typeof s !== "object" ||
    !Number.isInteger(s.group) ||
    !Number.isInteger(s.firstBinding) ||
    (s.group as number) < 0 ||
    (s.firstBinding as number) < 0
  ) {
    throw bad(`${where}: slot must be { group, firstBinding } with non-negative integers, got ${JSON.stringify(slot)}.`);
  }
  return { group: s.group as number, firstBinding: s.firstBinding as number };
}

/** The old bvh-style positional slot (`{ group, firstBinding }` at the top level of the module options) would be silently misread. */
function rejectPositionalSlot(where: string, options: object): void {
  if ("group" in options || "firstBinding" in options) {
    throw bad(`${where}: got 'group' or 'firstBinding' at the top level. Pass { slot: { group, firstBinding } }.`);
  }
}

function normalizeHelpers(
  helpers: unknown,
  profile: VDBModuleProfile,
  profileRank: number,
  majorant: VDBMajorantMode,
  reader: "vendored" | "lean",
  cache: "leaf" | "lower" | "lowerLeaf",
  where: string,
): VDBModuleHelper[] {
  if (helpers === undefined) return [];
  if (helpers === null || typeof helpers === "string" || typeof (helpers as Iterable<unknown>)[Symbol.iterator] !== "function") {
    throw bad(`${where}: helpers must be an array or set of helper names (${HELPER_NAMES.join(", ")}), got ${JSON.stringify(helpers)}.`);
  }
  const seen = new Set<string>();
  for (const h of helpers as Iterable<unknown>) {
    if (typeof h !== "string" || !(HELPER_NAMES as readonly string[]).includes(h)) {
      throw bad(`${where}: unknown helper ${JSON.stringify(h)}; use ${HELPER_NAMES.join(", ")}.`);
    }
    const need = HELPERS[h as VDBModuleHelper].rank;
    if (profileRank < need || (need === 2 && !hasMarch(profileRank, { majorant }))) {
      const also = profileRank === 3 ? " (profile 'majorant' has the march layer only with majorant: 'nodeMax')" : "";
      throw bad(`${where}: helper '${h}' needs profile '${PROFILES[need]}' or above, got '${profile}'${also}.`);
    }
    if (reader === "lean" && h === "fastTrilinear") {
      // P1.16: with a lower-node cache the lean vdbSample is the fast sampler; vdbSampleFast is its other name.
      if (cache === "leaf") {
        throw bad(`${where}: helper 'fastTrilinear' with reader 'lean' needs cache: 'lower' or 'lowerLeaf' (the lean vdbSample then reads every tap as one lower-node lookup).`);
      }
    } else if (reader === "lean" && !LEAN_HELPERS.includes(h as VDBModuleHelper)) {
      throw bad(`${where}: helper '${h}' reads the vendored accessor; reader 'lean' takes only ${LEAN_HELPERS.map((n) => `'${n}'`).join(", ")} (and 'fastTrilinear' with cache 'lower' / 'lowerLeaf').`);
    }
    if (reader !== "lean" && h === "accessorUnchecked") {
      throw bad(`${where}: helper 'accessorUnchecked' needs reader: 'lean'.`);
    }
    if (h === "majorantGlobal" && majorant === "nodeMax") {
      throw bad(`${where}: helper 'majorantGlobal' needs majorant 'brick' or 'global' (the 'nodeMax' iterator has no one-segment mode).`);
    }
    seen.add(h);
  }
  return HELPER_NAMES.filter((h) => seen.has(h));
}

function normalizeTypes(types: unknown, where: string): VDBGridTypeName[] {
  if (types === undefined || types === null || typeof types === "string" || typeof (types as Iterable<unknown>)[Symbol.iterator] !== "function") {
    throw bad(`${where}: types must be an array or set of grid type names (${VDB_GRID_TYPE_NAMES.join(", ")}), e.g. [...pool.types].`);
  }
  const seen = new Set<string>();
  for (const t of types as Iterable<unknown>) {
    if (typeof t !== "string" || !(VDB_GRID_TYPE_NAMES as readonly string[]).includes(t)) {
      throw bad(`${where}: unknown grid type ${JSON.stringify(t)}; use ${VDB_GRID_TYPE_NAMES.join(", ")}.`);
    }
    seen.add(t);
  }
  if (seen.size === 0) {
    throw bad(`${where}: types is empty. Compile at least one grid type, e.g. ['float'], or pass [...pool.types] after adding a grid.`);
  }
  return VDB_GRID_TYPE_NAMES.filter((t) => seen.has(t));
}

function normalize(options: VDBModuleOptions, where: string): NormalizedOptions {
  if (options === null || typeof options !== "object") {
    throw bad(`${where}: expected an options object { slot | buffer, types, profile }.`);
  }
  rejectPositionalSlot(where, options);

  const hasSlot = (options as { slot?: unknown }).slot !== undefined;
  const hasBuffer = (options as { buffer?: unknown }).buffer !== undefined;
  if (hasSlot === hasBuffer) {
    throw bad(`${where}: pass exactly one of slot: { group, firstBinding } (declares the binding) or buffer: '<wgsl expression>' (reads a host-declared array<u32>).`);
  }
  let binding: Binding;
  if (hasSlot) {
    binding = { kind: "slot", slot: checkSlot(options.slot, where) };
  } else {
    const expression: unknown = options.buffer;
    if (typeof expression !== "string" || !BUFFER_EXPRESSION.test(expression)) {
      throw bad(`${where}: buffer must be a WGSL identifier or member chain such as 'vdbPool.value', got ${JSON.stringify(expression)}.`);
    }
    for (const part of expression.split(".")) {
      if (part.startsWith("__")) {
        throw bad(`${where}: buffer ${JSON.stringify(expression)} uses '${part}'; WGSL identifiers must not start with '__'. Rename the host binding.`);
      }
      if (part === "_" || WGSL_RESERVED_WORDS.has(part) || WGSL_KEYWORDS.has(part)) {
        throw bad(`${where}: buffer ${JSON.stringify(expression)} uses '${part}', which WGSL reserves. Rename the host binding (e.g. 'vdbPool.value').`);
      }
    }
    binding = { kind: "buffer", expression };
  }

  const profileRank = PROFILES.indexOf(options.profile);
  if (profileRank < 0) {
    throw bad(`${where}: profile must be one of ${PROFILES.map((p) => `'${p}'`).join(", ")}, got ${JSON.stringify(options.profile)}.`);
  }
  const isMajorant = profileRank === 3;
  if (options.majorant !== undefined && !isMajorant) {
    throw bad(`${where}: majorant applies to profile 'majorant' only, got profile '${options.profile}'.`);
  }
  if (options.minima !== undefined && !isMajorant) {
    throw bad(`${where}: minima applies to profile 'majorant' only, got profile '${options.profile}'.`);
  }
  const majorant = options.majorant ?? "brick";
  if (!MAJORANT_MODES.includes(majorant)) {
    throw bad(`${where}: majorant must be ${MAJORANT_MODES.map((m) => `'${m}'`).join(", ")}, got ${JSON.stringify(majorant)}.`);
  }
  const minima = options.minima ?? false;
  if (typeof minima !== "boolean") throw bad(`${where}: minima must be a boolean, got ${JSON.stringify(minima)}.`);
  const reader = options.reader ?? "vendored";
  if (reader !== "vendored" && reader !== "lean") {
    throw bad(`${where}: reader must be 'vendored' or 'lean', got ${JSON.stringify(reader)}.`);
  }
  if (reader === "lean" && hasMarch(profileRank, { majorant })) {
    throw bad(
      `${where}: reader 'lean' has no march layer (HDDA, node stats); use the vendored reader for profile 'march' or majorant 'nodeMax'.`,
    );
  }

  // P1.16: the lean accessor's cache.
  const cache: unknown = options.cache ?? "leaf";
  if (!(LEAN_CACHES as readonly unknown[]).includes(cache)) {
    throw bad(`${where}: cache must be ${LEAN_CACHES.map((c) => `'${c}'`).join(", ")}, got ${JSON.stringify(cache)}.`);
  }
  if (options.cache !== undefined && reader !== "lean") {
    throw bad(`${where}: cache applies to reader 'lean' only (the vendored accessor has its own leaf / lower / upper cache).`);
  }

  // EX1f-b: the trackers call the host's random function by name.
  const helperNames = normalizeHelpers(options.helpers, options.profile, profileRank, majorant, reader, cache as (typeof LEAN_CACHES)[number], where);
  const tracking = helperNames.some((h) => TRACK_HELPERS.includes(h));
  const random: unknown = options.random;
  if (random !== undefined) {
    if (!tracking) throw bad(`${where}: random applies to the helpers 'deltaTrack' and 'ratioTrack' only.`);
    if (typeof random !== "string" || !WGSL_IDENTIFIER.test(random)) {
      throw bad(`${where}: random must be the name of a WGSL function \`fn name() -> f32\` (an identifier), got ${JSON.stringify(random)}.`);
    }
    if (random.startsWith("__") || random === "_" || WGSL_RESERVED_WORDS.has(random) || WGSL_KEYWORDS.has(random)) {
      throw bad(`${where}: random '${random}' is not a name WGSL allows for a function. Rename the host's function.`);
    }
    if (/^vdb/i.test(random)) throw bad(`${where}: random '${random}' starts with 'vdb', the module's own prefix. Rename the host's function.`);
  } else if (tracking) {
    throw bad(
      `${where}: helpers 'deltaTrack' / 'ratioTrack' need random: '<name>', a function \`fn <name>() -> f32\` in your shader that returns uniform numbers in [0, 1).`,
    );
  }

  const sampler = options.sampler ?? "trilinear";
  if (sampler !== "trilinear" && sampler !== "nearest") {
    throw bad(`${where}: sampler must be 'trilinear' or 'nearest', got ${JSON.stringify(sampler)}.`);
  }
  const outside = options.outside ?? "background";
  if (outside !== "background" && outside !== "zero") {
    throw bad(`${where}: outside must be 'background' or 'zero', got ${JSON.stringify(outside)}.`);
  }
  const isActive = options.isActive ?? true;
  if (typeof isActive !== "boolean") {
    throw bad(`${where}: isActive must be a boolean, got ${JSON.stringify(isActive)}.`);
  }

  // Sample-only options do not change a `read` module; normalize them away so
  // equal modules share one cache key.
  const sampleOnly = profileRank >= 1;
  return {
    profile: options.profile,
    profileRank,
    binding,
    types: normalizeTypes(options.types, where),
    isActive,
    sampler: sampleOnly ? sampler : "trilinear",
    outside: sampleOnly ? outside : "background",
    helpers: checkHelperSampler(helperNames, sampleOnly ? sampler : "trilinear", where),
    reader,
    majorant,
    minima,
    random: (random as string | undefined) ?? null,
    cache: cache as (typeof LEAN_CACHES)[number],
    keep: normalizeKeep(options.keep, where),
  };
}

/** P1.16 `keep`: a set of function names (checked against the module's functions at build), sorted. */
function normalizeKeep(keep: unknown, where: string): string[] | null {
  if (keep === undefined) return null;
  if (keep === null || typeof keep === "string" || typeof (keep as Iterable<unknown>)[Symbol.iterator] !== "function") {
    throw bad(`${where}: keep must be an array or set of the module's function names, e.g. ['vdbAccessorInit', 'vdbSample'].`);
  }
  const seen = new Set<string>();
  for (const k of keep as Iterable<unknown>) {
    if (typeof k !== "string" || !WGSL_IDENTIFIER.test(k)) throw bad(`${where}: keep entries are function names, got ${JSON.stringify(k)}.`);
    seen.add(k);
  }
  if (seen.size === 0) throw bad(`${where}: keep is empty; list the functions the kernel calls, or leave it out.`);
  return [...seen].sort();
}

/** The API text of the options: every layer and helper, cut to `keep` when given. */
function apiText(o: NormalizedOptions, where: string): string {
  const api = apiWgsl(o.profileRank, o);
  if (o.keep === null) return api;
  const names = apiPublicFunctions(api);
  const unknown = o.keep.filter((k) => !names.includes(k));
  if (unknown.length > 0) {
    throw bad(`${where}: keep names ${unknown.map((k) => `'${k}'`).join(", ")}, which this module does not have. Its functions: ${names.join(", ")}.`);
  }
  return pruneApiWgsl(api, o.keep);
}

/** `fastTrilinear` shares one leaf between the 8 trilinear taps; `nearest` has one tap. */
function checkHelperSampler(helpers: VDBModuleHelper[], sampler: "trilinear" | "nearest", where: string): VDBModuleHelper[] {
  if (sampler === "nearest" && helpers.includes("fastTrilinear")) {
    throw bad(`${where}: helper 'fastTrilinear' needs sampler 'trilinear' (nearest reads one voxel; call vdbSample).`);
  }
  return helpers;
}

// ---------------------------------------------------------------------------
// Declaration table and transforms

const CHUNKS = new Map<string, PnanovdbChunk>(PNANOVDB_CHUNKS.map((c) => [c.name, c]));
const ORDER = new Map<string, number>(PNANOVDB_CHUNKS.map((c, i) => [c.name, i]));

function chunk(name: string): PnanovdbChunk {
  const c = CHUNKS.get(name);
  if (!c) throw new Error(`@pmndrs/vdb: vendored declaration ${name} is missing; re-run scripts/extract-wgsl-chunks.mjs`);
  return c;
}

const TYPE_TABLE = "pnanovdb_grid_type_constants";
const TYPE_TABLE_FN = "pnanovdb_gtc";
const TYPE_TABLE_CALL_SITE = /\bpnanovdb_grid_type_constants\[([^\]]+)\]/g;
/** Names the transforms introduce, resolved to the declaration they replace. */
const ALIASES = new Map<string, string>([[TYPE_TABLE_FN, TYPE_TABLE]]);

const GRID_TYPE_CONSTANT_PRE: Readonly<Record<VDBGridTypeName, string>> = {
  float: "PNANOVDB_GRID_TYPE_FLOAT",
  fp4: "PNANOVDB_GRID_TYPE_FP4",
  fp8: "PNANOVDB_GRID_TYPE_FP8",
  fp16: "PNANOVDB_GRID_TYPE_FP16",
  fpn: "PNANOVDB_GRID_TYPE_FPN",
  half: "PNANOVDB_GRID_TYPE_HALF",
};

/** Types whose leaf values are Fp codes (decoded by `pnanovdb_root_<t>_read_float`). */
const FP_TYPES: ReadonlySet<VDBGridTypeName> = new Set(["fp4", "fp8", "fp16", "fpn"]);

/** Field names of the vendored `pnanovdb_grid_type_constants_t`, in order. */
const TYPE_TABLE_FIELDS: readonly string[] = [...chunk("pnanovdb_grid_type_constants_t").text.matchAll(/^\s+(\w+)\s*:/gm)].map((m) => m[1] as string);

/** The 27 rows of the vendored type table, as argument lists. */
const TYPE_TABLE_ROWS: readonly (readonly string[])[] = (() => {
  const rows = [...chunk(TYPE_TABLE).text.matchAll(/pnanovdb_grid_type_constants_t\(([^)]*)\)/g)].map((m) =>
    (m[1] as string).split(",").map((v) => v.trim()),
  );
  if (rows.length !== 27 || rows.some((r) => r.length !== TYPE_TABLE_FIELDS.length)) {
    throw new Error(`@pmndrs/vdb: unexpected vendored grid type table shape; re-check generate.ts against vendor/pnanovdb.wgsl`);
  }
  return rows;
})();

/**
 * Generation context: the options, plus the type-table fields the emitted
 * code reads (`null` = all, used for the first closure pass).
 */
interface Context {
  readonly o: NormalizedOptions;
  readonly fields: ReadonlySet<string> | null;
}

/** Transform 1: the single buffer access. */
function bufReadOverride(): string {
  return `fn pnanovdb_buf_read_uint32(buf: pnanovdb_buf_t, byte_offset: u32) -> u32 {
    return vdb_load((buf.byte_offset >> 2u) + (byte_offset >> 2u));
}`;
}

/**
 * Transform 2: the type table cut to the compiled types. Fields no emitted code
 * reads are written as 0u, and types whose remaining rows are equal share one
 * branch (Fp4/Fp8/Fp16/FpN differ only in the unread `leaf_size`). One distinct
 * row: a constant, no branch.
 */
function typeTableOverride({ o, fields }: Context): string {
  const groups: { row: string; types: VDBGridTypeName[] }[] = [];
  for (const t of o.types) {
    const values = TYPE_TABLE_ROWS[VDB_GRID_TYPE_IDS[t]] as readonly string[];
    const row = `pnanovdb_grid_type_constants_t(${values
      .map((v, i) => (fields === null || fields.has(TYPE_TABLE_FIELDS[i] as string) ? v : "0u"))
      .join(", ")})`;
    const group = groups.find((g) => g.row === row);
    if (group) group.types.push(t);
    else groups.push({ row, types: [t] });
  }
  const lines = [`fn ${TYPE_TABLE_FN}(grid_type: u32) -> pnanovdb_grid_type_constants_t {`];
  groups.forEach((g, i) => {
    if (i === groups.length - 1) {
      lines.push(`    return ${g.row};`);
    } else {
      lines.push(`    if ${g.types.map((t) => `grid_type == ${GRID_TYPE_CONSTANT_PRE[t]}`).join(" || ")} {`);
      lines.push(`        return ${g.row};`);
      lines.push(`    }`);
    }
  });
  lines.push("}");
  return lines.join("\n");
}

/** Transform 3: typed decode limited to the compiled types. */
function readFloatTypedOverride({ o }: Context): string {
  const text = chunk("pnanovdb_read_float_typed").text;
  const signature = text.slice(0, text.indexOf("{") + 1);
  const special = o.types.filter((t) => t !== "float");
  const decode = (t: VDBGridTypeName) =>
    t === "half" ? "pnanovdb_read_half(buf, address)" : `pnanovdb_root_${t}_read_float(buf, address, ijk, level)`;
  const lines = [signature];
  // Without Float, the last other type is the fallthrough: `ok` already rejects
  // every type not compiled before a read reaches here.
  const branches = o.types.includes("float") ? special : special.slice(0, -1);
  for (const t of branches) {
    lines.push(`    if grid_type == ${GRID_TYPE_CONSTANT_PRE[t]} {`);
    lines.push(`        return ${decode(t)};`);
    lines.push(`    }`);
  }
  lines.push(o.types.includes("float") ? "    return pnanovdb_read_float(buf, address);" : `    return ${decode(special[special.length - 1] as VDBGridTypeName)};`);
  lines.push("}");
  return lines.join("\n");
}

/**
 * Transform 7: the leaf-stat dispatch limited to the compiled types. No Fp type
 * compiled: a plain f32 read (the code decoder drops out). Only Fp types: the
 * decode, unconditionally. Both: one branch over the compiled Fp types. (Half
 * leaf ave/stddev are f32, so Half counts as a plain type here; its min/max go
 * through transform 8.)
 */
function leafStatOverride({ o }: Context): string {
  const text = chunk("pnanovdb_leaf_get_stat_float").text;
  const signature = text.slice(0, text.indexOf("{") + 1);
  const fpTypes = o.types.filter((t) => FP_TYPES.has(t));
  const plainTypes = o.types.filter((t) => !FP_TYPES.has(t));
  const decode = "return pnanovdb_leaf_fp_get_stat_float(grid_type, buf, node, address, with_minimum);";
  const plain = "return pnanovdb_read_float(buf, address);";
  const lines = [signature];
  if (fpTypes.length === 0) {
    lines.push(`    ${plain}`);
  } else if (plainTypes.length === 0) {
    lines.push(`    ${decode}`);
  } else {
    lines.push(`    if ${fpTypes.map((t) => `grid_type == ${GRID_TYPE_CONSTANT_PRE[t]}`).join(" || ")} {`);
    lines.push(`        ${decode}`);
    lines.push("    }");
    lines.push(`    ${plain}`);
  }
  lines.push("}");
  return lines.join("\n");
}

/** Transform 8 (with `half`): a Half-aware min/max reader keeping only the compiled types' branch. */
function minmaxOverride(name: string, other: string): (ctx: Context) => string {
  return ({ o }) => {
    const text = chunk(name).text;
    const signature = text.slice(0, text.indexOf("{") + 1);
    const half = "return pnanovdb_read_half(buf, address);";
    const lines = [signature];
    if (o.types.length === 1) {
      lines.push(`    ${half}`);
    } else {
      lines.push(`    if grid_type == ${GRID_TYPE_CONSTANT_PRE.half} {`);
      lines.push(`        ${half}`);
      lines.push("    }");
      lines.push(`    ${other}`);
    }
    lines.push("}");
    return lines.join("\n");
  };
}

/** Transform 8 (without `half`): call sites of the Half-aware min/max readers, back to the readers they wrap. */
const MINMAX_CALL_SITE = /\bpnanovdb_read_minmax_float\(grid_type, buf, /g;
const LEAF_MINMAX_CALL_SITE = /\bpnanovdb_leaf_get_minmax_float\(grid_type, buf, node, (pnanovdb_leaf_get_m(?:in|ax)_address\(grid_type, buf, node\))\)/g;

const OVERRIDES = new Map<string, (ctx: Context) => string>([
  ["pnanovdb_buf_read_uint32", bufReadOverride],
  [TYPE_TABLE, typeTableOverride],
  ["pnanovdb_read_float_typed", readFloatTypedOverride],
  ["pnanovdb_leaf_get_stat_float", leafStatOverride],
  ["pnanovdb_read_minmax_float", minmaxOverride("pnanovdb_read_minmax_float", "return pnanovdb_read_float(buf, address);")],
  [
    "pnanovdb_leaf_get_minmax_float",
    minmaxOverride("pnanovdb_leaf_get_minmax_float", "return pnanovdb_leaf_get_stat_float(grid_type, buf, node, address, true);"),
  ],
]);

function effectiveText(c: PnanovdbChunk, ctx: Context): string {
  const override = OVERRIDES.get(c.name);
  if (override) return override(ctx);
  let text = c.text.replace(TYPE_TABLE_CALL_SITE, `${TYPE_TABLE_FN}($1)`);
  if (!ctx.o.types.includes("half")) {
    text = text
      .replace(MINMAX_CALL_SITE, "pnanovdb_read_float(buf, ")
      .replace(LEAF_MINMAX_CALL_SITE, "pnanovdb_leaf_get_stat_float(grid_type, buf, node, $1, true)");
  }
  return text;
}

function referencedChunks(text: string, self?: string): string[] {
  const out = new Set<string>();
  for (const m of text.matchAll(IDENTIFIER)) {
    const name = ALIASES.get(m[0]) ?? m[0];
    if (name !== self && CHUNKS.has(name)) out.add(name);
  }
  return [...out];
}

/** Map a final (`vdb_` / `VDB_`) name back to its vendored declaration, if it is one. */
function vendoredName(finalName: string): string | undefined {
  let name: string | undefined;
  if (finalName.startsWith("vdb_")) name = `pnanovdb_${finalName.slice(4)}`;
  else if (finalName.startsWith("VDB_")) name = `PNANOVDB_${finalName.slice(4)}`;
  if (name === undefined) return undefined;
  name = ALIASES.get(name) ?? name;
  return CHUNKS.has(name) ? name : undefined;
}

function rename(text: string): string {
  return text.replace(/\bpnanovdb_/g, "vdb_").replace(/\bPNANOVDB_/g, "VDB_");
}

/** Vendored declarations a module needs, in file order. */
function closurePass(api: string, ctx: Context): string[] {
  const roots = new Set<string>();
  for (const m of api.matchAll(IDENTIFIER)) {
    const name = vendoredName(m[0]);
    if (name) roots.add(name);
  }
  const included = new Set<string>();
  const stack = [...roots];
  while (stack.length > 0) {
    const name = stack.pop() as string;
    if (included.has(name)) continue;
    included.add(name);
    const c = chunk(name);
    for (const d of referencedChunks(effectiveText(c, ctx), name)) if (!included.has(d)) stack.push(d);
  }
  return [...included].sort((a, b) => (ORDER.get(a) as number) - (ORDER.get(b) as number));
}

/**
 * Vendored declarations a module needs, in file order, and the context to
 * emit them with. Two passes: the first (whole type-table rows) finds which
 * type-table fields the closure reads; the second emits only those, which can
 * only shrink the closure.
 */
function closure(api: string, o: NormalizedOptions): { names: string[]; ctx: Context } {
  const first = closurePass(api, { o, fields: null });
  const fields = new Set<string>();
  for (const name of first) {
    if (name === TYPE_TABLE || name === "pnanovdb_grid_type_constants_t") continue;
    for (const m of chunk(name).text.matchAll(/\.([A-Za-z_]\w*)/g)) {
      if (TYPE_TABLE_FIELDS.includes(m[1] as string)) fields.add(m[1] as string);
    }
  }
  const ctx: Context = { o, fields };
  return { names: closurePass(api, ctx), ctx };
}

const cache = new Map<string, string>();

function build(o: NormalizedOptions): string {
  const api = apiText(o, "vdbModuleWgsl");
  const access = o.binding.kind === "slot" ? VDB_POOL_BINDING_NAME : o.binding.expression;
  const load = `fn vdb_load(vdb_i: u32) -> u32 {
    return ${access}[vdb_i];
}`;
  const { names, ctx } = closure(api, o);
  const vendored = names.map((name) => rename(effectiveText(chunk(name), ctx))).join("\n");
  const body = [vendored, load, api].join("\n");
  // Layout constants come from core/pool/layout.ts (one source of truth); keep
  // only the `const` lines the body references.
  const constants = vdbPoolLayoutWgsl()
    .split("\n")
    .filter((line) => {
      const name = /^const\s+(\w+)/.exec(line)?.[1];
      return name !== undefined && new RegExp(`\\b${name}\\b`).test(body);
    });
  const head = [VDB_MODULE_BANNER];
  if (o.binding.kind === "slot") {
    head.push(`@group(${o.binding.slot.group}) @binding(${o.binding.slot.firstBinding}) var<storage, read> ${VDB_POOL_BINDING_NAME}: array<u32>;`);
  }
  return [...head, ...constants, body].join("\n") + "\n";
}

/**
 * Generate a WGSL module for the pool (docs/dev/design/K1-core.md §3.1).
 * Deterministic: the same options give the same string.
 *
 * `types` must cover every grid type the host may add to the pool, not just
 * the ones present now: a grid of a type the module wasn't generated for reads
 * as 0. Either generate for every type up front (`VDB_ALL_SCALAR_TYPES`, or
 * the host's known set) or regenerate the module and rebuild the pipeline when
 * `vdbCheckModule(pool, options)` throws `VDB_TYPE_NOT_COMPILED` after an `add`.
 *
 * @throws VDBError `VDB_BAD_OPTION` for invalid options.
 */
export function vdbModuleWgsl(options: VDBModuleOptions): string {
  const o = normalize(options, "vdbModuleWgsl");
  const key = JSON.stringify(o);
  let code = cache.get(key);
  if (code === undefined) {
    code = build(o);
    cache.set(key, code);
  }
  return code;
}

/**
 * The bind group layout entries a `slot` module declares: one read-only
 * storage buffer at `slot.firstBinding` (layout 1).
 *
 * Takes the same `VDBSlot` as `vdbModuleWgsl({ slot })` and
 * `pool.bindGroupEntry(slot)`, either bare or as `{ slot, visibility }`.
 * `visibility` defaults to `GPUShaderStage.COMPUTE | GPUShaderStage.FRAGMENT`
 * (read-only storage is legal in both stages), so render and compute hosts
 * both work without it; pass it to narrow the layout.
 *
 * @throws VDBError `VDB_BAD_OPTION` for a malformed slot.
 */
export function vdbModuleEntries(
  slotOrOptions: VDBSlot | { readonly slot: VDBSlot; readonly visibility?: GPUShaderStageFlags | undefined },
): GPUBindGroupLayoutEntry[] {
  const where = "vdbModuleEntries";
  if (slotOrOptions === null || typeof slotOrOptions !== "object") throw bad(`${where}: expected a slot { group, firstBinding } or { slot, visibility? }.`);
  let slot: VDBSlot;
  let visibility: GPUShaderStageFlags = SHADER_STAGE_FRAGMENT_COMPUTE;
  if ("slot" in slotOrOptions) {
    rejectPositionalSlot(where, slotOrOptions);
    slot = checkSlot(slotOrOptions.slot, where);
    const v = slotOrOptions.visibility;
    if (v !== undefined) {
      if (!Number.isInteger(v) || v <= 0) throw bad(`${where}: visibility must be GPUShaderStage flags (a positive integer), got ${JSON.stringify(v)}.`);
      visibility = v;
    }
  } else {
    if ("visibility" in slotOrOptions) throw bad(`${where}: pass visibility as { slot: { group, firstBinding }, visibility }.`);
    slot = checkSlot(slotOrOptions, where);
  }
  return [{ binding: slot.firstBinding, visibility, buffer: { type: "read-only-storage" } }];
}

/**
 * Check that a module generated with `options` can read every grid in `pool`.
 *
 * `options` is either the full `vdbModuleWgsl` options (validated as such) or
 * just `{ types, layoutVersion? }` for a type/layout-only check, e.g. from an
 * engine adapter that builds its module elsewhere. `layoutVersion` is the
 * layout the module targets (default: this generator's,
 * `VDB_GPU_LAYOUT_VERSION`).
 *
 * After every `pool.add`: a module must be generated for every type the host
 * may add, or regenerated and its pipeline rebuilt.
 *
 * @param pool The pool whose grids the module must read.
 * @param options The module's options, or just `{ types, layoutVersion? }`.
 *
 * @throws VDBError `VDB_LAYOUT_MISMATCH` if the pool's layout is not the one
 *   the module targets; `VDB_TYPE_NOT_COMPILED` if the pool holds a grid
 *   type the module would not decode; `VDB_BAD_OPTION` for invalid options.
 */
export function vdbCheckModule(pool: VDBModulePoolLike, options: VDBModuleOptions | VDBModuleTypeCheck): void {
  const where = "vdbCheckModule";
  let o: { readonly types: readonly VDBGridTypeName[] };
  let walk: VDBMajorantMode | null = null;
  let target = VDB_GPU_LAYOUT_VERSION;
  if (options !== null && typeof options === "object" && !("slot" in options) && !("buffer" in options) && !("profile" in options)) {
    // Type/layout-only form.
    o = { types: normalizeTypes(options.types, where) };
    const v = (options as VDBModuleTypeCheck).layoutVersion;
    if (v !== undefined) {
      if (!Number.isInteger(v) || v < 0) throw bad(`${where}: layoutVersion must be a non-negative integer, got ${JSON.stringify(v)}.`);
      target = v;
    }
  } else {
    const n = normalize(options as VDBModuleOptions, where);
    o = n;
    if (n.profileRank === 3) walk = n.majorant;
  }
  if (pool.layoutVersion !== target) {
    throw new VDBError(
      "VDB_LAYOUT_MISMATCH",
      `the pool uses layout ${pool.layoutVersion} but the module targets layout ${target}. Use one @pmndrs/vdb version for both.`,
    );
  }
  const missing = [...new Set(pool.types)].filter((t) => !o.types.includes(t));
  if (missing.length > 0) {
    throw new VDBError(
      "VDB_TYPE_NOT_COMPILED",
      `the pool holds ${missing.join(", ")} grids but the module compiles only ${o.types.join(", ")}; those grids would read 0. ` +
        `A module must be generated for every type the host may add: regenerate it with types that include ${missing.join(", ")} ` +
        `(e.g. [...pool.types], or VDB_ALL_SCALAR_TYPES to never rebuild) and rebuild the pipeline that uses it.`,
    );
  }
  // EX1f-a: a walk on the global bound needs a finite one (WGSL may assume no infinities). 'global' always walks
  // on it, 'brick' for a grid without brick bounds, 'nodeMax' for a grid without statistics.
  if (walk !== null && pool.unboundedGrids !== undefined) {
    const mode = walk;
    const open = [...pool.unboundedGrids].filter((g) => (mode === "global" ? true : mode === "brick" ? !g.hasBrickMajorant : !g.hasStats));
    if (open.length > 0) {
      const ids = open.map((g) => g.id).join(", ");
      throw new VDBError(
        "VDB_NO_STATS",
        `grid ${ids} has no min/max statistics and no valueMax, so its global bound is infinite and the '${mode}' majorant walk ` +
          `would step with it. Give it a bound: pool.setValueMax(id, vdbValueRange(image, { outside }).max) with vdbValueRange from ` +
          `@pmndrs/vdb/tools (or valueMax in pool.add)` +
          (mode === "brick" ? `, or brick bounds (pool.buildMajorant(id) / pool.setMajorant).` : `.`),
      );
    }
  }
}

/** @internal Vendored declarations (vendored names) a module with these options includes, in file order. For tests. */
export function vdbModuleDeclarations(options: VDBModuleOptions): string[] {
  const o = normalize(options, "vdbModuleDeclarations");
  return closure(apiText(o, "vdbModuleDeclarations"), o).names;
}
