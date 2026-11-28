/**
 * The GPU brick-majorant builder (P1.15; docs/dev/design/K1-core.md §5.1 "K3.2 adds a GPU builder").
 * `VDBGridPool.buildMajorant` stages a build and `update(encoder)` records it here, into the host's encoder,
 * after the queue writes of that update (D34: the core records, the host submits).
 *
 * CPU twin: `tools` `vdbBrickMajorant` (same options, same layout through `brickMajorantLayout`). The kernel
 * writes the whole majorant range in the pool buffer: the 32-byte header (origin, flags, `"VDBM"`,
 * `encodeMajorantRange`), the upper bounds and, with minima, the lower bounds. Bounds are maxima / minima of
 * the values the reader returns, so they equal the twin's bit for bit wherever the GPU decodes a voxel as
 * `vdbReadValueF32Cpu` does (always for Float / Half; Fp8 / FpN on a GPU that does not fuse the decode's
 * multiply-add, DIVERGES V214).
 *
 * One workgroup (64 threads) per cell: the cell's `B + 1` tap rows per axis are shared out a row
 * (`B + 1` taps along x, one accessor, mostly one leaf) at a time, then reduced in workgroup memory. A
 * cell is the max (min) of every tap a trilinear sample in it reads (`vdbReadValue`: leaf voxels active
 * or not, tiles, the background), a tap outside the index bbox reading 0 with `outside: 'zero'`, plus the
 * pathtracer's two border rules with `align: 'pathtracer'`.
 *
 * One storage buffer (the pool, read-write; the generated reader in `buffer` mode reads it through the
 * same binding) and one uniform per build (`VdbMbParams`, 96 bytes). The kernel only writes the range,
 * which the pool placed apart from every image.
 */
import { VDB_MAJORANT_FLAG, VDB_MAJORANT_HEADER_BYTES, VDB_MAJORANT_MAGIC, VDB_MAJORANT_WORD } from "../pool/layout.js";
import type { VDBGridTypeName } from "../types.js";
import { vdbModuleWgsl } from "../wgsl/generate.js";

/** Threads per workgroup (one workgroup per cell). */
export const MAJORANT_BUILD_THREADS = 64;
/** Bytes of `VdbMbParams`. */
export const MAJORANT_BUILD_PARAMS_BYTES = 96;
/** Largest brick the GPU builds: `(B + 1)³` taps per cell over 64 threads (B = 64: ~4.4k taps per thread). */
export const MAJORANT_BUILD_MAX_LOG2 = 6;
/** WebGPU's default `maxComputeWorkgroupsPerDimension`. */
const DEFAULT_MAX_GROUPS = 65535;

const STAGE_COMPUTE = 0x4;

/** Flags of `VdbMbParams.flags`. */
export const MAJORANT_BUILD_FLAG = { zero: 1, pathtracer: 2, minima: 4 } as const;

/** What one build needs (the pool fills it from the grid's layout and placed range). */
export interface MajorantBuildParams {
  grid: number;
  /** Byte offset of the range in the pool buffer (32-aligned). */
  rangeOffset: number;
  brickLog2: number;
  origin: readonly [number, number, number];
  dims: readonly [number, number, number];
  bboxMin: readonly [number, number, number];
  bboxMax: readonly [number, number, number];
  /** `align: 'pathtracer'`'s resolution (else unused). */
  resolution: readonly [number, number, number];
  zero: boolean;
  pathtracer: boolean;
  minima: boolean;
}

/** The kernel's WGSL for grids of `type` (exported for tests and the WGSL patch harness). */
export function majorantBuildWgsl(type: VDBGridTypeName): string {
  const H = VDB_MAJORANT_HEADER_BYTES / 4;
  const F = MAJORANT_BUILD_FLAG;
  return `${vdbModuleWgsl({ buffer: "vdbMbPool", types: [type], profile: "read", isActive: false })}
@group(0) @binding(0) var<storage, read_write> vdbMbPool: array<u32>;

struct VdbMbParams {
    origin: vec3i,
    grid: u32,
    dims: vec3u,
    flags: u32,
    lo: vec3i,
    side: u32,
    hi: vec3i,
    out: u32,
    res: vec3i,
    groupsX: u32,
    brick: u32,
    cells: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(1) var<uniform> vdbMbParams: VdbMbParams;

var<workgroup> vdbMbHi: array<f32, ${MAJORANT_BUILD_THREADS}>;
var<workgroup> vdbMbLo: array<f32, ${MAJORANT_BUILD_THREADS}>;

fn vdbMbZero(bits: u32) -> u32 {
    return select(bits, 0u, (bits & 0x7fffffffu) == 0u);
}

@compute @workgroup_size(${MAJORANT_BUILD_THREADS})
fn vdbMajorantBuild(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
    let prm = vdbMbParams;
    let cell = wid.x + wid.y * prm.groupsX;
    let live = cell < prm.cells;
    let zero = (prm.flags & ${F.zero}u) != 0u;
    let c = vec3u(cell % prm.dims.x, (cell / prm.dims.x) % prm.dims.y, cell / (prm.dims.x * prm.dims.y));
    let t0 = prm.origin + vec3i(c) * i32(prm.brick);
    var hi = bitcast<f32>(0xff7fffffu); // -f32 max
    var lo = bitcast<f32>(0x7f7fffffu); // f32 max
    if live {
        var acc = vdbAccessorInit(prm.grid);
        let side = prm.side;
        for (var r = li; r < side * side; r += ${MAJORANT_BUILD_THREADS}u) {
            let row = t0 + vec3i(0, i32(r % side), i32(r / side));
            for (var x = 0u; x < side; x++) {
                let p = row + vec3i(i32(x), 0, 0);
                var v = 0.0;
                if !zero || all((p >= prm.lo) & (p <= prm.hi)) {
                    v = vdbReadValue(&acc, p);
                }
                hi = max(hi, v);
                lo = min(lo, v);
            }
        }
    }
    vdbMbHi[li] = hi;
    vdbMbLo[li] = lo;
    workgroupBarrier();
    for (var s = ${MAJORANT_BUILD_THREADS / 2}u; s > 0u; s = s >> 1u) {
        if li < s {
            vdbMbHi[li] = max(vdbMbHi[li], vdbMbHi[li + s]);
            vdbMbLo[li] = min(vdbMbLo[li], vdbMbLo[li + s]);
        }
        workgroupBarrier();
    }
    if li == 0u && live {
        var h = vdbMbHi[0];
        var l = vdbMbLo[0];
        if (prm.flags & ${F.pathtracer}u) != 0u {
            // Its brickMajorants: the bound starts at 0; the minimum is 0 when the taps start below 0 or end at n - 1 or later.
            h = max(h, 0.0);
            if any(t0 < vec3i(0)) || any(t0 + vec3i(i32(prm.brick)) >= prm.res - vec3i(1)) {
                l = min(l, 0.0);
            }
        }
        // A signed-zero bound is stored as +0, on the bits (min / max of +0 and -0 may return either, and WGSL may
        // ignore the sign of a zero in float compares; the twin does the same).
        let hb = vdbMbZero(bitcast<u32>(h));
        let base = prm.out + ${H}u;
        vdbMbPool[base + cell] = hb;
        if (prm.flags & ${F.minima}u) != 0u {
            vdbMbPool[base + prm.cells + cell] = vdbMbZero(bitcast<u32>(min(l, h)));
        }
    }
    // The range header (encodeMajorantRange): origin, flags, magic, zeros.
    if cell == 0u && li < ${H}u {
        var w = 0u;
        if li < 3u {
            w = bitcast<u32>(prm.origin[li]);
        } else if li == ${VDB_MAJORANT_WORD.flags}u {
            w = select(0u, ${VDB_MAJORANT_FLAG.minima}u, (prm.flags & ${F.minima}u) != 0u);
        } else if li == ${VDB_MAJORANT_WORD.magic}u {
            w = ${VDB_MAJORANT_MAGIC}u;
        }
        vdbMbPool[prm.out + li] = w;
    }
}
`;
}

/** Packs `VdbMbParams` (see {@link majorantBuildWgsl}) and the dispatch size. */
export function packMajorantBuild(p: MajorantBuildParams, maxGroups = DEFAULT_MAX_GROUPS): { params: ArrayBuffer; groups: [number, number] } {
  const cells = p.dims[0] * p.dims[1] * p.dims[2];
  const groupsX = Math.min(cells, maxGroups);
  const groupsY = Math.ceil(cells / groupsX);
  if (groupsY > maxGroups) throw new RangeError(`buildMajorant: ${cells} cells need more than ${maxGroups}² workgroups.`);
  const bytes = new ArrayBuffer(MAJORANT_BUILD_PARAMS_BYTES);
  const i = new Int32Array(bytes);
  const u = new Uint32Array(bytes);
  const B = 1 << p.brickLog2;
  for (let a = 0; a < 3; a++) {
    i[a] = p.origin[a]!;
    u[4 + a] = p.dims[a]!;
    i[8 + a] = p.bboxMin[a]!;
    i[12 + a] = p.bboxMax[a]!;
    i[16 + a] = p.resolution[a]!;
  }
  const F = MAJORANT_BUILD_FLAG;
  u[3] = p.grid;
  u[7] = (p.zero ? F.zero : 0) | (p.pathtracer ? F.pathtracer : 0) | (p.minima ? F.minima : 0);
  u[11] = B + 1;
  u[15] = p.rangeOffset / 4;
  u[19] = groupsX;
  u[20] = B;
  u[21] = cells;
  return { params: bytes, groups: [groupsX, groupsY] };
}

interface MajorantBuildPipeline {
  pipeline: GPUComputePipeline;
  layout: GPUBindGroupLayout;
  /** Validation of the module and pipeline (null = valid). */
  error: Promise<GPUError | null>;
}

const pipelines = new WeakMap<GPUDevice, Map<VDBGridTypeName, MajorantBuildPipeline>>();

/** The build pipeline for grids of `type` on `device`, made once per device and type. */
export function majorantBuildPipeline(device: GPUDevice, type: VDBGridTypeName): MajorantBuildPipeline {
  let byType = pipelines.get(device);
  if (!byType) pipelines.set(device, (byType = new Map()));
  let cached = byType.get(type);
  if (cached) return cached;
  device.pushErrorScope("validation");
  const layout = device.createBindGroupLayout({
    label: `vdb buildMajorant ${type}`,
    entries: [
      { binding: 0, visibility: STAGE_COMPUTE, buffer: { type: "storage" } },
      { binding: 1, visibility: STAGE_COMPUTE, buffer: { type: "uniform" } },
    ],
  });
  const module = device.createShaderModule({ label: `vdb buildMajorant ${type}`, code: majorantBuildWgsl(type) });
  const pipeline = device.createComputePipeline({
    label: `vdb buildMajorant ${type}`,
    layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
    compute: { module, entryPoint: "vdbMajorantBuild" },
  });
  cached = { pipeline, layout, error: device.popErrorScope() };
  byType.set(type, cached);
  return cached;
}
