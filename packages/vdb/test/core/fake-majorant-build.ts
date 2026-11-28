/**
 * P1.15: a FakeDevice that records the pool's GPU majorant builds and runs them at `queue.submit`, after the
 * command buffer's copies (their order in `update`), with the CPU twin. The emulation reads exactly what the
 * kernel reads (the 96-byte `VdbMbParams` from the uniform buffer, the grid record and image from the pool
 * buffer bound at binding 0) and writes the range the kernel writes, so the pool's plumbing (placement, params,
 * growth copies, rollback rebuilds, replace) is tested without a GPU. The kernel itself is tested against the same
 * twin on a real device (e2e/p1-parity.spec.ts, rows `build-*`).
 */
import { decodeRecord, encodeMajorantRange, recordByteOffset, VDB_POOL_RECORD_WORDS } from "../../src/core/pool/layout.js";
import { vdbBrickMajorant } from "../../src/tools/index.js";
import { FakeBuffer, FakeDevice } from "./fake-gpu.js";

export interface FakeBuild {
  label: string;
  groups: number[];
  pool: FakeBuffer;
  params: FakeBuffer;
}

/** Decoded `VdbMbParams` (core/compute/majorant-build.ts). */
export interface DecodedBuildParams {
  origin: number[];
  grid: number;
  dims: number[];
  flags: number;
  lo: number[];
  side: number;
  hi: number[];
  out: number;
  res: number[];
  groupsX: number;
  brick: number;
  cells: number;
}

export function decodeBuildParams(bytes: Uint8Array): DecodedBuildParams {
  const buf = bytes.slice().buffer;
  const i = new Int32Array(buf);
  const u = new Uint32Array(buf);
  return {
    origin: [i[0]!, i[1]!, i[2]!],
    grid: u[3]!,
    dims: [u[4]!, u[5]!, u[6]!],
    flags: u[7]!,
    lo: [i[8]!, i[9]!, i[10]!],
    side: u[11]!,
    hi: [i[12]!, i[13]!, i[14]!],
    out: u[15]!,
    res: [i[16]!, i[17]!, i[18]!],
    groupsX: u[19]!,
    brick: u[20]!,
    cells: u[21]!,
  };
}

/** Runs one build on the fake buffers with the CPU twin (throws when the params disagree with the twin's layout). */
export function emulateBuild(pool: FakeBuffer, params: FakeBuffer): void {
  const p = decodeBuildParams(params.data);
  const words = pool.words();
  const rec = decodeRecord(words, recordByteOffset(p.grid) / 4);
  const image = words.slice(rec.imageOffset / 4, (rec.imageOffset + rec.imageBytes) / 4);
  const brickLog2 = Math.log2(p.brick);
  const pathtracer = (p.flags & 2) !== 0;
  const m = vdbBrickMajorant(image, {
    brickLog2,
    minima: (p.flags & 4) !== 0,
    ...(pathtracer ? { align: "pathtracer" as const, resolution: p.res as [number, number, number] } : { outside: (p.flags & 1) !== 0 ? ("zero" as const) : ("background" as const) }),
  });
  const want = { origin: m.origin, dims: m.dims, side: p.brick + 1, cells: m.data.length };
  const got = { origin: p.origin, dims: p.dims, side: p.side, cells: p.cells };
  if (JSON.stringify(want) !== JSON.stringify(got)) throw new Error(`fake build: params ${JSON.stringify(got)} vs twin ${JSON.stringify(want)}`);
  const range = encodeMajorantRange({ origin: m.origin!, dims: m.dims, data: m.data, minima: m.minima });
  pool.data.set(new Uint8Array(range.buffer), p.out * 4);
}

/** A FakeDevice with the compute calls the pool's build makes; builds run at submit. `builds` logs each dispatch. */
export function buildFake(fake = new FakeDevice()): { fake: FakeDevice; device: GPUDevice; builds: FakeBuild[] } {
  const builds: FakeBuild[] = [];
  const f = fake as unknown as Record<string, unknown>;
  f.createBindGroupLayout = (d: GPUBindGroupLayoutDescriptor) => ({ ...d });
  f.createPipelineLayout = (d: GPUPipelineLayoutDescriptor) => ({ ...d });
  f.createShaderModule = (d: GPUShaderModuleDescriptor) => ({ code: d.code });
  f.createComputePipeline = (d: GPUComputePipelineDescriptor) => ({ label: d.label ?? "", entry: d.compute.entryPoint });
  f.createBindGroup = (d: GPUBindGroupDescriptor) => ({ entries: [...d.entries] });
  const create = fake.createCommandEncoder.bind(fake);
  f.createCommandEncoder = () => {
    const enc = create() as unknown as Record<string, unknown> & { finish(): object };
    const dispatches: FakeBuild[] = [];
    enc.beginComputePass = () => {
      let pipeline = { label: "" };
      let group: { entries: GPUBindGroupEntry[] } = { entries: [] };
      return {
        setPipeline: (p: { label: string }) => (pipeline = p),
        setBindGroup: (_i: number, g: { entries: GPUBindGroupEntry[] }) => (group = g),
        dispatchWorkgroups: (...xyz: number[]) => {
          const buf = (b: number) => (group.entries.find((e) => e.binding === b)!.resource as { buffer: FakeBuffer }).buffer;
          const d = { label: pipeline.label, groups: xyz, pool: buf(0), params: buf(1) };
          dispatches.push(d);
          builds.push(d);
        },
        end: () => {},
      };
    };
    const finish = enc.finish.bind(enc);
    enc.finish = () => ({ ...finish(), dispatches });
    return enc;
  };
  const submit = fake.queue.submit.bind(fake.queue);
  (fake.queue as unknown as Record<string, unknown>).submit = (cbs: { copies: never[]; dispatches?: FakeBuild[] }[]) => {
    for (const cb of cbs) {
      submit([cb]);
      // A command buffer that touches an invalid buffer is skipped whole (the fake's submit raised the error).
      if (cb.copies.some((c: { src: FakeBuffer; dst: FakeBuffer }) => c.src.invalid || c.dst.invalid) || (cb.dispatches ?? []).some((d) => d.pool.invalid)) continue;
      for (const d of cb.dispatches ?? []) {
        if (d.pool.destroyed || d.params.destroyed) throw new Error("fake: submitted a build touching a destroyed buffer");
        emulateBuild(d.pool, d.params);
      }
    }
  };
  return { fake, device: fake.asGPU(), builds };
}

/** Grid record words of `id` (for assertions). */
export function recordWords(pool: FakeBuffer, id: number): Uint32Array {
  return pool.words().slice(recordByteOffset(id) / 4, recordByteOffset(id) / 4 + VDB_POOL_RECORD_WORDS);
}
