/**
 * Demo 18's environment light, CPU half (EX1f-d, issue #68): a Radiance `.hdr` (RGBE) decoder and the importance-
 * sampling table of an equirect map, for next-event estimation of the sky combined with phase sampling by multiple
 * importance sampling (power heuristic).
 *
 * The sampling is K6.R2's (`packages/vdb/src/tools/reference/environment.ts`, the reference renderer's), restated here
 * because the demo uses the public API only (`demo-18-imports.test.ts`): `examples/test/demo-18-environment.test.ts`
 * checks this table against the reference's number for number.
 *
 * - The map is read nearest: texel x = ⌊u·W⌋ with u = atan2(d.z, d.x) / 2π + ½, row y = ⌊(1 − v)·H⌋ with
 *   v = asin(d.y) / π + ½ (row 0 is the zenith).
 * - A texel is uniform in (azimuth, sin latitude), so its solid angle is Ω_y = (2π / W)·(s_y − s_{y+1}), with s_y the
 *   sine of row y's top edge.
 * - A sample picks a row from the marginal and a column from the row's conditional distribution of luminance × Ω, then
 *   a direction uniform in that texel. Its density per steradian is P(y)·P(x | y) / Ω_y, exactly.
 * - The estimate uses the SAMPLED texel's radiance and density, never a lookup of the sampled direction: a GPU's
 *   `sin` / `cos` can move the direction across a texel edge (CLAUDE.md Traps, K6.R2).
 *
 * The table is one r32float texture the kernel reads too (both sides read the same f32 numbers, so they pick the same
 * texels): width max(W, H) + 1, height H + 5; rows 0 … H − 1 the conditional CDFs C_y[0 … W], row H the marginal
 * M[0 … H], rows H + 1 and H + 2 cos φ and sin φ of the column edges φ_x = 2π(x / W − ½), row H + 3 the row edges s_y,
 * row H + 4 each row's Ω_y (from f64 edges).
 */

/** An equirect radiance map: linear RGBA floats, row 0 at the zenith, x fastest. */
export interface EquirectMap {
  width: number;
  height: number;
  data: Float32Array;
}

/** The sampling table of an equirect map ({@link environmentTable}). */
export interface EnvironmentTable {
  width: number;
  height: number;
  tableWidth: number;
  tableHeight: number;
  data: Float32Array;
  /** Σ luminance × Ω (0: a black map, nothing to sample). */
  total: number;
}

const LUMA = [0.2126, 0.7152, 0.0722] as const;

// ---------------------------------------------------------------------------------------------- .hdr (RGBE) decoding

/**
 * Decode a Radiance `.hdr` file (32-bit_rle_rgbe, flat or new-style run-length rows; `-Y H +X W` orientation, the
 * equirect convention) into linear RGBA floats, row 0 first (the zenith of an equirect).
 */
export function decodeRgbe(bytes: Uint8Array): EquirectMap {
  let pos = 0;
  const line = (): string => {
    let s = "";
    while (pos < bytes.length && bytes[pos] !== 0x0a) s += String.fromCharCode(bytes[pos++]!);
    pos++;
    return s;
  };
  const magic = line();
  if (!magic.startsWith("#?")) throw new Error("not a Radiance .hdr file (no #? signature)");
  let size = "";
  for (;;) {
    if (pos >= bytes.length) throw new Error(".hdr: no resolution line");
    const l = line();
    if (l.startsWith("FORMAT=") && l !== "FORMAT=32-bit_rle_rgbe") throw new Error(`.hdr: unsupported ${l}`);
    if (l === "") {
      size = line();
      break;
    }
  }
  const m = /^-Y (\d+) \+X (\d+)$/.exec(size.trim());
  if (!m) throw new Error(`.hdr: unsupported orientation "${size}" (only -Y H +X W)`);
  const height = Number(m[1]);
  const width = Number(m[2]);
  const rgbe = new Uint8Array(width * height * 4);
  const row = new Uint8Array(width * 4);
  for (let y = 0; y < height; y++) {
    const rle = width >= 8 && width < 32768 && bytes[pos] === 2 && bytes[pos + 1] === 2 && ((bytes[pos + 2]! << 8) | bytes[pos + 3]!) === width && !(bytes[pos + 2]! & 0x80);
    if (rle) {
      pos += 4;
      // four planes (r, g, b, e), each a sequence of runs (count > 128: repeat the next byte) and literals
      for (let c = 0; c < 4; c++) {
        let x = 0;
        while (x < width) {
          if (pos >= bytes.length) throw new Error(".hdr: truncated run-length row");
          let n = bytes[pos++]!;
          if (n > 128) {
            n -= 128;
            if (n === 0 || x + n > width) throw new Error(".hdr: bad run length");
            const v = bytes[pos++]!;
            for (let k = 0; k < n; k++) row[(x++) * 4 + c] = v;
          } else {
            if (n === 0 || x + n > width) throw new Error(".hdr: bad literal length");
            for (let k = 0; k < n; k++) row[(x++) * 4 + c] = bytes[pos++]!;
          }
        }
      }
    } else {
      // a flat row (old-style run-length encoding is not supported)
      if (pos + width * 4 > bytes.length) throw new Error(".hdr: truncated row");
      row.set(bytes.subarray(pos, pos + width * 4));
      pos += width * 4;
    }
    rgbe.set(row, y * width * 4);
  }
  const data = new Float32Array(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    const e = rgbe[i * 4 + 3]!;
    // value = mantissa · 2^(e − 136), mantissa in [0, 256); e = 0 is black
    const f = e === 0 ? 0 : Math.pow(2, e - 136);
    data[i * 4] = rgbe[i * 4]! * f;
    data[i * 4 + 1] = rgbe[i * 4 + 1]! * f;
    data[i * 4 + 2] = rgbe[i * 4 + 2]! * f;
    data[i * 4 + 3] = 1;
  }
  return { width, height, data };
}

// ---------------------------------------------------------------------------------------------- the sampling table

/** Row y's top edge as sin latitude. */
function rowEdge(y: number, height: number): number {
  return y === 0 ? 1 : y === height ? -1 : Math.sin(Math.PI * (0.5 - y / height));
}

/** The table of `map` (see the file comment). Weights: luminance (≥ 0) × Ω; an unlit row gets a uniform conditional. */
export function environmentTable(map: EquirectMap): EnvironmentTable {
  const W = map.width;
  const H = map.height;
  const tw = Math.max(W, H) + 1;
  const data = new Float32Array(tw * (H + 5));
  const rowWeight = new Float64Array(H);
  const acc = new Float64Array(W + 1);
  for (let y = 0; y < H; y++) {
    const omega = ((2 * Math.PI) / W) * (rowEdge(y, H) - rowEdge(y + 1, H));
    data[(H + 4) * tw + y] = omega;
    for (let x = 0; x < W; x++) {
      const k = (y * W + x) * 4;
      acc[x + 1] = acc[x]! + Math.max(0, LUMA[0] * map.data[k]! + LUMA[1] * map.data[k + 1]! + LUMA[2] * map.data[k + 2]!);
    }
    const sum = acc[W]!;
    rowWeight[y] = sum * omega;
    for (let x = 0; x <= W; x++) data[y * tw + x] = sum > 0 ? acc[x]! / sum : x / W;
    data[y * tw + W] = 1;
  }
  let total = 0;
  for (let y = 0; y < H; y++) total += rowWeight[y]!;
  let m = 0;
  for (let y = 0; y <= H; y++) {
    data[H * tw + y] = total > 0 ? m / total : y / H;
    if (y < H) m += rowWeight[y]!;
  }
  data[H * tw + H] = 1;
  for (let x = 0; x <= W; x++) {
    const phi = 2 * Math.PI * (x / W - 0.5);
    data[(H + 1) * tw + x] = Math.cos(phi);
    data[(H + 2) * tw + x] = Math.sin(phi);
  }
  for (let y = 0; y <= H; y++) data[(H + 3) * tw + y] = rowEdge(y, H);
  return { width: W, height: H, tableWidth: tw, tableHeight: H + 5, data, total };
}

/** The interval j with t[j] ≤ xi < t[j + 1] of the increasing table t[0 … n] at `base`. */
function search(data: Float32Array, base: number, n: number, xi: number): number {
  let lo = 0;
  let hi = n;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (data[base + mid]! <= xi) lo = mid;
    else hi = mid;
  }
  return lo;
}

/** The density per steradian of texel (x, y): P(y)·P(x | y) / Ω_y. */
export function texelPdf(t: EnvironmentTable, x: number, y: number): number {
  const { height: H, tableWidth: tw, data } = t;
  const py = data[H * tw + y + 1]! - data[H * tw + y]!;
  const px = data[y * tw + x + 1]! - data[y * tw + x]!;
  const omega = data[(H + 4) * tw + y]!;
  return omega > 0 ? (py * px) / omega : 0;
}

/** The texel the nearest lookup reads in direction `d`. */
export function texelOf(map: { width: number; height: number }, d: readonly number[]): [number, number] {
  const u = Math.atan2(d[2]!, d[0]!) / (2 * Math.PI) + 0.5;
  const v = Math.asin(Math.min(Math.max(d[1]!, -1), 1)) / Math.PI + 0.5;
  const x = Math.min(Math.max(Math.floor(u * map.width), 0), map.width - 1);
  const y = Math.min(Math.max(Math.floor((1 - v) * map.height), 0), map.height - 1);
  return [x, y];
}

/** The density per steradian with which {@link sampleEnvironment} picks direction `d` (0 for a black map). */
export function environmentPdf(t: EnvironmentTable, d: readonly number[]): number {
  if (!(t.total > 0)) return 0;
  const [x, y] = texelOf(t, d);
  return texelPdf(t, x, y);
}

/**
 * A direction from the map with xi ∈ [0, 1)⁴ (row, column, azimuth in the texel, sin latitude in the texel), the
 * SAMPLED texel's radiance and its density per steradian.
 */
export function sampleEnvironment(map: EquirectMap, t: EnvironmentTable, xi: readonly number[]): { dir: [number, number, number]; radiance: [number, number, number]; pdf: number; texel: [number, number] } {
  const { width: W, height: H, tableWidth: tw, data } = t;
  const y = search(data, H * tw, H, xi[0]!);
  const x = search(data, y * tw, W, xi[1]!);
  const a = ((2 * Math.PI) / W) * xi[2]!;
  const c0 = data[(H + 1) * tw + x]!;
  const s0 = data[(H + 2) * tw + x]!;
  const cphi = c0 * Math.cos(a) - s0 * Math.sin(a);
  const sphi = s0 * Math.cos(a) + c0 * Math.sin(a);
  const top = data[(H + 3) * tw + y]!;
  const bottom = data[(H + 3) * tw + y + 1]!;
  const my = bottom + (top - bottom) * xi[3]!;
  const r = Math.sqrt(Math.max(0, 1 - my * my));
  const len = Math.hypot(r * cphi, my, r * sphi);
  const k = (y * W + x) * 4;
  return {
    dir: [(r * cphi) / len, my / len, (r * sphi) / len],
    radiance: [map.data[k]!, map.data[k + 1]!, map.data[k + 2]!],
    pdf: texelPdf(t, x, y),
    texel: [x, y],
  };
}

/** The power heuristic's weight (β = 2) of a technique with density `p` against one with density `q`. */
export function misWeight(p: number, q: number): number {
  const r = q / Math.max(p, q * 1e-15, 1e-30);
  return 1 / (1 + r * r);
}

// ---------------------------------------------------------------------------------------------- a baked sky

/**
 * The page's procedural sky (shader.ts `sky`) baked into an equirect map, with the sun as a small disc in it (radiance
 * set so the disc's irradiance is `sun` exactly): the map the demo samples when no `.hdr` is given.
 */
export function bakeSky(o: {
  width: number;
  height: number;
  zenith: readonly number[];
  horizon: readonly number[];
  ground: readonly number[];
  toSun: readonly number[];
  sun: readonly number[];
  /** The disc's angular radius in radians. */
  sunRadius: number;
}): EquirectMap {
  const { width: W, height: H } = o;
  const data = new Float32Array(W * H * 4);
  const mix = (a: readonly number[], b: readonly number[], t: number, c: number) => a[c]! + (b[c]! - a[c]!) * t;
  const disc: number[] = [];
  let discOmega = 0;
  let nearest = 0;
  let nearestCos = -2;
  const cosRadius = Math.cos(o.sunRadius);
  for (let y = 0; y < H; y++) {
    const lat = Math.PI * (0.5 - (y + 0.5) / H);
    const omega = ((2 * Math.PI) / W) * (rowEdge(y, H) - rowEdge(y + 1, H));
    for (let x = 0; x < W; x++) {
      const phi = 2 * Math.PI * ((x + 0.5) / W - 0.5);
      const d = [Math.cos(lat) * Math.cos(phi), Math.sin(lat), Math.cos(lat) * Math.sin(phi)];
      const k = (y * W + x) * 4;
      for (let c = 0; c < 3; c++) {
        if (d[1]! < 0) {
          const t = Math.min(1, -d[1]! / 0.2);
          data[k + c] = mix(o.horizon, o.ground, t * t * (3 - 2 * t), c);
        } else data[k + c] = mix(o.horizon, o.zenith, Math.sqrt(d[1]!), c);
      }
      data[k + 3] = 1;
      const cos = d[0]! * o.toSun[0]! + d[1]! * o.toSun[1]! + d[2]! * o.toSun[2]!;
      if (cos >= cosRadius) {
        disc.push(k);
        discOmega += omega;
      }
      if (cos > nearestCos) {
        nearestCos = cos;
        nearest = k;
      }
    }
  }
  if (disc.length === 0) {
    // a disc smaller than a texel: the nearest texel carries it
    disc.push(nearest);
    const y = Math.floor(nearest / 4 / W);
    discOmega = ((2 * Math.PI) / W) * (rowEdge(y, H) - rowEdge(y + 1, H));
  }
  for (const k of disc) for (let c = 0; c < 3; c++) data[k + c] = data[k + c]! + o.sun[c]! / discOmega;
  return { width: W, height: H, data };
}
