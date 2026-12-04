import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { vdbReferenceEnvironmentSampler, vdbRefEnvSample } from "../../packages/vdb/src/tools/reference/environment.js";
import { bakeSky, decodeRgbe, environmentPdf, environmentTable, misWeight, sampleEnvironment, texelOf, texelPdf, type EquirectMap } from "../src/demos/18-path-traced-cloud/environment.js";

// EX1f-d (issue #68): demo 18's environment light, CPU half. The table must equal K6.R2's (the reference renderer's),
// its density must integrate to 1, and sampling must pick each texel as often as density × solid angle says.

/** One pixel as RGBE (the inverse of the decoder's mantissa · 2^(e − 136)). */
function toRgbe(r: number, g: number, b: number): [number, number, number, number] {
  const v = Math.max(r, g, b);
  if (v < 1e-32) return [0, 0, 0, 0];
  const e = Math.ceil(Math.log2(v + 1e-300) + 1e-12);
  const f = 256 / Math.pow(2, e);
  return [Math.min(255, Math.floor(r * f)), Math.min(255, Math.floor(g * f)), Math.min(255, Math.floor(b * f)), e + 128];
}

function header(w: number, h: number): number[] {
  return [...new TextEncoder().encode(`#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y ${h} +X ${w}\n`)];
}

/** A file with flat rows, or new-style run-length rows (each plane one run of the first value, then literals). */
function encodeRgbe(map: EquirectMap, rle: boolean): Uint8Array {
  const out = header(map.width, map.height);
  for (let y = 0; y < map.height; y++) {
    const px: number[][] = [];
    for (let x = 0; x < map.width; x++) {
      const k = (y * map.width + x) * 4;
      px.push(toRgbe(map.data[k]!, map.data[k + 1]!, map.data[k + 2]!));
    }
    if (!rle) {
      for (const p of px) out.push(...p);
      continue;
    }
    out.push(2, 2, map.width >> 8, map.width & 255);
    for (let c = 0; c < 4; c++) {
      // a run of the first two equal values where possible, then literals of at most 128
      let x = 0;
      if (px[0]![c] === px[1]![c]) {
        let n = 2;
        while (x + n < map.width && n < 127 && px[x + n]![c] === px[0]![c]) n++;
        out.push(128 + n, px[0]![c]!);
        x += n;
      }
      while (x < map.width) {
        const n = Math.min(128, map.width - x);
        out.push(n);
        for (let k = 0; k < n; k++) out.push(px[x + k]![c]!);
        x += n;
      }
    }
  }
  return new Uint8Array(out);
}

/** A small sky: a gradient, a bright sun (one texel), a black ground row. */
function testSky(W = 32, H = 16): EquirectMap {
  const data = new Float32Array(W * H * 4);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const k = (y * W + x) * 4;
      const up = 1 - (y + 0.5) / H;
      data[k] = 0.2 + up;
      data[k + 1] = 0.3 + up;
      data[k + 2] = 0.6 + up * 2;
      data[k + 3] = 1;
      if (y === H - 1) data[k] = data[k + 1] = data[k + 2] = 0;
    }
  }
  const sun = (3 * W + 5) * 4;
  data[sun] = 400;
  data[sun + 1] = 380;
  data[sun + 2] = 300;
  return { width: W, height: H, data };
}

/** A seeded uniform [0, 1) stream (mulberry32). */
function random(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

describe("demo 18 environment: .hdr (RGBE) decoding", () => {
  const sky = testSky();
  for (const rle of [false, true]) {
    it(`decodes ${rle ? "run-length" : "flat"} rows within RGBE precision`, () => {
      const map = decodeRgbe(encodeRgbe(sky, rle));
      expect([map.width, map.height]).toEqual([sky.width, sky.height]);
      for (let i = 0; i < sky.width * sky.height; i++) {
        const max = Math.max(sky.data[i * 4]!, sky.data[i * 4 + 1]!, sky.data[i * 4 + 2]!);
        for (let c = 0; c < 3; c++) expect(Math.abs(map.data[i * 4 + c]! - sky.data[i * 4 + c]!), `texel ${i} ch ${c}`).toBeLessThanOrEqual(max / 128 + 1e-30);
        expect(map.data[i * 4 + 3]).toBe(1);
      }
    });
  }

  it("decodes the run-length and flat files of one image to the same floats", () => {
    expect(decodeRgbe(encodeRgbe(sky, true)).data).toEqual(decodeRgbe(encodeRgbe(sky, false)).data);
  });

  it("refuses what it cannot read", () => {
    expect(() => decodeRgbe(new TextEncoder().encode("P6\n"))).toThrow(/signature/);
    expect(() => decodeRgbe(new TextEncoder().encode("#?RADIANCE\n\n+Y 2 +X 2\n"))).toThrow(/orientation/);
    expect(() => decodeRgbe(new TextEncoder().encode("#?RADIANCE\nFORMAT=32-bit_rle_xyze\n\n-Y 2 +X 2\n"))).toThrow(/unsupported/);
    const short = encodeRgbe(sky, false);
    expect(() => decodeRgbe(short.subarray(0, short.length - 10))).toThrow(/truncated/);
  });
});

describe("demo 18 environment: the sampling table (K6.R2's)", () => {
  const sky = testSky();
  const table = environmentTable(sky);

  it("equals the reference renderer's table number for number", () => {
    const ref = vdbReferenceEnvironmentSampler({ width: sky.width, height: sky.height, data: sky.data } as Parameters<typeof vdbReferenceEnvironmentSampler>[0]);
    expect([table.tableWidth, table.tableHeight]).toEqual([ref.tableWidth, ref.tableHeight]);
    expect(table.data).toEqual(ref.data);
    expect(table.total).toBe(ref.total);
  });

  it("samples what the reference samples, with the sampled texel's radiance and density", () => {
    const map = { width: sky.width, height: sky.height, data: sky.data } as Parameters<typeof vdbReferenceEnvironmentSampler>[0];
    const ref = vdbReferenceEnvironmentSampler(map);
    const rand = random(7);
    for (let i = 0; i < 2000; i++) {
      const xi = [rand(), rand(), rand(), rand()];
      const a = sampleEnvironment(sky, table, xi);
      const b = vdbRefEnvSample(map, ref, xi);
      expect(a.texel).toEqual(b.texel);
      expect(a.pdf).toBe(b.pdf);
      expect(a.radiance).toEqual([...b.radiance]);
      for (let c = 0; c < 3; c++) expect(a.dir[c]).toBeCloseTo(b.dir[c]!, 12);
      const k = (a.texel[1] * sky.width + a.texel[0]) * 4;
      expect(a.radiance).toEqual([sky.data[k], sky.data[k + 1], sky.data[k + 2]]);
      expect(a.pdf).toBe(texelPdf(table, a.texel[0], a.texel[1]));
    }
  });

  it("has a density that integrates to 1 over the sphere and never picks a black texel", () => {
    let sum = 0;
    for (let y = 0; y < sky.height; y++) {
      const omega = table.data[(sky.height + 4) * table.tableWidth + y]!;
      for (let x = 0; x < sky.width; x++) {
        const p = texelPdf(table, x, y);
        sum += p * omega;
        if (y === sky.height - 1) expect(p).toBe(0);
      }
    }
    expect(sum).toBeCloseTo(1, 6);
    // and by uniform sampling of the sphere (Monte Carlo: 4π · mean pdf)
    const rand = random(11);
    let mc = 0;
    const n = 200_000;
    for (let i = 0; i < n; i++) {
      const z = 1 - 2 * rand();
      const phi = 2 * Math.PI * rand();
      const r = Math.sqrt(1 - z * z);
      mc += environmentPdf(table, [r * Math.cos(phi), z, r * Math.sin(phi)]);
    }
    expect((4 * Math.PI * mc) / n).toBeCloseTo(1, 1);
  });

  it("picks each texel as often as density × solid angle, and its directions land in that texel", () => {
    const rand = random(3);
    const n = 400_000;
    const counts = new Float64Array(sky.width * sky.height);
    let outside = 0;
    for (let i = 0; i < n; i++) {
      const s = sampleEnvironment(sky, table, [rand(), rand(), rand(), rand()]);
      counts[s.texel[1] * sky.width + s.texel[0]]! += 1;
      const [x, y] = texelOf(sky, s.dir);
      if (x !== s.texel[0] || y !== s.texel[1]) outside++;
    }
    expect(outside / n).toBeLessThan(1e-3); // only rounding at texel edges
    let worst = 0;
    for (let y = 0; y < sky.height; y++) {
      const omega = table.data[(sky.height + 4) * table.tableWidth + y]!;
      for (let x = 0; x < sky.width; x++) {
        const p = texelPdf(table, x, y) * omega;
        const z = Math.abs(counts[y * sky.width + x]! - n * p) / Math.sqrt(Math.max(n * p * (1 - p), 1));
        worst = Math.max(worst, z);
      }
    }
    // 512 texels: a binomial z beyond 5 has a chance of ~3e-4 even once
    expect(worst).toBeLessThan(5);
  });

  it("gives a black map an empty table (escapes gather it alone)", () => {
    const black = { width: 8, height: 4, data: new Float32Array(8 * 4 * 4) };
    const t = environmentTable(black);
    expect(t.total).toBe(0);
    expect(environmentPdf(t, [0, 1, 0])).toBe(0);
  });
});

describe("demo 18 environment: the baked sky", () => {
  it("puts the sun's irradiance in a disc around its direction and the gradient elsewhere", () => {
    const toSun = [Math.cos(0.6) * Math.cos(2), Math.sin(0.6), Math.cos(0.6) * Math.sin(2)];
    const map = bakeSky({ width: 128, height: 64, zenith: [0.1, 0.2, 0.5], horizon: [0.4, 0.5, 0.8], ground: [0.1, 0.1, 0.1], toSun, sun: [10, 9, 8], sunRadius: 0.05 });
    const t = environmentTable(map);
    // the disc's radiance above the sky integrates to the sun's irradiance
    let e = 0;
    for (let y = 0; y < map.height; y++) {
      const omega = t.data[(map.height + 4) * t.tableWidth + y]!;
      for (let x = 0; x < map.width; x++) {
        const k = (y * map.width + x) * 4;
        if (map.data[k]! > 5) e += (map.data[k]! - 0.4) * omega; // the sky's red is at most 0.4
      }
    }
    expect(e).toBeGreaterThan(9.7);
    expect(e).toBeLessThan(10.01);
    const [sx, sy] = texelOf(map, toSun);
    expect(map.data[(sy * map.width + sx) * 4]).toBeGreaterThan(100);
    const [zx, zy] = texelOf(map, [0, 1, 0]);
    expect(map.data[(zy * map.width + zx) * 4 + 2]).toBeCloseTo(0.5, 1);
    // the sun takes most light samples
    let hits = 0;
    const rand = random(1);
    for (let i = 0; i < 2000; i++) if (sampleEnvironment(map, t, [rand(), rand(), rand(), rand()]).radiance[0] > 100) hits++;
    expect(hits / 2000).toBeGreaterThan(0.5);
  });
});

describe("demo 18 environment: MIS weights", () => {
  it("are the power heuristic, sum to 1 for the two techniques and stay finite", () => {
    expect(misWeight(1, 1)).toBe(0.5);
    expect(misWeight(2, 1)).toBeCloseTo(0.8, 12);
    const rand = random(5);
    for (let i = 0; i < 1000; i++) {
      const p = rand() * 10;
      const q = rand() * 10;
      expect(misWeight(p, q) + misWeight(q, p)).toBeCloseTo(1, 12);
    }
    expect(misWeight(0, 1)).toBeGreaterThanOrEqual(0);
    expect(misWeight(1, 0)).toBe(1);
    expect(Number.isFinite(misWeight(0, 0))).toBe(true);
  });

  it("make an unbiased estimate: NEE + phase sampling of a lit sky equals the direct integral", () => {
    // ∫ L(ω) f(ω) dω with f an isotropic phase (1/4π): the light-sampled and phase-sampled halves, each weighted.
    const sky = testSky(16, 8);
    const t = environmentTable(sky);
    let exact = 0;
    for (let y = 0; y < sky.height; y++) {
      const omega = t.data[(sky.height + 4) * t.tableWidth + y]!;
      for (let x = 0; x < sky.width; x++) exact += (0.2126 * sky.data[(y * sky.width + x) * 4]! + 0.7152 * sky.data[(y * sky.width + x) * 4 + 1]! + 0.0722 * sky.data[(y * sky.width + x) * 4 + 2]!) * omega;
    }
    exact /= 4 * Math.PI;
    const rand = random(9);
    const phasePdf = 1 / (4 * Math.PI);
    const lum = (c: readonly number[]) => 0.2126 * c[0]! + 0.7152 * c[1]! + 0.0722 * c[2]!;
    let sum = 0;
    const n = 200_000;
    for (let i = 0; i < n; i++) {
      const s = sampleEnvironment(sky, t, [rand(), rand(), rand(), rand()]);
      if (s.pdf > 0) sum += (lum(s.radiance) * phasePdf * misWeight(s.pdf, phasePdf)) / s.pdf;
      const z = 1 - 2 * rand();
      const phi = 2 * Math.PI * rand();
      const r = Math.sqrt(1 - z * z);
      const d = [r * Math.cos(phi), z, r * Math.sin(phi)];
      const [x, y] = texelOf(sky, d);
      const k = (y * sky.width + x) * 4;
      sum += (lum([sky.data[k]!, sky.data[k + 1]!, sky.data[k + 2]!]) * phasePdf * misWeight(phasePdf, environmentPdf(t, d))) / phasePdf;
    }
    expect(sum / n / exact).toBeCloseTo(1, 2);
  });
});

// EX1f-d: the two CC0 Poly Haven skies the site hosts for demo 18 (git-ignored `fixtures/skies/`; skipped without them,
// as on CI). The files must be the bytes the manifest names (its `sourceNote` sha256) and decode to a usable map.
describe("demo 18 environment: the hosted .hdr skies", () => {
  const repo = fileURLToPath(new URL("../../", import.meta.url));
  const manifest = JSON.parse(readFileSync(path.join(repo, "examples/assets.manifest.json"), "utf8")) as { groups: { id: string; sourceNote?: string; files: string[] }[] };
  const skies = manifest.groups.filter((g) => g.id.startsWith("polyhaven-sky-"));

  it("are listed in the manifest with a sha256 each", () => {
    expect(skies.map((g) => g.files)).toEqual([["skies/kloofendal_43d_clear_puresky_1k.hdr"], ["skies/belfast_sunset_puresky_1k.hdr"]]);
    for (const g of skies) expect(g.sourceNote).toMatch(/sha256 [0-9a-f]{64}/);
  });

  for (const g of skies) {
    const file = path.join(repo, "fixtures", g.files[0]!);
    it.skipIf(!existsSync(file))(`${g.files[0]} is the recorded file and decodes to a 1024 × 512 map the table samples`, () => {
      const bytes = readFileSync(file);
      expect(createHash("sha256").update(bytes).digest("hex")).toBe(/sha256 ([0-9a-f]{64})/.exec(g.sourceNote!)![1]);
      const map = decodeRgbe(new Uint8Array(bytes));
      expect([map.width, map.height]).toEqual([1024, 512]);
      expect(map.data.every((v) => Number.isFinite(v) && v >= 0)).toBe(true);
      const table = environmentTable(map);
      expect(table.total).toBeGreaterThan(0);
      // the table equals the reference renderer's on the real map too
      const ref = vdbReferenceEnvironmentSampler({ width: map.width, height: map.height, data: map.data } as Parameters<typeof vdbReferenceEnvironmentSampler>[0]);
      expect(table.data).toEqual(ref.data);
      // NEE + phase sampling (isotropic, MIS) of the map equals its integral
      const lum = (c: ArrayLike<number>, k = 0) => 0.2126 * c[k]! + 0.7152 * c[k + 1]! + 0.0722 * c[k + 2]!;
      let exact = 0;
      for (let y = 0; y < map.height; y++) {
        const omega = table.data[(map.height + 4) * table.tableWidth + y]!;
        for (let x = 0; x < map.width; x++) exact += lum(map.data, (y * map.width + x) * 4) * omega;
      }
      exact /= 4 * Math.PI;
      const phasePdf = 1 / (4 * Math.PI);
      const rand = random(13);
      let sum = 0;
      let sun = 0;
      const n = 100_000;
      for (let i = 0; i < n; i++) {
        const s = sampleEnvironment(map, table, [rand(), rand(), rand(), rand()]);
        if (s.pdf > 0) sum += (lum(s.radiance) * phasePdf * misWeight(s.pdf, phasePdf)) / s.pdf;
        if (lum(s.radiance) > 1000) sun++;
        const z = 1 - 2 * rand();
        const phi = 2 * Math.PI * rand();
        const r = Math.sqrt(1 - z * z);
        const d = [r * Math.cos(phi), z, r * Math.sin(phi)];
        const [x, y] = texelOf(map, d);
        sum += (lum(map.data, (y * map.width + x) * 4) * phasePdf * misWeight(phasePdf, environmentPdf(table, d))) / phasePdf;
      }
      expect(sum / n / exact).toBeCloseTo(1, 2);
      if (g.id === "polyhaven-sky-clear") {
        // a visible sun: over half the light samples land on it, and it stands well above the horizon
        expect(sun / n).toBeGreaterThan(0.5);
        let best = 0;
        for (let k = 1; k < map.width * map.height; k++) if (lum(map.data, k * 4) > lum(map.data, best * 4)) best = k;
        const elevation = 90 - ((Math.floor(best / map.width) + 0.5) / map.height) * 180;
        expect(elevation).toBeGreaterThan(30);
      }
    });
  }
});
