// K3.2f-d: share of brick pages (the 9³ bricks of the 8³ blocks of a grid's index box) whose 729 tree values are one f32
// bit pattern (split into zero and other values; `vdbBrickConstantWord` also needs an even low mantissa bit, which the
// constants of these assets, 0 and 0.5, have). The index box is the grid's root bbox (the sparse source's default) or,
// for the bunny, the dense texture box (as k3-timing makes it). CPU only; run `pnpm build`
// first (it reads packages/vdb/dist). Fixtures: WDAS fp8 nvdb, smoke.vdb, bunny_cloud.wvdb (git-ignored).
//   node scripts/k3/brick-constant-census.mjs [smoke,bunny,wdas]
import { readFileSync } from "node:fs";
const ROOT = new URL("../../", import.meta.url).pathname;
const D = `${ROOT}packages/vdb/dist/tools`;
const T = await import(`${D}/internal.js`);
const F = `${ROOT}fixtures`;

function rootBox(image) {
  const dv = new DataView(image.buffer, image.byteOffset, image.byteLength);
  const tree = 672;
  const root = tree + Number(dv.getBigUint64(tree + 24, true));
  const v = (at) => [dv.getInt32(at, true), dv.getInt32(at + 4, true), dv.getInt32(at + 8, true)];
  return { min: v(root), max: v(root + 12) };
}

function load(name) {
  if (name === "wdas") return T.NvdbFile.fromArrayBuffer(readFileSync(`${F}/wdas/wdas_cloud_quarter_fp8.nvdb`).buffer).gridImage(0);
  if (name === "smoke") {
    const b = readFileSync(`${F}/vdb-samples/smoke.vdb`);
    const file = T.parseVdb(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
    return T.buildFromVdb(file.grids.find((g) => g.valueType === "float"));
  }
  if (name === "bunny") {
    const dense = T.wvdbDenseVolume(T.readWvdb(new Uint8Array(readFileSync(`${F}/k3/bunny_cloud.wvdb`))), { mipmaps: true });
    const g = T.wvdbDenseToNvdb(dense);
    return { image: g.image, box: g.textureIndexBox };
  }
}

const f = new Float32Array(1);
const u = new Uint32Array(f.buffer);
const bits = (x) => ((f[0] = x), u[0]);
for (const name of (process.argv[2] ?? "smoke,bunny,wdas").split(",")) {
  const t0 = Date.now();
  let image = load(name);
  let box;
  if (image.image) ({ image, box } = image);
  else box = rootBox(image);
  const layout = T.vdbBrickPageLayout(box);
  let zero = 0, other = 0, signedZeroMix = 0;
  const values = new Map();
  for (let p = 0; p < layout.count; p++) {
    const o = T.vdbBrickOrigin(layout, p);
    const c = bits(T.vdbReadValueF32Cpu(image, o));
    let constant = true, abs = true;
    outer: for (let z = 0; z < 9; z++)
      for (let y = 0; y < 9; y++)
        for (let x = 0; x < 9; x++) {
          const b = bits(T.vdbReadValueF32Cpu(image, [o[0] + x, o[1] + y, o[2] + z]));
          if (b !== c) {
            constant = false;
            if ((b & 0x7fffffff) !== (c & 0x7fffffff)) { abs = false; break outer; }
          }
        }
    if (!constant && abs) signedZeroMix++;
    if (!constant) continue;
    if ((c & 0x7fffffff) === 0) zero++;
    else { other++; values.set(c, (values.get(c) ?? 0) + 1); }
  }
  const pct = (n) => ((100 * n) / layout.count).toFixed(1);
  const top = [...values.entries()].sort((a, b) => b[1] - a[1]).slice(0, 4).map(([k, n]) => `${((f.set([0]), u[0] = k), f[0])}:${n}`);
  console.log(JSON.stringify({ name, box, dims: layout.dims, pages: layout.count, constant: zero + other, constantPct: pct(zero + other), zero, zeroPct: pct(zero), other, otherPct: pct(other), signedZeroMix, topOther: top, sec: (Date.now() - t0) / 1000 }));
}
