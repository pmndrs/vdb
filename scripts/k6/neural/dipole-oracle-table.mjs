// K6.Nb2-d (issue #15): re-reads dipole-oracle.mjs records (`<scene>-s<seed>-p<paths>.bin`, 17 floats per sample) and
// prints the frame-bias table of every MS exit model, including two that need a second moment along the light:
//   iso+hg-L  L = F [β / 4π + (1 − β) HG(κ, ω·(−l))] fitted to m1, m2 (κ = m2 / m1, 1 − β = m1² / (F m2)):
//             two outputs per slot (J along the light and the second Legendre moment)
//   hg-L/2    the K7.4c-shaped exit with half the learned mean cosine (a damped single output)
// and the single-moment forms of dipole-oracle.mjs (dipole: the issue's 1 + 3 g J·o / F with the full flux vector; hg-L; the
// truncated Legendre series P2-L, P4-L about the light's travel).
// Our code (MIT). Research only.
//   node scripts/k6/neural/dipole-oracle-table.mjs <dir> <paths> [scene…]
import { readFileSync, readdirSync } from 'node:fs';
import path from 'node:path';

const [dir, paths, ...only] = process.argv.slice(2);
const REC = 17;
const SUN = [100, 200, 100];
const norm = (v) => {
  const l = Math.hypot(...v);
  return v.map((x) => x / l);
};
const hg4 = (c, g) => (1 - g * g) / Math.pow(Math.max(1 + g * g - 2 * g * c, 1e-6), 1.5); // 4π HG
const hg = (c, g) => hg4(c, g) / (4 * Math.PI);
const DUAL = { g1: 0.8, g2: -0.3, w: 0.2 };
const HG = { g1: 0.8, g2: 0.8, w: 0 };
const ALBEDO = (name) => (/absorbing|a0\.5/.test(name) ? 0.5 : 1);

const files = readdirSync(dir).filter((f) => f.endsWith(`-p${paths}.bin`) && (!only.length || only.some((o) => f.startsWith(`${o}-s`))));
const rows = [];
for (const file of files) {
  const name = file.replace(/-s\d+-p\d+\.bin$/, '');
  const ph = name.endsWith('-hg') ? HG : DUAL;
  const a = ALBEDO(name);
  const buf = readFileSync(path.join(dir, file));
  const rec = new Float64Array(buf.buffer, buf.byteOffset, buf.length / 8);
  const l = norm(SUN);
  const gMean = (1 - ph.w) * ph.g1 + ph.w * ph.g2;
  const lobes = ph.w > 0 ? [[1 - ph.w, ph.g1], [ph.w, ph.g2]] : [[1, ph.g1]];
  const phase = (c) => lobes.reduce((s, [w, g]) => s + w * hg(c, g), 0);
  const s = { ss: 0, exact: 0, iso: 0, dipole: 0, 'P2-L': 0, 'P4-L': 0, 'hg-L': 0, 'hg-L/2': 0, 'iso+hg-L': 0, model: 0 };
  const gl = (n) => (1 - ph.w) * ph.g1 ** n + ph.w * ph.g2 ** n;
  for (let i = 0; i < rec.length; i += REC) {
    const [, D, f, jx, jy, jz, E, rx, ry, rz, , , , , m2, m3, m4] = rec.subarray(i, i + REC);
    const lo = l[0] * rx + l[1] * ry + l[2] * rz; // (−l)·o, o = −r
    const m1 = -(jx * l[0] + jy * l[1] + jz * l[2]);
    const muL = f > 0 ? Math.min(Math.max(m1 / f, 0), 0.99) : 0;
    const kappa = m1 > 0 && m2 > 0 ? Math.min(m2 / m1, 0.99) : 0;
    const share = m1 > 0 && m2 > 0 && f > 0 ? Math.min((m1 * m1) / (f * m2), 1) : 0;
    const mModel = f > 1e-6 && D > 0 ? Math.min(Math.max((Math.exp(Math.log(D) * (1 - a * gMean)) - D) / f, Math.min(gMean, 0)), Math.max(gMean, 0)) : 0;
    const jo = -(jx * rx + jy * ry + jz * rz);
    const P = [1, lo, (3 * lo * lo - 1) / 2, (5 * lo ** 3 - 3 * lo) / 2, (35 * lo ** 4 - 30 * lo * lo + 3) / 8];
    const mom = [f, m1, m2, m3, m4];
    let p2 = 0;
    let p4 = 0;
    for (let n = 0; n <= 4; n++) {
      const t = (2 * n + 1) * gl(n) * mom[n] * P[n];
      if (n <= 2) p2 += t;
      p4 += t;
    }
    let dip = 0;
    let hgL = 0;
    let hgHalf = 0;
    let isoHg = 0;
    let model = 0;
    for (const [w, g] of lobes) {
      dip += w * (f > 0 ? Math.max(1 + (3 * g * jo) / f, 0) : 1);
      hgL += w * hg4(lo, g * muL);
      hgHalf += w * hg4(lo, g * muL * 0.5);
      isoHg += w * (1 - share + share * hg4(lo, g * kappa));
      model += w * hg4(lo, g * mModel);
    }
    const k = (a * f) / (4 * Math.PI);
    s.ss += a * phase(lo) * D;
    s.exact += a * E;
    s.iso += k;
    s.dipole += k * dip;
    s['P2-L'] += (a / (4 * Math.PI)) * Math.max(p2, 0);
    s['P4-L'] += (a / (4 * Math.PI)) * Math.max(p4, 0);
    s['hg-L'] += k * hgL;
    s['hg-L/2'] += k * hgHalf;
    s['iso+hg-L'] += k * isoHg;
    s.model += k * model;
  }
  const keys = ['iso', 'model', 'dipole', 'hg-L', 'hg-L/2', 'P2-L', 'P4-L', 'iso+hg-L'];
  rows.push({ name, total: Object.fromEntries(keys.map((k) => [k, (s.ss + s[k]) / (s.ss + s.exact) - 1])) });
}
const keys = ['iso', 'model', 'dipole', 'hg-L', 'hg-L/2', 'P2-L', 'P4-L', 'iso+hg-L'];
console.log(`| scene | ${keys.join(' | ')} |`);
console.log(`|---|${keys.map(() => '---').join('|')}|`);
for (const r of rows) console.log(`| ${r.name} | ${keys.map((k) => (100 * r.total[k]).toFixed(1)).join(' | ')} |`);
for (const cls of ['-hg', 'dual']) {
  const sel = rows.filter((r) => (cls === '-hg' ? r.name.endsWith('-hg') : !r.name.endsWith('-hg')));
  if (!sel.length) continue;
  console.log(`| mean \\|bias\\| ${cls === '-hg' ? 'HG' : 'dual-lobe'} (${sel.length}) | ${keys.map((k) => ((100 * sel.reduce((x, r) => x + Math.abs(r.total[k]), 0)) / sel.length).toFixed(1)).join(' | ')} |`);
}
