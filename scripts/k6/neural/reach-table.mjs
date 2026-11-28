// K6.Nb: the 'neural' row of several reference-report.mjs runs side by side (one column per run: a grid side, a reach, a
// network), per group "luminance bias / median relative error" (%) against the multiple-scattering reference, then the
// mean |bias| and mean median over the groups every run has. Our code (MIT).
// Run: node scripts/k6/neural/reach-table.mjs <label>=<report.json> [<label>=<report.json> ...] [--rows=<regex>]
import { readFileSync } from 'node:fs';

const rowTest = new RegExp(process.argv.find((a) => a.startsWith('--rows='))?.slice(7) ?? 'neural', 'i');
const runs = process.argv
  .slice(2)
  .filter((a) => !a.startsWith('--'))
  .map((a) => {
    const [label, file] = a.split('=');
    return { label, report: JSON.parse(readFileSync(file, 'utf8')) };
  });
const pct = (v) => (100 * v).toFixed(1);
const keys = [...new Set(runs.flatMap((r) => r.report.groups.map((g) => g.key)))];
const lines = [`| group | ${runs.map((r) => `${r.label} bias / median`).join(' | ')} |`, `|---|${runs.map(() => '---|').join('')}`];
const sums = runs.map(() => ({ bias: 0, median: 0, n: 0 }));
let shared = 0;

for (const key of keys) {
  const found = runs.map((r) => r.report.groups.find((g) => g.key === key)?.rows.find((row) => row.kind === 'core' && rowTest.test(row.label) && row.vsFull)?.vsFull ?? null);
  lines.push(`| ${key} | ${found.map((v) => (v ? `${pct(v.lumBias)} / ${pct(v.medianRelLum)}` : '-')).join(' | ')} |`);
  if (found.every(Boolean)) {
    shared++;
    found.forEach((v, i) => {
      sums[i].bias += Math.abs(v.lumBias);
      sums[i].median += v.medianRelLum;
      sums[i].n++;
    });
  }
}

lines.push('', `mean |bias| / mean median over the ${shared} groups every run has: ${runs.map((r, i) => `${r.label} ${pct(sums[i].bias / sums[i].n)} / ${pct(sums[i].median / sums[i].n)}`).join(', ')}`);
console.log(lines.join('\n'));
