#!/usr/bin/env node
// The hosted examples site's asset set (RELEASING.md section 4).
//
//   node scripts/examples-assets.mjs --out examples/dist/fixtures     copy the set from fixtures/ (or --src)
//   node scripts/examples-assets.mjs --list-packs                     "<tag>\t<asset>" per pinned pack (CI downloads them)
//   node scripts/examples-assets.mjs --from-packs DIR --out D         unpack every pinned pack from DIR/<tag>/<asset> (CI),
//                                                                     verify each sha256 and each group's digest
//   node scripts/examples-assets.mjs --pack [--pack-dir D]            build ONE new pack of the groups no pinned pack
//                                                                     covers (new or changed); never rebuilds a pinned pack
//   node scripts/examples-assets.mjs --check                          validate only (files exist, limits)
//   ... --verify-dir examples/dist                                    also fail if that whole dir is >= the cap
//
// The set is examples/assets.manifest.json: explicit file lists (derived from the demos' fixtureUrl() calls).
// A group with `licensingRows` ships only when every named row of docs/dev/assets-licensing.md is `ok` or
// `accepted` (the owner accepted it with the source or terms recorded as known); otherwise it is skipped and the
// demos fall back to their procedural skies and props, as with `?gallery=0`.
// Fails when a listed file is missing, a file is >= maxFileMB, or the set (or --verify-dir) is >= maxTotalMB.

import { createHash } from "node:crypto";
import { spawnSync } from "node:child_process";
import {
  copyFileSync,
  existsSync,
  linkSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
  createReadStream,
  openSync,
  writeSync,
  closeSync,
  readSync,
} from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const repo = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
export const MANIFEST_PATH = path.join(repo, "examples/assets.manifest.json");
const LICENSING_PATHS = [path.join(repo, "docs/dev/assets-licensing.md")];
const MB = 1024 * 1024;

export function readManifest(file = MANIFEST_PATH) {
  return JSON.parse(readFileSync(file, "utf8"));
}

/** `{ "sky-midday-HDR.jpg": "pending", ... }` from the table rows of docs/dev/assets-licensing.md (first backticked token, last cell). */
export function parseLicensingTable(markdown) {
  const rows = {};
  for (const line of markdown.split("\n")) {
    if (!line.startsWith("|")) continue;
    const cells = line.split("|").slice(1, -1).map((c) => c.trim());
    if (cells.length < 6) continue;
    const key = /`([^`]+)`/.exec(cells[0])?.[1];
    if (key) rows[key] = cells[cells.length - 1].toLowerCase();
  }
  return rows;
}

export function readLicensing() {
  const file = LICENSING_PATHS.find((p) => existsSync(p));
  return file ? parseLicensingTable(readFileSync(file, "utf8")) : {};
}

/** Row statuses that let a group ship: `ok` (source and licence confirmed) and `accepted` (owner decision, terms as recorded). */
export const SHIPPING_STATUSES = new Set(["ok", "accepted"]);

/** The groups that ship: every group without `licensingRows`, and groups whose rows are all `ok` or `accepted`. */
export function shippedGroups(manifest, licensing) {
  const shipped = [];
  const skipped = [];
  for (const g of manifest.groups) {
    const rows = g.licensingRows ?? [];
    const notOk = rows.filter((r) => !SHIPPING_STATUSES.has(licensing[r]));
    if (notOk.length) skipped.push({ group: g, why: `docs/dev/assets-licensing.md: ${notOk.map((r) => `${r} is ${licensing[r] ?? "missing"}`).join(", ")}` });
    else shipped.push(g);
  }
  return { shipped, skipped };
}

function globToRegExp(name) {
  return new RegExp(`^${name.replace(/[.+^${}()|[\]\\]/g, "\\$&").replace(/\*/g, ".*")}$`);
}

/** The group's file paths (relative to fixtures/), globs expanded against `src`; throws on a missing file or a wrong glob count. */
export function groupFiles(group, src) {
  const out = [...group.files];
  for (const { pattern, count } of group.globs ?? []) {
    const dir = path.posix.dirname(pattern);
    const re = globToRegExp(path.posix.basename(pattern));
    const found = existsSync(path.join(src, dir)) ? readdirSync(path.join(src, dir)).filter((n) => re.test(n)).sort() : [];
    if (found.length !== count) throw new Error(`${group.id}: ${pattern} matches ${found.length} files, expected ${count}`);
    for (const n of found) out.push(`${dir}/${n}`);
  }
  return out;
}

/** Resolves the whole set: `{ files: [{ rel, abs, size, group }], skipped, totalBytes }`. Throws on missing files and size limits. */
export function resolveSet({ manifest = readManifest(), src = path.join(repo, "fixtures"), licensing = readLicensing() } = {}) {
  const { shipped, skipped } = shippedGroups(manifest, licensing);
  const files = [];
  const problems = [];
  const seen = new Set();
  for (const g of shipped) {
    for (const rel of groupFiles(g, src)) {
      if (seen.has(rel)) continue;
      seen.add(rel);
      const abs = path.join(src, rel);
      if (!existsSync(abs)) {
        problems.push(`missing: ${rel} (group ${g.id})`);
        continue;
      }
      files.push({ rel, abs, size: statSync(abs).size, group: g.id });
    }
  }
  const totalBytes = files.reduce((s, f) => s + f.size, 0);
  const maxFile = manifest.limits.maxFileMB * MB;
  for (const f of files) if (f.size >= maxFile) problems.push(`${f.rel} is ${(f.size / MB).toFixed(1)} MB, limit ${manifest.limits.maxFileMB} MB`);
  if (totalBytes >= manifest.limits.maxTotalMB * MB) problems.push(`asset set is ${(totalBytes / MB).toFixed(0)} MB, limit ${manifest.limits.maxTotalMB} MB`);
  if (problems.length) throw new Error(`examples assets:\n  ${problems.join("\n  ")}`);
  files.sort((a, b) => (a.rel < b.rel ? -1 : 1));
  return { files, skipped, totalBytes };
}

export function dirBytes(dir) {
  let total = 0;
  for (const e of readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, e.name);
    total += e.isDirectory() ? dirBytes(p) : statSync(p).size;
  }
  return total;
}

// --- incremental packs --------------------------------------------------------------------------------------------
// release.packs: [{ tag, asset, sha256, groups: { <group id>: <group digest> } }]. A pack is uploaded once and never
// replaced; each shipped group lives in exactly one pack. A group's digest covers its files' names, sizes and
// sha256, so a group edited after its pack was pinned no longer matches and needs a new pack.

/** sha256 over the group's `<file sha256> <size> <path>` lines (sorted by path), files read from `src`. */
export function groupDigest(group, src) {
  const lines = groupFiles(group, src)
    .slice()
    .sort()
    .map((rel) => {
      const abs = path.join(src, rel);
      if (!existsSync(abs)) throw new Error(`missing: ${rel} (group ${group.id})`);
      return `${createHash("sha256").update(readFileSync(abs)).digest("hex")} ${statSync(abs).size} ${rel}\n`;
    });
  return createHash("sha256").update(lines.join("")).digest("hex");
}

export function packsOf(manifest) {
  return manifest.release?.packs ?? [];
}

/**
 * Problems with the pins (empty when valid), given the groups that ship: a shipped group in no pack or in two, a pack
 * naming an unknown group, a duplicate tag, a pack without its sha256. `digests` (id -> current digest, optional)
 * adds: a group whose files changed since its pack was pinned.
 */
export function validatePacks(manifest, shipped, digests) {
  const problems = [];
  const known = new Set(manifest.groups.map((g) => g.id));
  const owner = new Map();
  const tags = new Set();
  const hex = /^[0-9a-f]{64}$/;
  for (const p of packsOf(manifest)) {
    if (!p.tag || !p.asset) problems.push(`a pack needs tag and asset: ${JSON.stringify(p)}`);
    if (tags.has(p.tag)) problems.push(`two packs use the tag ${p.tag}: a release is never re-uploaded, give a new pack a new tag`);
    tags.add(p.tag);
    if (!hex.test(p.sha256 ?? "")) problems.push(`pack ${p.tag}: sha256 missing or not 64 hex digits`);
    for (const [id, digest] of Object.entries(p.groups ?? {})) {
      if (!known.has(id)) problems.push(`pack ${p.tag} lists unknown group ${id}`);
      if (!hex.test(digest)) problems.push(`pack ${p.tag}: group ${id} digest missing or not 64 hex digits`);
      if (owner.has(id)) problems.push(`group ${id} is in two packs (${owner.get(id)} and ${p.tag}): move it, do not copy it`);
      else owner.set(id, p.tag);
    }
  }
  for (const g of shipped) {
    const tag = owner.get(g.id);
    if (!tag) problems.push(`group ${g.id} ships but is in no pack: run --pack and pin the new pack`);
    else if (digests?.[g.id] && digests[g.id] !== packsOf(manifest).find((p) => p.tag === tag).groups[g.id])
      problems.push(`group ${g.id} changed after pack ${tag} was pinned: run --pack, pin the new pack and remove ${g.id} from ${tag}.groups`);
  }
  return problems;
}

/** Groups to pack: shipped groups whose pinned digest is missing or differs from `digests`. */
export function groupsToPack(manifest, shipped, digests) {
  const pinned = new Map();
  for (const p of packsOf(manifest)) for (const [id, d] of Object.entries(p.groups ?? {})) pinned.set(id, d);
  return shipped.filter((g) => pinned.get(g.id) !== digests[g.id]);
}

/** The next release tag: `examples-assets-v<N+1>` from the highest numeric suffix among the pinned tags. */
export function nextPackTag(manifest) {
  const n = packsOf(manifest).map((p) => Number(/-v(\d+)$/.exec(p.tag)?.[1] ?? 0));
  return `examples-assets-v${Math.max(0, ...n) + 1}`;
}

/** Unpack every pinned pack from `<dir>/<tag>/<asset>` into `out`: verify sha256s and group digests, then every shipped fixture. */
export async function unpackPacks({ manifest, licensing, dir, out, log = console.log }) {
  const { shipped } = shippedGroups(manifest, licensing);
  const bad = validatePacks(manifest, shipped);
  if (bad.length) throw new Error(`examples assets:\n  ${bad.join("\n  ")}`);
  if (!packsOf(manifest).length) throw new Error("no packs pinned in examples/assets.manifest.json release.packs");
  rmSync(out, { recursive: true, force: true });
  mkdirSync(out, { recursive: true });
  const byId = new Map(manifest.groups.map((g) => [g.id, g]));
  const problems = [];
  for (const p of packsOf(manifest)) {
    const file = path.join(dir, p.tag, p.asset);
    if (!existsSync(file)) {
      problems.push(`pack ${p.tag}: ${file} not downloaded (it provides ${Object.keys(p.groups).join(", ")})`);
      continue;
    }
    const got = await sha256File(file);
    if (got !== p.sha256) {
      problems.push(`pack ${p.tag} sha256 mismatch:\n    got  ${got}\n    want ${p.sha256}`);
      continue;
    }
    const tmp = path.join(path.dirname(out), `.${path.basename(out)}-pack-${p.tag}`);
    rmSync(tmp, { recursive: true, force: true });
    mkdirSync(tmp, { recursive: true });
    const r = spawnSync("tar", ["-xf", path.resolve(file), "-C", tmp], { stdio: "inherit" });
    if (r.status !== 0) {
      problems.push(`pack ${p.tag}: tar -xf failed`);
      continue;
    }
    // Take only the files of the groups this pack provides: a group moved to a newer pack is ignored in the older tar.
    let n = 0;
    for (const [id, digest] of Object.entries(p.groups)) {
      if (!shipped.some((g) => g.id === id)) continue;
      try {
        if (groupDigest(byId.get(id), tmp) !== digest) {
          problems.push(`pack ${p.tag}: group ${id} does not match its pinned digest`);
          continue;
        }
        for (const rel of groupFiles(byId.get(id), tmp)) {
          const dest = path.join(out, rel);
          mkdirSync(path.dirname(dest), { recursive: true });
          copyFileSync(path.join(tmp, rel), dest);
          n++;
        }
      } catch (e) {
        problems.push(`pack ${p.tag}: group ${id}: ${e.message}`);
      }
    }
    rmSync(tmp, { recursive: true, force: true });
    log(`examples assets: pack ${p.tag} (${got.slice(0, 12)}): ${n} files`);
  }
  if (problems.length) throw new Error(`examples assets:\n  ${problems.join("\n  ")}`);
  const set = resolveSet({ manifest, src: out, licensing });
  log(`examples assets: ${set.files.length} files, ${(set.totalBytes / MB).toFixed(1)} MB from ${packsOf(manifest).length} pack(s)`);
  return set;
}

function copySet(files, out) {
  for (const f of files) {
    const dest = path.join(out, f.rel);
    mkdirSync(path.dirname(dest), { recursive: true });
    copyFileSync(f.abs, dest);
  }
}

// --- a deterministic ustar writer (sorted names, mtime 0, uid/gid 0) -------------------------------------------

function tarHeader(name, size) {
  const h = Buffer.alloc(512);
  let prefix = "";
  let base = name;
  if (Buffer.byteLength(name) > 100) {
    const i = name.lastIndexOf("/", 155);
    if (i < 0 || Buffer.byteLength(name) - i - 1 > 100) throw new Error(`tar: path too long: ${name}`);
    prefix = name.slice(0, i);
    base = name.slice(i + 1);
  }
  h.write(base, 0, "utf8");
  h.write("0000644\0", 100);
  h.write("0000000\0", 108);
  h.write("0000000\0", 116);
  h.write(`${size.toString(8).padStart(11, "0")}\0`, 124);
  h.write(`${"0".padStart(11, "0")}\0`, 136);
  h.write("        ", 148); // checksum placeholder (spaces)
  h.write("0", 156);
  h.write("ustar\0", 257);
  h.write("00", 263);
  h.write(prefix, 345, "utf8");
  let sum = 0;
  for (const b of h) sum += b;
  h.write(`${sum.toString(8).padStart(6, "0")}\0 `, 148);
  return h;
}

export function writeTar(files, outFile) {
  const fd = openSync(outFile, "w");
  const hash = createHash("sha256");
  const put = (buf) => {
    writeSync(fd, buf);
    hash.update(buf);
  };
  try {
    for (const f of files) {
      put(tarHeader(f.rel, f.size));
      const rd = openSync(f.abs, "r");
      const chunk = Buffer.alloc(4 * MB);
      let left = f.size;
      while (left > 0) {
        const n = readSync(rd, chunk, 0, Math.min(chunk.length, left), null);
        if (n <= 0) throw new Error(`short read: ${f.abs}`);
        put(chunk.subarray(0, n));
        left -= n;
      }
      closeSync(rd);
      const pad = (512 - (f.size % 512)) % 512;
      if (pad) put(Buffer.alloc(pad));
    }
    put(Buffer.alloc(1024));
  } finally {
    closeSync(fd);
  }
  return hash.digest("hex");
}

export function sha256File(file) {
  return new Promise((resolve, reject) => {
    const h = createHash("sha256");
    createReadStream(file).on("data", (d) => h.update(d)).on("end", () => resolve(h.digest("hex"))).on("error", reject);
  });
}

// --- the attribution page rows (also used by examples/vite.config.ts) -------------------------------------------

const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

/** HTML `<li>` entries for every shipped group: title, author, source, licence or terms (linked), the credit line and the "modified" note. */
export function renderAttribution(manifest = readManifest(), licensing = readLicensing()) {
  const { shipped } = shippedGroups(manifest, licensing);
  return shipped
    .map((g) => {
      const demos = (g.usedBy ?? []).map((n) => String(n).padStart(2, "0")).join(", ");
      const source = g.source ? `<a href="${esc(g.source)}" rel="noopener">${esc(g.source)}</a>${g.sourceNote ? ` (${esc(g.sourceNote)})` : ""}` : esc(g.sourceNote ?? "");
      const licence = g.licenceUrl ? `<a href="${esc(g.licenceUrl)}" rel="license noopener">${esc(g.licence)}</a>` : esc(g.licence);
      return (
        `<li data-asset-group="${esc(g.id)}"><strong>${esc(g.title)}</strong>` +
        `<dl><dt>Author</dt><dd>${esc(g.author)}</dd><dt>Source</dt><dd>${source}</dd><dt>Licence</dt><dd>${licence}</dd>` +
        (g.credit ? `<dt>Credit</dt><dd>${esc(g.credit)}</dd>` : "") +
        (g.terms ? `<dt>Terms</dt><dd>${esc(g.terms)}</dd>` : "") +
        (g.modified ? `<dt>Changes</dt><dd>${esc(g.modified)}</dd>` : "") +
        `<dt>Used by demos</dt><dd>${esc(demos)}</dd></dl></li>`
      );
    })
    .join("\n");
}

// --- cli ---------------------------------------------------------------------------------------------------------

function arg(name, argv) {
  const i = argv.indexOf(name);
  return i >= 0 ? argv[i + 1] : undefined;
}

async function main(argv) {
  const manifest = readManifest();
  const licensing = readLicensing();
  const out = arg("--out", argv);
  const verifyDir = arg("--verify-dir", argv);
  const fromPacks = arg("--from-packs", argv);
  const src = arg("--src", argv) ? path.resolve(arg("--src", argv)) : path.join(repo, "fixtures");

  if (argv.includes("--list-packs")) {
    for (const p of packsOf(manifest)) console.log(`${p.tag}\t${p.asset}`);
    return;
  }
  if (fromPacks) {
    if (!out) throw new Error("--from-packs needs --out <dir>");
    await unpackPacks({ manifest, licensing, dir: path.resolve(fromPacks), out });
  } else {
    const set = resolveSet({ manifest, src, licensing });
    console.log(`examples assets: ${set.files.length} files, ${(set.totalBytes / MB).toFixed(1)} MB`);
    for (const s of set.skipped) console.log(`  skipped group ${s.group.id}: ${s.why}`);
    if (argv.includes("--pack")) {
      const { shipped } = shippedGroups(manifest, licensing);
      const digests = Object.fromEntries(shipped.map((g) => [g.id, groupDigest(g, src)]));
      const todo = groupsToPack(manifest, shipped, digests);
      const clash = validatePacks(manifest, shipped).filter((p) => !/in no pack/.test(p));
      if (clash.length) throw new Error(`examples assets:\n  ${clash.join("\n  ")}`);
      if (!todo.length) {
        console.log("nothing to pack: every shipped group is covered by a pinned pack with the same digest. No upload needed.");
        return;
      }
      const files = [...new Set(todo.flatMap((g) => groupFiles(g, src)))]
        .sort()
        .map((rel) => ({ rel, abs: path.join(src, rel), size: statSync(path.join(src, rel)).size }));
      const dir = path.resolve(arg("--pack-dir", argv) ?? path.join(repo, "artifacts/examples-assets"));
      rmSync(dir, { recursive: true, force: true });
      mkdirSync(dir, { recursive: true });
      const tag = nextPackTag(manifest);
      const asset = "examples-assets.tar";
      const tmp = path.join(dir, asset);
      const sha = writeTar(files, tmp);
      writeFileSync(path.join(dir, "SHA256"), `${sha}  ${asset}\n`);
      console.log(`packed ${todo.length} group(s) (${todo.map((g) => g.id).join(", ")}): ${path.relative(repo, tmp)}, ${(statSync(tmp).size / MB).toFixed(1)} MB`);
      console.log(`\nOwner, in order (pinned packs are never re-uploaded; this is the only upload):`);
      console.log(`  1. Create release ${tag} on ${manifest.release.repo} and attach ${path.relative(repo, tmp)} as ${asset}.`);
      console.log(`  2. Add this to release.packs in examples/assets.manifest.json:`);
      console.log(JSON.stringify({ tag, asset, sha256: sha, groups: Object.fromEntries(todo.map((g) => [g.id, digests[g.id]])) }, null, 2).replace(/^/gm, "     "));
      for (const g of todo) {
        const old = packsOf(manifest).find((p) => g.id in (p.groups ?? {}));
        if (old) console.log(`  3. Remove "${g.id}" from ${old.tag}.groups (it changed; the old tarball keeps stale bytes that are now ignored).`);
      }
      console.log(`  Then run this script with --check and push: pages.yml fails until release ${tag} exists.`);
    } else if (argv.includes("--check")) {
      const { shipped } = shippedGroups(manifest, licensing);
      const problems = validatePacks(manifest, shipped, Object.fromEntries(shipped.map((g) => [g.id, groupDigest(g, src)])));
      if (problems.length) throw new Error(`examples assets (pins):\n  ${problems.join("\n  ")}`);
      console.log(`pins ok: ${shipped.length} groups in ${packsOf(manifest).length} pack(s)`);
    } else if (out) {
      rmSync(out, { recursive: true, force: true });
      copySet(set.files, out);
      console.log(`copied to ${path.relative(repo, path.resolve(out))}`);
    }
  }

  if (verifyDir) {
    const total = dirBytes(verifyDir);
    console.log(`examples site: ${(total / MB).toFixed(1)} MB in ${path.relative(repo, path.resolve(verifyDir))}`);
    if (total >= manifest.limits.maxTotalMB * MB) throw new Error(`examples site is ${(total / MB).toFixed(0)} MB, limit ${manifest.limits.maxTotalMB} MB (GitHub Pages: 1 GB)`);
    const big = [];
    (function walk(d) {
      for (const e of readdirSync(d, { withFileTypes: true })) {
        const p = path.join(d, e.name);
        if (e.isDirectory()) walk(p);
        else if (statSync(p).size >= manifest.limits.maxFileMB * MB) big.push(p);
      }
    })(verifyDir);
    if (big.length) throw new Error(`files >= ${manifest.limits.maxFileMB} MB in the site:\n  ${big.join("\n  ")}`);
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main(process.argv.slice(2)).catch((err) => {
    console.error(String(err instanceof Error ? err.message : err));
    process.exit(1);
  });
}
