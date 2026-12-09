import { existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { describe, expect, it } from "vitest";
// @ts-expect-error plain .mjs without types
import { groupDigest, groupsToPack, nextPackTag, packsOf, readLicensing, readManifest, shippedGroups, unpackPacks, validatePacks, writeTar } from "../../scripts/examples-assets.mjs";

// Incremental asset packs (RELEASING.md section 4): each shipped group lives in exactly one pinned pack.

type G = { id: string; files: string[] };
const mk = () => mkdtempSync(path.join(tmpdir(), "ex-packs-"));
const put = (dir: string, rel: string, text: string) => {
  mkdirSync(path.dirname(path.join(dir, rel)), { recursive: true });
  writeFileSync(path.join(dir, rel), text);
};
const base = (groups: G[], packs: unknown[]) => ({ limits: { maxFileMB: 1, maxTotalMB: 2 }, release: { repo: "o/r", packs }, groups });

/** Packs `groups` of `src` into <dl>/<tag>/examples-assets.tar and returns the manifest entry. */
function pack(src: string, dl: string, tag: string, groups: G[]) {
  const files = groups
    .flatMap((g) => g.files)
    .map((rel) => ({ rel, abs: path.join(src, rel), size: readFileSync(path.join(src, rel)).length }));
  mkdirSync(path.join(dl, tag), { recursive: true });
  const sha256 = writeTar(files, path.join(dl, tag, "examples-assets.tar"));
  return { tag, asset: "examples-assets.tar", sha256, groups: Object.fromEntries(groups.map((g) => [g.id, groupDigest(g, src)])) as Record<string, string> };
}

const A: G = { id: "a", files: ["a.bin"] };
const B: G = { id: "b", files: ["b.bin"] };

describe("incremental asset packs", () => {
  it("the repository manifest pins every shipped group in exactly one pack", () => {
    const manifest = readManifest();
    const { shipped } = shippedGroups(manifest, readLicensing());
    expect(validatePacks(manifest, shipped)).toEqual([]);
    const packs = packsOf(manifest);
    expect(packs).toContainEqual(expect.objectContaining({ tag: "examples-assets-v3", asset: "examples-assets.tar", sha256: "2bd0eb3688e6cbc1aed0c178f2f68d9338d917e1886766c973283a0b93249267" }));
    expect(packs).toContainEqual(expect.objectContaining({ tag: "examples-assets-v4", asset: "examples-assets.tar", sha256: "cd2771324e622d354cb57331e1dc7b22884c4e7d7ec1533457ded70af5916626", groups: { "gallery-car": expect.any(String) } }));
    expect(nextPackTag(manifest)).toBe("examples-assets-v5");
  });

  it("validatePacks reports a group in no pack, in two, an unknown id, a repeated tag and a bad sha", () => {
    const h = "0".repeat(64);
    const ok = { tag: "t1", asset: "x.tar", sha256: h, groups: { a: h } };
    expect(validatePacks(base([A, B], [ok]), [A, B]).join("\n")).toMatch(/group b ships but is in no pack/);
    expect(validatePacks(base([A, B], [ok, { ...ok, tag: "t2" }]), [A]).join("\n")).toMatch(/group a is in two packs/);
    expect(validatePacks(base([A], [{ ...ok, groups: { a: h, zz: h } }]), [A]).join("\n")).toMatch(/unknown group zz/);
    expect(validatePacks(base([A], [ok, { ...ok, groups: {} }]), [A]).join("\n")).toMatch(/two packs use the tag t1/);
    expect(validatePacks(base([A], [{ ...ok, sha256: "abc" }]), [A]).join("\n")).toMatch(/sha256 missing/);
    expect(validatePacks(base([A, B], [{ ...ok, groups: { a: h, b: h } }]), [A, B])).toEqual([]);
  });

  it("a group edited after its pack was pinned is detected and goes to a new pack", () => {
    const src = mk();
    put(src, "a.bin", "one");
    put(src, "b.bin", "two");
    const manifest = base([A, B], [pack(src, mk(), "examples-assets-v1", [A, B])]);
    const digests = () => ({ a: groupDigest(A, src), b: groupDigest(B, src) });
    expect(validatePacks(manifest, [A, B], digests())).toEqual([]);
    expect(groupsToPack(manifest, [A, B], digests())).toEqual([]);
    put(src, "b.bin", "two, edited");
    expect(validatePacks(manifest, [A, B], digests()).join("\n")).toMatch(/group b changed after pack examples-assets-v1 was pinned/);
    expect(groupsToPack(manifest, [A, B], digests()).map((g: G) => g.id)).toEqual(["b"]);
    put(src, "b.bin", "two");
    expect(groupsToPack(manifest, [A, B], digests())).toEqual([]);
    // the file list is part of the digest, not only the bytes
    expect(groupDigest({ id: "b", files: ["b.bin", "a.bin"] }, src)).not.toBe(groupDigest(B, src));
    expect(nextPackTag(manifest)).toBe("examples-assets-v2");
  });

  it("unpacks every pack, ignores a group moved to a newer pack, and fails naming what is wrong", async () => {
    const src = mk();
    put(src, "a.bin", "one");
    put(src, "b.bin", "two");
    const dl = mk();
    const v1 = pack(src, dl, "examples-assets-v1", [A, B]);
    put(src, "b.bin", "two, edited");
    const v2 = pack(src, dl, "examples-assets-v2", [B]);
    const manifest = base([A, B], [{ ...v1, groups: { a: v1.groups.a } }, v2]);
    const out = path.join(mk(), "fixtures");
    const run = (over: object) => unpackPacks({ manifest, licensing: {}, dir: dl, out: path.join(mk(), "f"), log: () => {}, ...over });

    await unpackPacks({ manifest, licensing: {}, dir: dl, out, log: () => {} });
    expect(readFileSync(path.join(out, "a.bin"), "utf8")).toBe("one");
    expect(readFileSync(path.join(out, "b.bin"), "utf8")).toBe("two, edited"); // v1's stale b is not taken
    expect(existsSync(path.join(path.dirname(out), ".fixtures-pack-examples-assets-v1"))).toBe(false);

    await expect(run({ dir: mk() })).rejects.toThrow(/pack examples-assets-v1: .* not downloaded \(it provides a\)/);
    // a digest that does not match the unpacked group (a group changed without a new pack)
    const stale = { ...manifest, release: { repo: "o/r", packs: [{ ...v1, groups: { a: "f".repeat(64) } }, v2] } };
    await expect(run({ manifest: stale })).rejects.toThrow(/group a does not match its pinned digest/);
    // a tarball that is not the pinned one
    const dl2 = mk();
    put(dl2, "examples-assets-v1/examples-assets.tar", "junk");
    await expect(run({ dir: dl2 })).rejects.toThrow(/pack examples-assets-v1 sha256 mismatch/);
    // a shipped group no pack covers
    await expect(run({ manifest: base([A, B], [v2]) })).rejects.toThrow(/group a ships but is in no pack/);
  });
});
