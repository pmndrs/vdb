import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

// EX1f: demo 18 is the path tracer people will copy from, so it must be written against the public API only.
// Its own modules (and the shared demo helpers they reach) import `@pmndrs/vdb` and `@pmndrs/vdb/tools`, never a
// package source path, an `internal.ts`, three.js or the three half of the gallery shell.

const repo = fileURLToPath(new URL("../../", import.meta.url));
const entry = path.join(repo, "examples/src/demos/18-path-traced-cloud/main.ts");

/** Static and dynamic import/export specifiers (same shapes as demo-08-imports.test.ts). */
function specifiers(source: string): string[] {
  const noComments = source.replace(/\/\*[\s\S]*?\*\//g, "").replace(/(^|[^:])\/\/.*$/gm, "$1");
  const patterns = [
    /\b(?:import|export)\s+(?:type\s+)?(?:[\w*${}\s,]+?\s+from\s+)?["']([^"']+)["']/g,
    /\bimport\s*\(\s*["'`]([^"'`$]+)["'`]\s*\)/g,
  ];
  const found: string[] = [];
  for (const re of patterns) for (const m of noComments.matchAll(re)) found.push(m[1]!.split("?")[0]!);
  return found;
}

/** The demo's own module graph: relative imports only (package entry points are leaves). */
function demoGraph(start: string): { files: string[]; bare: string[] } {
  const files = new Set<string>();
  const bare = new Set<string>();
  const queue = [start];
  while (queue.length > 0) {
    const file = queue.pop()!;
    if (files.has(file)) continue;
    files.add(file);
    for (const spec of specifiers(readFileSync(file, "utf8"))) {
      if (!spec.startsWith(".")) {
        bare.add(spec);
        continue;
      }
      const base = path.resolve(path.dirname(file), spec);
      const hit = [base, base.replace(/\.js$/, ".ts"), `${base}.ts`].find((c) => existsSync(c) && c.endsWith(".ts"));
      if (!hit) throw new Error(`cannot resolve ${spec} from ${path.relative(repo, file)}`);
      queue.push(hit);
    }
  }
  return { files: [...files].map((f) => path.relative(repo, f)).sort(), bare: [...bare].sort() };
}

describe("demo 18 import graph (EX1f: public API only, no three)", () => {
  const { files, bare } = demoGraph(entry);

  it("walks the demo's own files and the engine-free gallery UI", () => {
    for (const f of ["checks.ts", "presenter.ts", "shader.ts", "tracer.ts"]) expect(files).toContain(`examples/src/demos/18-path-traced-cloud/${f}`);
    expect(files).toContain("examples/src/demos/showcase-ui.ts");
    expect(files).toContain("examples/src/demos/webgpu-gate.ts");
  });

  it("stays inside the demos folder: no package source path, no internal.ts", () => {
    expect(files.filter((f) => !f.startsWith("examples/src/demos/"))).toEqual([]);
    expect(files.filter((f) => f.includes("internal"))).toEqual([]);
    expect(files).not.toContain("examples/src/demos/showcase-shell.ts");
  });

  it("imports only the core and the tools", () => {
    expect(bare).toEqual(["@pmndrs/vdb", "@pmndrs/vdb/tools"]);
  });

  it("uses the majorant profile through public names", () => {
    const text = files.map((f) => readFileSync(path.join(repo, f), "utf8")).join("\n");
    // EX1f-c: the walk and the trackers come from the module's helpers; the checks run their public CPU twins.
    for (const name of ["buildMajorant", "setValueMax", "vdbValueRange", "vdbMajorantInitWorld", "vdbMajorantInitGlobal", "vdbDeltaTrack", "vdbRatioTrack", "vdbModuleWgsl", "vdbModuleEntries", "vdbCheckModule", "vdbSampleTrilinearCpu", "vdbBrickMajorant"]) expect(text, name).toContain(name);
    expect(text).toMatch(/profile: "majorant"/);
    // ...so the demo has no loop of its own over the walk's segments.
    expect(text).not.toContain("vdbMajorantNext");
  });
});
