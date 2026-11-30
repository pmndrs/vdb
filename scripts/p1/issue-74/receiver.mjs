// P1.18 (issue #74): capture pmndrs/pathtracer's megakernel and its buffers, to replay them outside the pathtracer.
//
// The megakernel with `volumes.outputs`, one accessor per ray segment and the lean reader's `cache: 'lowerLeaf'` renders
// wrong on Apple Metal (docs/archive/handoffs/P1-18.md). This receiver and `pathtracer-hook.ts.txt` take the kernel's
// WGSL and the contents of its seven buffers out of the pathtracer's bench page; `replay.html` then runs them alone.
//
//   1. Work in a COPY of the pathtracer checkout (branch `nanovdb-grid-source`); point its
//      `bench/node_modules/@pmndrs/vdb` at a built copy of this repo's `packages/vdb`.
//   2. Paste `pathtracer-hook.ts.txt` after the imports of the copy's `bench/pages/competitor.ts`.
//   3. `node scripts/p1/issue-74/receiver.mjs <dir>` (listens on 127.0.0.1:6034; writes into <dir>).
//      `echo cap > <dir>/tag.txt` turns the buffer capture on (any other tag: only the WGSL is saved).
//   4. In the copy: `node bench/adapters/matrix.ts --renderers pt-megakernel --scenes vol-vdb-smoke --spp 64
//      --load-wait 0 --name cap --extra pt_grid_source=nanovdb,pt_volume_majorant=brick,pt_volume_outputs=1,pt_nvdb_cache=lowerLeaf`
//      (the run itself reports FAILED with the capture on; the files are written).
//   5. Copy `<dir>/cap/cap/g*.bin` (not g2b1.bin, the empty accumulator) and `<dir>/wgsl/cap-0.wgsl` as `kernel.wgsl`
//      next to `replay.html`, serve the folder over http://localhost and open it in Chrome on a Mac.
//
// `<dir>/patches.json` (`[{ "find": "...", "replace": "...", "all": true }]`) is applied to every shader module the
// page compiles: a way to bisect the kernel's text in place. A patch that matches nothing is noted in `<dir>/notes.log`.
//
//   GET  /patches       the JSON array in patches.json
//   GET  /tag           tag.txt
//   POST /wgsl          a module's (patched) code -> wgsl/<tag>-<n>.wgsl
//   POST /note          a line -> notes.log
//   POST /buf?name=<n>  a binary body -> cap/<tag>/<n>
import { createServer } from "node:http";
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";

const dir = resolve(process.argv[2] ?? ".");
mkdirSync(`${dir}/wgsl`, { recursive: true });
let n = 0;
createServer((req, res) => {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Headers", "*");
  res.setHeader("Access-Control-Allow-Private-Network", "true");
  if (req.method === "OPTIONS") return res.end();
  const tag = existsSync(`${dir}/tag.txt`) ? readFileSync(`${dir}/tag.txt`, "utf8").trim() : "x";
  if (req.url === "/patches") {
    res.setHeader("content-type", "application/json");
    return res.end(existsSync(`${dir}/patches.json`) ? readFileSync(`${dir}/patches.json`) : "[]");
  }
  if (req.url === "/tag") return res.end(tag);
  const chunks = [];
  req.on("data", (c) => chunks.push(c));
  req.on("end", () => {
    const body = Buffer.concat(chunks);
    if (req.url === "/wgsl") writeFileSync(`${dir}/wgsl/${tag}-${n++}.wgsl`, body);
    else if (req.url?.startsWith("/buf?name=")) {
      mkdirSync(`${dir}/cap/${tag}`, { recursive: true });
      writeFileSync(`${dir}/cap/${tag}/${decodeURIComponent(req.url.slice(10)).replace(/[^\w.-]/g, "_")}`, body);
    } else appendFileSync(`${dir}/notes.log`, `${tag}: ${body}\n`);
    res.end("ok");
  });
}).listen(6034, "127.0.0.1", () => console.log(`issue-74 receiver on http://127.0.0.1:6034, writing into ${dir}`));
