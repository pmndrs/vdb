/**
 * Demo 14's `.wvdb` bake worker (G14b-a): downloads an OpenVDB point data grid and bakes it to `.wvdb` with
 * `vdbToWvdb` (the defaults of `pnpm fixtures:points-wvdb`, so the bytes equal that script's file), off the main
 * thread. The hosted site ships `sphere_points.vdb` but no `.wvdb` bake (a derivative file is never shipped): the page
 * bakes it here and streams the result through the same `WvdbStreamReader` path as a downloaded bake. Public API only.
 */
import { vdbToWvdb } from "@pmndrs/vdb/tools";

export interface BakeRequest {
  url: string;
  /** Recorded in the `.wvdb` header as the source file name (the bake script passes `<name>.vdb`). */
  fileName: string;
}

export type BakeMessage =
  | { type: "progress"; stage: "download"; received: number; total: number }
  | { type: "progress"; stage: "bake" }
  | { type: "done"; bytes: Uint8Array; sourceBytes: number }
  | { type: "error"; message: string };

const post = (m: BakeMessage, transfer: Transferable[] = []): void => (self as unknown as Worker).postMessage(m, transfer);

self.onmessage = async (e: MessageEvent<BakeRequest>) => {
  try {
    const r = await fetch(e.data.url);
    if (!r.ok) throw new Error(`fetch ${e.data.url}: ${r.status}`);
    const total = Number(r.headers.get("content-length") ?? 0);
    post({ type: "progress", stage: "download", received: 0, total });
    const source = new Uint8Array(await r.arrayBuffer());
    post({ type: "progress", stage: "bake" });
    const { bytes } = vdbToWvdb(source, { fileName: e.data.fileName });
    post({ type: "done", bytes, sourceBytes: source.byteLength }, [bytes.buffer as ArrayBuffer]);
  } catch (err) {
    post({ type: "error", message: err instanceof Error ? `${err.message}\n${err.stack ?? ""}` : String(err) });
  }
};
