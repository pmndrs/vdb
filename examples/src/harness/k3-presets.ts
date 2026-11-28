/**
 * K3.9: the named presets of the WDAS quarter-cloud gate (sparse source, 1080p). ONE table, read by `k3-timing.ts`
 * (`?preset=<name>`; an explicit query parameter still wins), by `e2e/k3-9-wdas.spec.ts` (goldens) and by
 * `scripts/k3/k3-9-ab.mjs` (the A/B image record). Values are harness query parameters, so a preset is nothing but a
 * query string; no library API (D32).
 *
 * - `k3.9-his`: his demo's froxel and step defaults (512 x 512 x 24 froxels, 32 sub-steps, 32 shadow steps, 64^3 shadow
 *   grid) at 1920 x 1080, the sparse source with the shipped defaults (`lod=pyramid`, `hdda=1`, level-0 sampling as the
 *   source chooses). The preset the 60 fps gate is read against first.
 * - `k3.9-fast`: the cheaper candidate, the analogue of v1's `stepSize=4, shadowSteps=4` (103.96 fps on hardware, R2):
 *   a quarter of the froxels, half the sub-steps, a quarter of the shadow steps. Which of the two meets the gate is a
 *   timing result for the quiet machine.
 *
 * `lighting` (`volume` | `frame`) is not part of a preset: the gate holds per lighting mode.
 */
export const K3_9_BASE = { asset: "wdas", source: "sparse", w: "1920", h: "1080", lod: "pyramid", hdda: "1" } as const;

export const K3_PRESETS: Record<string, Record<string, string>> = {
  "k3.9-his": { ...K3_9_BASE, froxels: "512x512x24", substeps: "32", shadowSteps: "32", shadowRes: "64" },
  "k3.9-fast": { ...K3_9_BASE, froxels: "256x256x24", substeps: "16", shadowSteps: "8", shadowRes: "64" },
};

/** The query's own parameters, with the `?preset=` table underneath: an explicit parameter wins. */
export function withPreset(search: URLSearchParams): URLSearchParams {
  const name = search.get("preset");
  if (!name) return search;
  const preset = K3_PRESETS[name];
  if (!preset) throw new Error(`unknown ?preset=${name} (${Object.keys(K3_PRESETS).join(", ")})`);
  const out = new URLSearchParams(search);
  for (const [k, v] of Object.entries(preset)) if (!out.has(k)) out.set(k, v);
  return out;
}
