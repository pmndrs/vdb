import { NVDB_SUPPORTED_GRID_TYPES, WVDB_SUPPORTED_VERSIONS } from "@pmndrs/vdb/tools";

// The cards' thumbnails (hardware captures, scripts/examples-thumbnails.mjs) are an extra: a card whose image fails
// to load drops the picture and reads as it did without one.
for (const img of document.querySelectorAll<HTMLImageElement>(".demos .thumb img")) {
  const drop = (): void => img.closest(".thumb")?.remove();
  if (img.complete && img.naturalWidth === 0) drop();
  else img.addEventListener("error", drop, { once: true });
}

// The home page's WebGPU report: says whether this browser can run the demos (they need WebGPU), and proves the
// workspace wiring (a TS import from the package) for the e2e smoke test. Headless CI often has no adapter.
const report = document.querySelector<HTMLDivElement>("#webgpu-report");
if (!report) throw new Error("missing #webgpu-report element");

function line(text: string): void {
  const p = document.createElement("p");
  p.textContent = text;
  report!.appendChild(p);
}

report.textContent = "";

if (!navigator.gpu) {
  line("WebGPU is not available in this browser: the demos will show a notice instead of running. Try a current Chrome, Edge or Safari.");
  report.dataset["webgpu"] = "unavailable";
} else {
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      line("WebGPU: the API is present, but no adapter was returned (a headless or software-only environment?).");
      report.dataset["webgpu"] = "no-adapter";
    } else {
      const max = adapter.limits.maxStorageBufferBindingSize;
      line(
        `WebGPU: ready. This adapter binds storage buffers up to ${(max / (1024 * 1024)).toFixed(0)} MiB ` +
          `(a grid pool is one storage buffer; the demos ask for the adapter's limit instead of the 128 MiB default).`,
      );
      report.dataset["webgpu"] = "ok";
    }
  } catch (err) {
    line(`WebGPU: adapter request failed — ${String(err)}`);
    report.dataset["webgpu"] = "error";
  }
}

line(
  `workspace ok — @pmndrs/vdb/tools reads .nvdb grid types ${NVDB_SUPPORTED_GRID_TYPES.join(", ")} ` +
    `and .wvdb versions ${WVDB_SUPPORTED_VERSIONS.join(", ")}.`,
);
