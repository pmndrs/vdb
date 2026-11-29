/**
 * Where demo 18's present pass draws: the canvas's WebGPU context (`direct`), or a texture that is copied back and
 * put on a 2D canvas (`readback`: headless SwiftShader has no WebGPU canvas, so the e2e uses it).
 */
export interface Presenter {
  readonly format: GPUTextureFormat;
  /** Sizes the canvas to its CSS box and returns its size in device pixels. */
  resize(): { width: number; height: number };
  /** The view this frame's present pass draws into. */
  view(): GPUTextureView;
  /** Readback: records the copy of the drawn texture. Call after the present pass. */
  afterPass(encoder: GPUCommandEncoder): void;
  /** Readback: maps the copy and puts it on the canvas. Call after the submit. */
  show(): Promise<void>;
  /** Readback: the last shown frame (sRGB bytes, rows top first). */
  readonly last: Uint8ClampedArray | null;
  dispose(): void;
}

function fitCanvas(canvas: HTMLCanvasElement): { width: number; height: number } {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const width = Math.max(1, Math.floor(canvas.clientWidth * dpr));
  const height = Math.max(1, Math.floor(canvas.clientHeight * dpr));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  return { width, height };
}

export function createPresenter(device: GPUDevice, canvas: HTMLCanvasElement, presentation: "direct" | "readback"): Presenter {
  if (presentation === "direct") {
    const format = navigator.gpu.getPreferredCanvasFormat();
    const context = canvas.getContext("webgpu")!;
    context.configure({ device, format, alphaMode: "opaque" });
    return {
      format,
      resize: () => fitCanvas(canvas),
      view: () => context.getCurrentTexture().createView(),
      afterPass: () => {},
      show: async () => {},
      last: null,
      dispose: () => context.unconfigure(),
    };
  }

  const context = canvas.getContext("2d")!;
  let texture: GPUTexture | null = null;
  let readback: GPUBuffer | null = null;
  let bytesPerRow = 0;
  const presenter = {
    format: "rgba8unorm" as GPUTextureFormat,
    last: null as Uint8ClampedArray | null,
    resize() {
      const size = fitCanvas(canvas);
      if (!texture || texture.width !== size.width || texture.height !== size.height) {
        texture?.destroy();
        readback?.destroy();
        texture = device.createTexture({ label: "demo-18 offscreen", size: [size.width, size.height], format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
        bytesPerRow = Math.ceil((size.width * 4) / 256) * 256; // a copy's rows are padded to 256 bytes
        readback = device.createBuffer({ label: "demo-18 readback", size: bytesPerRow * size.height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      }
      return size;
    },
    view: () => texture!.createView(),
    afterPass(encoder: GPUCommandEncoder) {
      encoder.copyTextureToBuffer({ texture: texture! }, { buffer: readback!, bytesPerRow }, [texture!.width, texture!.height]);
    },
    async show() {
      const { width, height } = texture!;
      await readback!.mapAsync(GPUMapMode.READ);
      const rows = new Uint8Array(readback!.getMappedRange());
      const pixels = new Uint8ClampedArray(width * height * 4);
      for (let y = 0; y < height; y++) pixels.set(rows.subarray(y * bytesPerRow, y * bytesPerRow + width * 4), y * width * 4);
      readback!.unmap();
      context.putImageData(new ImageData(pixels, width, height), 0, 0);
      presenter.last = pixels;
    },
    dispose() {
      texture?.destroy();
      readback?.destroy();
    },
  };
  return presenter;
}
