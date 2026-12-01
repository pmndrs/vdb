# @pmndrs/vdb starter: Vite + three

About 60 lines (`src/main.ts`): build a fog grid in the page, put it in a `VDBGridPool`, and draw it with
`VDBVolumeMaterial` in three's `WebGPURenderer`. No asset files. It uses the published packages
(`@pmndrs/vdb` 0.2.0, three 0.187), not this repo's source.

Open it in StackBlitz: https://stackblitz.com/github/pmndrs/vdb/tree/main/starters/vite-three

Or locally (a WebGPU browser, on `localhost` or https):

```sh
npm install
npm run dev
```

To draw your own grid, replace the `vdbBuildFromDense` call with `NvdbFile.fromArrayBuffer(bytes).gridImage(0)`
(from `@pmndrs/vdb/tools`) and pass that image to `pool.add`.

Starter-only notes:

- The renderer is made without a `device`, so `renderer.dispose()` also destroys the pool's buffers. To keep a
  pool alive across renderers, request the device yourself (`VDBGridPool.requiredLimits(adapter)`) and pass it to
  `new WebGPURenderer({ device })`.
- Call `grids.update()` every frame before `render()`; it rebinds the pool after a growth.
- `jitter: true` hides banding and wants a few frames to settle; the look defaults are sized to the grid.
