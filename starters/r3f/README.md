# @pmndrs/vdb starter: React Three Fiber

The same volume as the Vite + three starter, in `@react-three/fiber` 9 with a `WebGPURenderer` handed to
`<Canvas gl={...}>`. No asset files. It uses the published packages (`@pmndrs/vdb` 0.2.0, three 0.187), not this
repo's source.

Open it in StackBlitz: https://stackblitz.com/github/pmndrs/vdb/tree/main/starters/r3f

Or locally (a WebGPU browser, on `localhost` or https):

```sh
npm install
npm run dev
```

Starter-only notes:

- `gl` is an async factory that awaits `renderer.init()`, so `getDevice(gl)` works when `Volume` mounts.
- The grid is built in an effect (the pool needs the device); `grids.update()` runs in `useFrame` before R3F renders.
- This camera does not orbit; add `OrbitControls` from `@react-three/drei` (aim it at `[32, 32, 32]`) for that.
- The grid's voxel size is 1, so its index box is `[0, 64]` in world units; for another grid read
  `pool.info(id).worldBBox` as the Vite starter does.
