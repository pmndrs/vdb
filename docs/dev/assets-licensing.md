# Gallery assets: licence review

The examples gallery (demos 10–16) uses assets from mjurczyk/openvdb's examples site (pinned 75e7345,
`src/docs/examples/public/assets/`). His repo is MIT for code, but these assets carry no attribution. They live in the
git-ignored `fixtures/gallery/` for local development and are never committed. An asset reaches the hosted examples
site only when its row's **Status** lets it ship (`scripts/examples-assets.mjs`, `examples/assets.manifest.json`).

**Status** values:

- `ok`: source and licence confirmed; ships.
- `accepted`: the owner accepted the asset for the hosted examples site with the source and terms as recorded here
  (which may be "unknown"); ships. This is a decision about risk, not a licence: nothing in this file claims one.
- `pending`: not decided; does not ship (the demos fall back).
- `swap` / `drop`: replace it / remove it.

Owner decision, 2026-11-30 (issue #38): the Stanford bunny derivatives and the six HDR skies the demos load ship on
the examples site (`accepted`). `car.glb` and the rows no demo loads were not part of that decision and stay `pending`.
Hosted files are served from the Pages site only: none of them is in the repository or in an npm package.

EX1f-d (#68, owner approved new maps, 2026-12-04): demo 18 reads Radiance `.hdr` only (it may not import three's
UltraHDR loader), so it gets two CC0 Poly Haven skies of its own (`fixtures/skies/`, the `kloofendal_…` and `belfast_…`
rows below), not copies of the skies above.

| Asset | Size | Likely origin (unverified guess) | Source | Licence | Status |
|---|---|---|---|---|---|
| `sky-midday-HDR.jpg` (+ `-1K`) | 576 KB | HDRI site (Poly Haven?), UltraHDR JPEG | mjurczyk/openvdb examples site (75e7345, `src/docs/examples/public/assets/`); no credit or metadata in the file (UltraHDR JPEG, 4096 × 2048); original author unknown | unknown; owner accepted 2026-11-30 (#38) | accepted |
| `sky-cloudy-HDR.jpg` (+ `-1K`) | 540 KB | HDRI site (Poly Haven?) | mjurczyk/openvdb examples site (75e7345, `src/docs/examples/public/assets/`); no credit or metadata in the file (UltraHDR JPEG, 4096 × 2048); original author unknown | unknown; owner accepted 2026-11-30 (#38) | accepted |
| `sky-dusk-HDR.jpg` (+ `-1K`) | 444 KB | HDRI site (Poly Haven?) | mjurczyk/openvdb examples site (75e7345, `src/docs/examples/public/assets/`); no credit or metadata in the file (UltraHDR JPEG, 4096 × 2048); original author unknown | unknown; owner accepted 2026-11-30 (#38) | accepted |
| `sky-night-HDR.jpg` (+ `-1K`) | 568 KB | HDRI site (Poly Haven?) | mjurczyk/openvdb examples site (75e7345, `src/docs/examples/public/assets/`); no credit or metadata in the file (UltraHDR JPEG, 4096 × 2048); original author unknown | unknown; owner accepted 2026-11-30 (#38) | accepted |
| `shore-HDR.jpg` (+ `-1K`) | 2.2 MB | HDRI site (Poly Haven?) | mjurczyk/openvdb examples site (75e7345, `src/docs/examples/public/assets/`); no credit or metadata in the file (UltraHDR JPEG, 4096 × 2048); original author unknown | unknown; owner accepted 2026-11-30 (#38) | accepted |
| `kloofendal_43d_clear_puresky_1k.hdr` | 1.2 MB | Poly Haven HDRI (demo 18, EX1f-d; not from his repo) | Poly Haven, "Kloofendal 43d Clear (Pure Sky)" by Greg Zaal, <https://polyhaven.com/a/kloofendal_43d_clear_puresky>; file <https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/kloofendal_43d_clear_puresky_1k.hdr> (Radiance `.hdr`, 1024 × 512; downloaded 2026-12-04, md5 as the Poly Haven API lists, sha256 `de7ba9d0b070470dbb70d0144294c8708068df353537b26ab59c394707e84377`); git-ignored `fixtures/skies/` | CC0 1.0 (Poly Haven: every asset CC0) | ok |
| `belfast_sunset_puresky_1k.hdr` | 1.2 MB | Poly Haven HDRI (demo 18, EX1f-d; not from his repo) | Poly Haven, "Belfast Sunset (Pure Sky)": photography Dimitrios Savva, processing Greg Zaal, sky edits Jarod Guest, <https://polyhaven.com/a/belfast_sunset_puresky>; file <https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/belfast_sunset_puresky_1k.hdr> (Radiance `.hdr`, 1024 × 512; downloaded 2026-12-04, md5 as the Poly Haven API lists, sha256 `cec532d8dd382bcdca98d7010fa951a782f3295f98e8bd72ee453be8d0a64e98`); git-ignored `fixtures/skies/` | CC0 1.0 (Poly Haven: every asset CC0) | ok |
| `desert-HDR.jpg` (+ `-1K`) | 1.1 MB | HDRI site (Poly Haven?) | | | pending |
| `grassland-HDR.jpg` (+ `-1K`) | 1.7 MB | HDRI site (Poly Haven?) | | | pending |
| `townsquare-HDR.jpg` (+ `-1K`) | 2.2 MB | HDRI site (Poly Haven?) | mjurczyk/openvdb examples site (75e7345, `src/docs/examples/public/assets/`); no credit or metadata in the file (UltraHDR JPEG, 4096 × 2048); original author unknown | unknown; owner accepted 2026-11-30 (#38) | accepted |
| `uv-1-HDR.jpg` (+ `-1K`), `uv-1-4K.jpg`, `uv-1-8K.jpg` | 0.3–3.3 MB | UV checker / test texture | | | pending |
| `damaged_helmet.glb` | 3.9 MB | Khronos glTF sample "DamagedHelmet" (check its licence and credit line) | | | pending |
| `car.glb` | 7.9 MB | Khronos glTF sample "CarConcept" (replaces the earlier unknown car, 2026-12-09) | Eric Chadwick, Darmstadt Graphics Group GmbH, 2024; <https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/CarConcept> at 44b6f9b (same bytes as the copy in the owner's reflections examples); converted by `scripts/assets/make-gallery-car.py` (Khronos and 3D Commerce logos removed: they are Khronos trademarks, outside the CC licence; textures downsized, tangents dropped, normals quantized) | CC BY 4.0 (Khronos `metadata.json`; the glb's `asset.copyright`) | ok |
| `lighthouse.glb` | 2.4 MB | unknown | | | pending |
| `shuttle.glb` | 3.7 MB | unknown | | | pending |
| `airbus.glb` | 1.3 MB | unknown | | | pending |
| `depth-testing.glb` | 924 KB | unknown (possibly his own test scene) | | | pending |
| `boat_points.wvdb` | 17 MB | unknown point simulation | | | pending |
| `CloudPackVDB_wvdb/` | 1.0 MB | JangaFX cloud pack | JangaFX (EmberGen), LICENSE.txt in the folder | CC0 1.0 | ok |
| `bunny.vdb` | 15.2 MB | openvdb.org sample model (level set), a derivative of the Stanford Bunny | openvdb.org sample models <https://www.openvdb.org/download/>; original: Stanford University Computer Graphics Laboratory, <https://graphics.stanford.edu/data/3Dscanrep/> (scan: Cyberware 3030 MS, reconstruction: zipper) | Stanford's repository terms, not an open licence: acknowledge the source; research use; free mirroring / redistribution; no commercial use or inclusion in a product for sale without permission. Owner accepted 2026-11-30 (#38) | accepted |
| `bunny_cloud.vdb` | 72.8 MB | openvdb.org sample model (fog volume), a derivative of the Stanford Bunny | as `bunny.vdb` | as `bunny.vdb`; no demo loads it, so it is not in the hosted set | accepted |
| `bunny_cloud.wvdb` | 405 KB | `k3/bunny_cloud.wvdb`: mjurczyk/openvdb's `.wvdb` bake of `bunny_cloud.vdb` (his examples site, 75e7345) | as `bunny.vdb`, baked by mjurczyk/openvdb | as `bunny.vdb` | accepted |

Already handled elsewhere (not part of this review):

- `ground_explosion/` — JangaFX EmberGen, CC0, with LICENSE.txt (`fixtures/k3/`, fetched locally).
- `smoke.vdb`, `sphere.vdb`, `cube.vdb`, `utahteapot.vdb`, `venusstatue.vdb`, `sphere_points.vdb`, `icosahedron.vdb`,
  `waterfall_points.vdb` — openvdb.org samples, CC BY-SA 4.0, fetched by `pnpm fixtures:vdb-samples` (not committed).
  The Stanford-bunny derivatives (`bunny.vdb`, `bunny_cloud.vdb`) come from the same page but carry Stanford's terms
  (the rows above); they stay out of the automated fetch, CI, the repository and the npm packages
  (`fixtures/ATTRIBUTION.md`).
- Other `.wvdb` bakes are his derivatives of those samples (same licence as the source).

## Rows no demo loads (proposed: drop)

No demo requests these, so they cannot reach the hosted site whatever their status. Proposal for the owner: set them
to `drop` (the local files can stay or go: they are git-ignored); nothing in the examples changes.

- `desert-HDR.jpg`, `grassland-HDR.jpg` (and every `*-HDR-1K.jpg`: the demos load the 4096-wide files only)
- `uv-1-HDR.jpg`, `uv-1-HDR-1K.jpg`, `uv-1-4K.jpg`, `uv-1-8K.jpg`
- `damaged_helmet.glb`, `lighthouse.glb`, `shuttle.glb`, `airbus.glb`, `depth-testing.glb`
- `boat_points.wvdb`

`car.glb` is different: demo 12 loads it when present. Since 2026-12-09 it is Khronos's CarConcept (CC BY 4.0, logos removed, row above) and ships; the earlier car of unknown origin is gone.
