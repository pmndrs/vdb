# Fixture attribution and usage terms

Binary fixtures remain git-ignored and are not included in npm packages. This
tracked record preserves the source and usage terms needed to reproduce local
fixture sets.

## JangaFX EmberGen free VDB packs

- Creator: JangaFX Software, <https://jangafx.com>
- Source: <https://jangafx.com/software/embergen/download/free-vdb-animations>
- Terms supplied with the downloaded packs: Creative Commons CC0 1.0 Universal,
  <https://creativecommons.org/publicdomain/zero/1.0/>

JangaFX's bundled README states that the VDBs were generated with EmberGen, may
be used however the recipient chooses, and are licensed under CC0. The bundled
CC0 text waives copyright and related rights to the greatest extent permitted,
provides the standard fallback license where waiver is ineffective, grants no
trademark or patent rights, and supplies the work without warranties.

Each downloaded pack's original `LICENSE.txt` and `README.txt` stays beside its
ignored binaries locally. Credit: **VDBs created by JangaFX Software using
EmberGen**.

The Fire pack used for temporal playback contains an actual numbered sequence.
The Cloud pack contains independent `_0000` variants and must not be described
or baked as an animation.

## OpenVDB sample models

The pinned `sphere.vdb`, `cube.vdb`, `smoke.vdb`, and `utahteapot.vdb` fixtures
come from the OpenVDB sample-model collection and are mirrored at commit
`2173458e3b6d646deee5401ec6493079b09c091c` of
<https://github.com/mjurczyk/openvdb>. The hosting repository is MIT licensed;
the sample assets retain the OpenVDB download page's CC BY-SA 4.0 terms:
<https://www.openvdb.org/download/>.

## Stanford bunny derivatives

`bunny.vdb` and `bunny_cloud.vdb` are volumetric derivatives of the Stanford
Bunny from the Stanford University Computer Graphics Laboratory. Stanford
permits research use and free mirroring/redistribution with attribution, but
prohibits commercial use or inclusion in a product for sale without permission:
<https://graphics.stanford.edu/data/3Dscanrep/>.

Those restrictions are not equivalent to CC BY-SA 4.0. Bunny derivatives are
therefore excluded from the automated fixture fetch, repository, parity corpus,
and all npm package tarballs.

Hosted examples (owner decision, 2026-11-30, issue #38): the examples site
serves `bunny.vdb` (demo 13) and `k3/bunny_cloud.wvdb` (demo 10, mjurczyk's
dense bake of `bunny_cloud.vdb`) under Stanford's terms, free of charge, with
this credit on its attribution page: **Stanford Bunny, courtesy of the Stanford
University Computer Graphics Laboratory (The Stanford 3D Scanning
Repository)**. The exclusions above are unchanged.

## HDR sky images of the gallery demos

`sky-{midday,cloudy,dusk,night}-HDR.jpg`, `shore-HDR.jpg` and
`townsquare-HDR.jpg` (UltraHDR JPEG, 4096 × 2048) are copied from the examples
site of <https://github.com/mjurczyk/openvdb> (commit 75e7345,
`src/docs/examples/public/assets/`). That repository is MIT for its code and
records no author, source or licence for these images, and the files carry no
metadata: their original source and terms are unknown. The owner accepted
hosting them on the examples site on 2026-11-30 (issue #38); they are never
committed or packaged. `docs/dev/assets-licensing.md` holds the per-file rows.

One exception (K4.10, lead-approved 2026-11-28, owner to confirm): the
test sidecar `packages/vdb/test/tools/fixtures/native-probes/bunny_cloud.density.json`
holds native reference measurements of `bunny_cloud.vdb` (about 200 probe
values, counts, bounding boxes, stats and two 32-bit checksums, 21 KB). It
contains no grid bytes and cannot rebuild the volume; it is a test oracle that
runs only where the git-ignored file is present, and it is not in any package.
If the owner prefers none, replace it with a digest of the same JSON.

## Native probe sidecars of the sample models

`packages/vdb/test/tools/fixtures/native-probes/explosion.v.json` and
`waterfall_points.json` hold native OpenVDB measurements of the openvdb.org
samples `explosion.vdb` and `waterfall_points.vdb` (CC BY-SA 4.0): ~200 probe
values and node stats, and 128 sampled points with per-attribute hashes and
sums. No grid or point arrays are committed; credit: OpenVDB sample models,
<https://www.openvdb.org/download/>. `pnpm fixtures:parity-samples` fetches the two
files (pinned, SHA-256 checked) for the native-parity workflow and local runs:
test inputs only, never shipped or packaged (K7.14b).

## Walt Disney Animation Studios cloud

The WDAS cloud data set is © Walt Disney Animation Studios and distributed
under CC BY-SA 3.0:
<https://disneyanimation.com/resources/clouds/>.
