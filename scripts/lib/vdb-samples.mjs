//* Pinned OpenVDB Sample Manifest =============================================

export const VDB_SAMPLES_COMMIT = "2173458e3b6d646deee5401ec6493079b09c091c";

export const VDB_SAMPLES = Object.freeze({
  "sphere.vdb": Object.freeze({
    bytes: 829_636,
    sha256: "27c266158458b52432795f6d8e72ac48524a65a8d2dc1721339ba287cdc2dba4",
  }),
  "cube.vdb": Object.freeze({
    bytes: 3_862_089,
    sha256: "e5ed2748c07bc64aa38b6df6812008bed840d7734ce460ad447d0f86ef5e6da4",
  }),
  "smoke.vdb": Object.freeze({
    bytes: 2_511_715,
    sha256: "09e5727dab14d1ef46532b9b731a8d2de4c1de333a97c443516fd8ae8ca8c03b",
  }),
  "utahteapot.vdb": Object.freeze({
    bytes: 19_419_614,
    sha256: "3808c6f3a6261f8b46ea156aa808186f8f615d5e96ee8160ac59855de156f1c9",
  }),
});

//* Native-parity samples (K7.14b) ===============================================
// openvdb.org's own download links (www.openvdb.org/download/ → the openvdb-website repo's LFS media), pinned to the
// website commit that added them. These are the exact bytes the committed native-probe sidecars
// (packages/vdb/test/tools/fixtures/native-probes/{explosion.v,waterfall_points}.json) were measured from: the LFS etag
// is the sha256. The older artifacts.aswf.io 1.0.0 zips differ: its explosion.vdb is file version 220, which OpenVDB
// v14 no longer reads. Test-only (scripts/fetch-parity-samples.mjs); waterfall_points.vdb never ships
// (examples/assets.manifest.json "excluded").

export const VDB_PARITY_SAMPLES_COMMIT = "a55facfdbc0b143806b38175cb394117346b0666";
export const VDB_PARITY_SAMPLES_BASE =
  `https://media.githubusercontent.com/media/AcademySoftwareFoundation/openvdb-website/${VDB_PARITY_SAMPLES_COMMIT}` +
  "/download/models";

export const VDB_PARITY_SAMPLES = Object.freeze({
  "explosion.vdb": Object.freeze({
    bytes: 75_667_769,
    sha256: "30514f7ddb20ccccb2dd71b9a7f4fc40bc52a40da835e1a72dd37836f80e3a74",
  }),
  "waterfall_points.vdb": Object.freeze({
    bytes: 156_586_075,
    sha256: "49b47e0c2075b354059ba4295299c7f8b36864d6e1f13581265134cf6e3ccfb1",
  }),
});
