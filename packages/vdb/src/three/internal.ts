/**
 * @pmndrs/vdb/three internals (D32): NOT a package export.
 *
 * Everything public (`./index.ts`) plus what tests and harnesses need that a user doesn't: the frame renderer's
 * composite material, core-texture stand-ins, volume shadow receivers and the three-internals hooks. Import it by
 * path (`src/three/internal.ts`); its names can change without notice.
 */

export * from "./index.js";
// K3.2f: the sparse source's internal options (the core source's brick cache).
export type { VDBThreeBrickOptions, VDBThreeSparseSourceInternalOptions } from "./sparse-source.js";

// EX1a: the CPU twin of what VDBVolumeMaterial's march derives from the grid, and its default constants.
export {
  vdbVolumeMarchScales,
  vdbVolumeDensityReference,
  VDB_VOLUME_OPTICAL_DEPTH,
  VDB_VOLUME_SHADOW_REACH,
  VDB_VOLUME_SUN_INTENSITY,
  VDB_VOLUME_MIN_REFERENCE,
} from "./material.js";
export type { VDBVolumeMarchScaleInputs, VDBVolumeMarchScales } from "./material.js";
export { vdbAttenuatedPointSize, vdbPointDiscTexture } from "./points.js";
export { vdbApplyLevelSetTrace, vdbLevelSetLightingPosition, vdbLevelSetTrace } from "./level-set-material.js";
export type { VDBLevelSetTrace, VDBLevelSetTraceParameters } from "./level-set-material.js";
export { VDBLevelSetPhysicalLightingModel, vdbLevelSetShadowTint } from "./level-set-physical-material.js";
export type { VDBLevelSetShadowTintInputs } from "./level-set-physical-material.js";
// G13c-a1b: the CPU twins of VDBLevelSetVelocityNode's reprojection and of its grid motion.
export { vdbLevelSetGridMotion, vdbLevelSetVelocityCpu } from "./level-set-velocity.js";
export { vdbLevelSetSpecularAa, vdbLevelSetSpecularAaCpu, VDB_SPECULAR_AA_CLAMP, VDB_SPECULAR_AA_VARIANCE } from "./level-set-material.js";
export {
  VDBFrameCoreIntegrateMaterial,
  VDBFrameVolumeShadowReceivers,
  VDBFrameVolumeShadowNode,
  VDBFrameEmissionLightNode,
  VDBCoreTextureBinding,
  vdbCoreTextureSelfTest,
  vdbCoreTextureStandIn,
  VDB_THREE_CORE_TEXTURE_SELF_TEST_LABEL,
  vdbFrameCheckLightReset,
  VDB_FRAME_THREE_REVISION,
  getFrameAngstromExponent as vdbFrameAngstromExponent,
  frameAngstromExponents as vdbFrameAngstromExponents,
} from "./frame/index.js";
export type { VDBFrameShadowEntry, VDBFramePhaseSettings } from "./frame/index.js";

// K4.22a-c6: `vdbStreamCoarseFirst`'s partial mode (the full grid shown while its leaves stream in).
export type { VDBCoarseFirstInternalOptions, VDBCoarseFirstPartialEvent, VDBCoarseFirstPartialPoolLike } from "./coarse-first.js";
// K4.22a-c6: the three sparse source partial-grid fallback (set from onPartial; the frame renderer copies it to the core slot).
export type { VDBThreeSparseFallback } from "./sparse-source.js";
