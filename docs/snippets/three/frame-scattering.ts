// #region frame-scattering

// #endregion

import type { VDBFrameVolume } from '@pmndrs/vdb/three';

export function frameScattering(volume: VDBFrameVolume): void {
    // #region frame-scattering
    const settings = volume.frameRenderer.settings;

    // false: single scattering. true: 1D diffusion toward the light. 'two-sided': 2D slab diffusion.
    // 'octaves': indirect octaves. 'neural' (default): a small trained network for the scene lights.
    settings.multipleScattering = 'octaves';
    settings.scatteringOctaves = 4; // each octave n has extinction a^n, light b^n, phase g c^n
    settings.scatteringOctaveExtinction = 0.5;
    settings.scatteringOctaveContribution = 0.5;
    settings.scatteringOctavePhase = 0.5;

    // Phase functions: 'isotropic', 'henyey-greenstein', 'dual-lobe', 'lorenz-mie' or 'lorenz-mie-rgb'.
    // The renderer's phase is every volume's ('frame' lighting lights them all in one pass with it).
    // The default is 'dual-lobe': a forward lobe (phaseG 0.8) and a back lobe (phaseBackG -0.3, phaseBackWeight 0.2).
    settings.phaseG = 0.6;
    settings.phaseBackWeight = 0.3;
    settings.phase = 'henyey-greenstein'; // one forward lobe: the 0.1 default
    // 'volume' lighting only: one volume's own phase, field by field (null: the renderer's again).
    volume.phaseG = 0.3;
    // #endregion
}
