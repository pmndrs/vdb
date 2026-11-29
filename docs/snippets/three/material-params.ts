// #region material-params
import { Color, Vector3 } from 'three/webgpu';
// #endregion

import type { VDBVolumeMaterial } from '@pmndrs/vdb/three';

export function materialParams(material: VDBVolumeMaterial): void {
    // #region material-params
    // The parameters are uniforms: change them between frames, nothing recompiles.
    material.opticalDepth.value = 10; // optical depth across the grid's longest side at its mean density
    material.stepSize.value = 0.5; // march step, in voxels
    material.maxSteps.value = 512;
    material.sunDirection.value.copy(new Vector3(0.3, 1, 0.2).normalize());
    material.sunColor.value.set(new Color(1, 0.95, 0.85));
    material.sunIntensity.value = 20; // the sun term is sunIntensity x phase (about 1 / 4π)
    material.shadowSteps.value = 8; // 0 turns the sun shadow march off
    material.shadowReach.value = 0.5; // the shadow ray spans half of the longest side
    material.anisotropy.value = 0.3; // Henyey-Greenstein g of the sun's phase
    material.jitter.value = 1; // per-pixel start jitter; 0 for a deterministic image
    // #endregion
}
