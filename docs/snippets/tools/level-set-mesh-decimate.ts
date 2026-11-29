// #region level-set-mesh-decimate
import { vdbLevelSetMesh, vdbLevelSetMeshDecimate } from '@pmndrs/vdb/tools';
// #endregion

export function levelSetMeshDecimateSample(levelSet: Uint32Array): { positions: Float32Array; indices: Uint32Array } {
    // #region level-set-mesh-decimate
    const fine = vdbLevelSetMesh(levelSet, { normals: true });
    // Collapse edges while the changed triangles stay within 0.1 voxel of the grid's zero surface
    // (checked at sample points on each triangle; between them up to about 5 % more was measured).
    const coarse = vdbLevelSetMeshDecimate(levelSet, fine, { error: 0.1 });
    console.log(fine.triangleCount, '->', coarse.triangleCount, 'triangles');
    // Same shape as the input: a subset of its vertices (positions and normals unchanged), new indices.
    // A triangle budget instead: vdbLevelSetMeshDecimate(levelSet, fine, { error: 0.5, targetTriangles: 20_000 });
    // #endregion
    return { positions: coarse.positions, indices: coarse.indices };
}
