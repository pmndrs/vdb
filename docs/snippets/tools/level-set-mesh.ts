// #region level-set-mesh
import { vdbLevelSetMesh } from '@pmndrs/vdb/tools';
// #endregion

export function levelSetMeshSample(levelSet: Uint32Array): { positions: Float32Array; indices: Uint32Array; normals: Float32Array } {
    // #region level-set-mesh
    // Surface nets over the sparse leaves: one vertex per cell the surface crosses, positions in world space.
    const mesh = vdbLevelSetMesh(levelSet, { normals: true });
    console.log(mesh.vertexCount, 'vertices,', mesh.triangleCount, 'triangles');

    // Triangles wind counter-clockwise seen from outside (normals point toward positive distance), so
    // three's BufferGeometry, a physics engine's trimesh or an exporter can take the arrays as they are.
    const { positions, indices, normals } = mesh;
    // Another level, or a clipped part of the grid (inclusive index-space voxel box):
    // vdbLevelSetMesh(levelSet, { isoValue: 0.02, bbox: { min: [-64, -64, -64], max: [64, 64, 64] } });
    // #endregion
    return { positions, indices, normals: normals! };
}
