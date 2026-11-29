// #region level-set-mesh
import { vdbLevelSetMesh } from '@pmndrs/vdb/tools';
// #endregion
// #region level-set-mesh-chunks
import { vdbLevelSetMeshChunks } from '@pmndrs/vdb/tools';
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

export function levelSetMeshChunksSample(levelSet: Uint32Array, upload: (positions: Float32Array, indices: Uint32Array, normals: Float32Array) => void): void {
    // #region level-set-mesh-chunks
    // One chunk in memory at a time; options are checked here, before the first chunk.
    for (const chunk of vdbLevelSetMeshChunks(levelSet, { chunkSize: 128, normals: true, project: true })) {
        // chunk.bbox: the index-space cells it owns. Hand each chunk to the physics engine or the writer as it comes.
        upload(chunk.positions, chunk.indices, chunk.normals!);
    }
    // #endregion
}
