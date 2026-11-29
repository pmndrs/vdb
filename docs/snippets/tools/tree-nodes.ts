// #region tree-nodes
import { vdbTreeNodes } from '@pmndrs/vdb/tools';
// #endregion

export function treeNodesSample(image: Uint32Array): number {
    // #region tree-nodes
    // Leaves and active tiles, in the image's own order. Each entry covers origin .. origin + size - 1 (index space).
    let activeVoxels = 0;
    for (const node of vdbTreeNodes(image)) {
        if (node.kind === 'leaf') activeVoxels += node.activeVoxelCount; // an 8-voxel block with one value per voxel
        else if (node.kind === 'tile') activeVoxels += node.size ** 3; // one value for a block of 8, 128 or 4096 voxels
    }

    // Boxes to draw: the lower nodes (128 voxels) of a large grid, without visiting its leaves' entries.
    const boxes = [];
    for (const node of vdbTreeNodes(image, { leaves: false, tiles: 'none', internalNodes: true })) {
        if (node.kind === 'lower') boxes.push({ min: node.origin, size: node.size });
    }
    // A generator: stop whenever you have enough.
    // tiles: 'all' also yields inactive tiles (node.active is false): a level set's interior, and every empty slot.
    // #endregion
    return activeVoxels + boxes.length;
}
