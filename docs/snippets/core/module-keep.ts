// #region module-keep
import { vdbModuleWgsl, type VDBSlot } from '@pmndrs/vdb';
// #endregion

export function moduleKeep(slot: VDBSlot) {
    // #region module-keep
    const wgsl = vdbModuleWgsl({
        slot,
        types: ['float'],
        profile: 'majorant',
        majorant: 'brick',
        minima: true,
        outside: 'zero',
        reader: 'lean',
        cache: 'lowerLeaf', // 1 word in the cached leaf, 3 in the cached lower node
        // Only what the kernel calls, and what those functions reach.
        keep: ['vdbAccessorInit', 'vdbSample', 'vdbMajorantInit', 'vdbMajorantNext', 'vdbMajorantMinimum'],
    });
    // #endregion
    return wgsl;
}
