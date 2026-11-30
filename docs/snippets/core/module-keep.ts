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
        cache: 'lower', // every tap one child lookup in the cached lower node: 3 words
        // Only what the kernel calls, and what those functions reach.
        keep: ['vdbAccessorInit', 'vdbSample', 'vdbMajorantInit', 'vdbMajorantNext', 'vdbMajorantMinimum'],
    });
    // #endregion
    return wgsl;
}
