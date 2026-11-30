// #region nvdb-read
import { NvdbFile } from '@pmndrs/vdb/tools';
// #endregion

export async function nvdbRead(url: string): Promise<Uint32Array> {
    // #region nvdb-read
    const file = await NvdbFile.fromURL(url); // or NvdbFile.fromArrayBuffer(bytes)
    for (const meta of file.grids) console.log(meta.name, meta.gridType, meta.gridClass, meta.voxelSize);

    // The grid image is what VDBGridPool.add() takes, byte for byte. Float, Fp4, Fp8, Fp16, FpN and Half grids load.
    const image = file.gridImage(0); // decompressed when the file is zipped
    // #endregion
    return image;
}

// #region nvdb-names
import { vdbModuleWgsl, type VDBGridTypeName } from '@pmndrs/vdb';
import { nvdbPoolType } from '@pmndrs/vdb/tools';
// #endregion

export function nvdbNames(file: NvdbFile): string {
    // #region nvdb-names
    // The file says 'Float', 'Fp8', 'FpN'; pools and modules say 'float', 'fp8', 'fpn'.
    const types: VDBGridTypeName[] = [];
    for (const meta of file.grids) {
        const type = nvdbPoolType(meta); // null for a grid the pool does not hold (Vec3f, ...)
        if (type && !types.includes(type)) types.push(type);
    }
    const wgsl = vdbModuleWgsl({ slot: { group: 0, firstBinding: 0 }, types, profile: 'sample' });
    // #endregion
    return wgsl;
}
