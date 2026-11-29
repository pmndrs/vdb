// The samples of docs/site/core/rendering-without-three.mdx "Level sets and points" and "Settings": the core's
// level-set and point passes in a host render pass, and the frame renderer's settings object.
// #region surface-passes
import { vdbCreateLevelSetPass, vdbCreatePointPass, type VDBGridPool } from '@pmndrs/vdb';
import { vdbPointRenderData, type VdbPointDataGrid } from '@pmndrs/vdb/tools';
// #endregion
// #region frame-settings
import { vdbCreateFrameRenderer, vdbFrameDefaultSettings, type VDBFrameSettings } from '@pmndrs/vdb';
// #endregion

interface Camera {
    view: number[];
    projection: number[];
}

export function surfacePasses(
    device: GPUDevice,
    pool: VDBGridPool,
    levelSetId: number,
    pointGrid: VdbPointDataGrid,
    renderPass: GPURenderPassEncoder,
    camera: Camera,
    width: number,
    height: number,
) {
    // #region surface-passes
    // Once: one pass per attachment format pair. 'shade' is a Lambert surface; 'gbuffer' writes normal and distance.
    const levelSets = vdbCreateLevelSetPass(device, pool, { colorFormat: 'rgba16float', depthFormat: 'depth32float' });
    const points = vdbCreatePointPass(device, { colorFormat: 'rgba16float', depthFormat: 'depth32float' });
    const data = vdbPointRenderData(pointGrid, { maxPoints: 1_000_000 }); // world positions, Cd colours
    points.setPoints({ positions: data.positions, colors: data.colors, count: data.count });

    // Every frame, inside your render pass, after pool.update(encoder). Matrices are column-major, depth in [0, 1].
    const frame = { view: camera.view, projection: camera.projection, viewport: [0, 0, width, height] as const };
    levelSets.record(renderPass, { ...frame, light: { direction: [-0.4, -0.8, -0.45], color: [1, 1, 1] } }, [
        { grid: levelSetId, color: [0.8, 0.75, 0.7] }, // traced per pixel; writes frag_depth
    ]);
    points.record(renderPass, { ...frame, diameter: data.spacing }); // round sprites, depth-tested
    // #endregion
    return { levelSets, points };
}

export function frameSettings(device: GPUDevice) {
    // #region frame-settings
    // The defaults as plain data (mjurczyk's, plus occlusion and ambientOcclusion on).
    const defaults: VDBFrameSettings = vdbFrameDefaultSettings();
    console.log(defaults.lighting, defaults.multipleScattering); // 'frame', 'neural'

    // Pass a part of them at creation, or write frame.settings at any time: the next update() reads it.
    const frame = vdbCreateFrameRenderer(device, { settings: { lighting: 'volume', multipleScattering: 'two-sided' } });
    frame.settings.temporal = false; // frees the history texture at the next update
    frame.settings.occlusion = false; // your depth maps no longer shadow the volumes
    // #endregion
    return frame;
}
