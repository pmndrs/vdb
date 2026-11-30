// #region level-set-velocity-upscaler
import { DepthTexture, FloatType, HalfFloatType, RenderTarget } from 'three/webgpu';
import { mrt, output } from 'three/tsl';
import { QualityMode, Upscaler } from '@pmndrs/upscaler';
import { VDBLevelSetVelocityNode } from '@pmndrs/vdb/three';
// #endregion

import type { PerspectiveCamera, Scene, WebGPURenderer } from 'three/webgpu';

export async function levelSetVelocityUpscaler(renderer: WebGPURenderer, scene: Scene, camera: PerspectiveCamera, width: number, height: number) {
    // #region level-set-velocity-upscaler
    // NativeAA: the upscaler's temporal path at ratio 1 (display resolution in, display resolution out).
    const upscaler = new Upscaler({ renderer });
    upscaler.settings.sharpness = 0; // the default RCAS sharpening (0.8) brings the groove specks back
    upscaler.configure({ displayWidth: width, displayHeight: height, qualityMode: QualityMode.NativeAA, path: 'temporal' });
    await upscaler.init();

    const hitVelocity = new VDBLevelSetVelocityNode();
    // The upscaler jitters the camera itself: give the node (and, through it, three's velocity) the clean projection.
    hitVelocity.setProjectionMatrix(upscaler.unjitteredProjectionMatrix);
    const sceneMrt = mrt({ output, velocity: hitVelocity });

    // Colour and velocity in half float, and a real depth texture: the materials write the hit's depth.
    const depthTexture = new DepthTexture(width, height);
    depthTexture.type = FloatType;
    const input = new RenderTarget(width, height, { count: 2, type: HalfFloatType, depthTexture, samples: 0 });
    input.textures[0]!.name = 'output';
    input.textures[1]!.name = 'velocity';

    function frame(deltaTime: number): void {
        upscaler.beginFrame(camera); // sub-pixel jitter on
        renderer.setMRT(sceneMrt);
        renderer.setRenderTarget(input);
        renderer.render(scene, camera);
        renderer.setRenderTarget(null);
        renderer.setMRT(null);
        upscaler.endFrame(camera); // jitter off
        upscaler.dispatch({ color: input.textures[0]!, depth: depthTexture, velocity: input.textures[1]!, deltaTime }, camera);
        // upscaler.outputTexture now holds the antialiased frame (linear HDR): draw it to the canvas with a full-screen quad.
    }
    function cut(): void {
        // A camera cut, a resize, or the first frame after frames drawn another way: drop both histories.
        upscaler.resetHistory();
        hitVelocity.reset();
    }
    // #endregion
    return { frame, cut };
}
