// #region level-set-velocity-traa
import { RenderPipeline } from 'three/webgpu';
import { mrt, output, pass } from 'three/tsl';
import { traa } from 'three/addons/tsl/display/TRAANode.js';
import { VDBLevelSetVelocityNode } from '@pmndrs/vdb/three';
// #endregion

import type { PerspectiveCamera, Scene, WebGPURenderer } from 'three/webgpu';

export function levelSetVelocityTraa(renderer: WebGPURenderer, scene: Scene, camera: PerspectiveCamera): VDBLevelSetVelocityNode {
    // #region level-set-velocity-traa
    // One node for the whole pass: the hit's velocity for level-set materials, three's `velocity` for other meshes.
    const hitVelocity = new VDBLevelSetVelocityNode();
    const scenePass = pass(scene, camera);
    scenePass.setMRT(mrt({ output, velocity: hitVelocity }));
    // three's TRAA jitters the camera and gives its unjittered projection to three's velocity node; ours reads it.
    const resolved = traa(scenePass.getTextureNode('output'), scenePass.getTextureNode('depth'), scenePass.getTextureNode('velocity'), camera);
    const pipeline = new RenderPipeline(renderer, resolved);
    renderer.setAnimationLoop(() => pipeline.render());
    // At a camera cut or an aspect change: hitVelocity.reset();
    // #endregion
    return hitVelocity;
}
