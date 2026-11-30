// #region tracking-module
import { vdbCheckModule, vdbModuleWgsl, type VDBGridPool, type VDBSlotModuleOptions } from '@pmndrs/vdb';
// #endregion
// #region tracking-twins
import { vdbBrickMajorant, vdbDeltaTrack, vdbMajorantWalk, vdbRatioTrack } from '@pmndrs/vdb/tools';
// #endregion

export function trackingModule(pool: VDBGridPool) {
    // #region tracking-module
    const options: VDBSlotModuleOptions = {
        slot: { group: 0, firstBinding: 0 },
        types: ['float', 'fp8'],
        profile: 'majorant',
        outside: 'zero',
        reader: 'lean',
        // World-space init, a global-bound init for a run-time choice, and the two trackers.
        helpers: ['majorantWorld', 'majorantGlobal', 'deltaTrack', 'ratioTrack'],
        // The trackers call YOUR random function by this name: fn rand() -> f32, uniform in [0, 1).
        random: 'rand',
    };
    vdbCheckModule(pool, options); // types, layout, and a finite global bound for every grid it would need one for

    const kernel = /* wgsl */ `
        var<private> seed: u32;
        fn rand() -> f32 {
            seed = seed * 747796405u + 2891336453u;
            let w = ((seed >> ((seed >> 28u) + 4u)) ^ seed) * 277803737u;
            return f32(((w >> 22u) ^ w) >> 8u) * (1.0 / 16777216.0);
        }

        // Radiance scattered toward the camera by one bounce off a sun in direction toSun (world space).
        fn singleScatter(grid: u32, o: vec3f, d: vec3f, toSun: vec3f, sigma: vec3f) -> vec3f {
            var acc = vdbAccessorInit(grid);
            var walk = vdbMajorantInitWorld(grid, o, d, 0.0, 1e30);
            let hit = vdbDeltaTrack(&walk, &acc, sigma.x, 4096u);     // the next real collision
            if !hit.hit {
                return vec3f(0.0);
            }
            var toLight = vdbMajorantInitWorld(grid, o + d * hit.t, toSun, 0.0, 1e30);
            let through = vdbRatioTrack(&toLight, &acc, sigma, 0.02, 4096u); // per-channel transmittance
            return through.value / (4.0 * 3.14159265);
        }`;
    return vdbModuleWgsl(options) + kernel;
    // #endregion
}

export function trackingTwins(image: Uint32Array, worldToIndex: Float64Array) {
    // #region tracking-twins
    const bricks = vdbBrickMajorant(image, { outside: 'zero' });
    const random = Math.random; // or your shader's generator, to follow one GPU path draw for draw

    // vdbMajorantInit + vdbMajorantNext until the walk ends: [{ t0, t1, max, min, lookups }, …]
    const segments = vdbMajorantWalk(image, bricks, [0, 0, -50], [0, 0, 1], { outside: 'zero' });

    // vdbMajorantInitWorld + vdbDeltaTrack: the next collision along a world-space ray.
    const hit = vdbDeltaTrack(image, bricks, [0, 1, -3], [0, 0, 1], { outside: 'zero', worldToIndex, sigma: 8, random });

    // vdbRatioTrack: the transmittance per channel, three extinctions under one majorant.
    const through = vdbRatioTrack(image, bricks, [0, 1, -3], [0, 0, 1], { outside: 'zero', worldToIndex, sigma: [8, 6, 3], cutoff: 0.02, random });
    // #endregion
    return { segments, hit, through };
}
