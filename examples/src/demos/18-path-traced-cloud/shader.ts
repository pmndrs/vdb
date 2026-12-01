/**
 * Demo 18's own WGSL: a volumetric path tracer in one compute kernel, and the pass that shows its accumulation.
 * The `@pmndrs/vdb` module (`vdbModuleWgsl`, profile `majorant` with its tracking helpers) is prepended to
 * `TRACE_WGSL` by tracer.ts. Everything the kernel knows about the grid goes through five of its functions:
 *
 *   vdbAccessorInit                               a reader of one grid (it remembers the last leaf it touched)
 *   vdbMajorantInitWorld / vdbMajorantInitGlobal  a walk along a ray: segments with an upper bound of the density on
 *                                                 each, from the grid's bricks or from its one global bound
 *   vdbDeltaTrack                                 where does the ray collide next?
 *   vdbRatioTrack                                 how much light gets through, per colour channel?
 *
 * The trackers look the density up only at tentative collisions, and a tight bound means few wasted lookups: they
 * report their steps and lookups, so the page can show brick bounds against the global one. They draw their random
 * numbers from this kernel's own `rand()` (the module option `random: 'rand'`).
 *
 * The methods are the textbook ones: delta (Woodcock) tracking, ratio tracking (Novák et al., "Residual ratio
 * tracking", 2014), spectral tracking with one majorant for all channels (Kutz et al., 2017, in the simple form a
 * shared density grid allows) and Henyey-Greenstein sampling as in "Physically Based Rendering" (4th edition,
 * chapter 11).
 */

/** Bytes of the `Frame` uniform (14 vec4s). */
export const FRAME_BYTES = 224;
/** Floats per pixel in the accumulation buffer: the radiance sum (+ luminance squared), then four counters. */
export const PIXEL_FLOATS = 8;
/** The frame's counter totals: 16 buckets (rows by `y & 15`) of 4 u32 sums, so no sum can pass 2^32. */
export const TOTAL_BUCKETS = 16;
export const TOTALS_BYTES = TOTAL_BUCKETS * 4 * 4;
/** A path stops after this many density lookups (a guard against a frame that never ends; counted as truncated). */
export const MAX_LOOKUPS = 32768;
/** Shadow rays play Russian roulette once less than this share of the light is left. */
export const SHADOW_CUTOFF = 0.02;
/** What the kernel computes per pixel: a path, or one of the checks of `?test=1` (checks.ts). */
export const MODES = ["path", "transmittance", "phase", "ray", "environment"] as const;
export type Mode = (typeof MODES)[number];

/**
 * The walk along the world ray (o, d), for the module with `majorant: 'brick'`: the grid's bricks, or its one global
 * bound when the page asks for it. The direction is not renormalized in the grid's index space, so the walk's t stays
 * a world distance.
 */
export const WALK_BRICKS_WGSL = /* wgsl */ `
fn startWalk(o: vec3f, d: vec3f) -> VdbMajorantIter {
    let grid = frame.opts.x;
    if (frame.opts.w & 2u) != 0u {
        return vdbMajorantInitGlobal(grid, vdbWorldToIndex(grid, o), vdbWorldToIndexDir(grid, d), 0.0, FAR);
    }
    return vdbMajorantInitWorld(grid, o, d, 0.0, FAR);
}
`;

/**
 * The same walk for the module with `majorant: 'nodeMax'` (EX1f-d): an HDDA over the grid's own tree, each segment
 * bounded by the node statistics NanoVDB stores (leaf, lower, upper and root maxima). Nothing to build; the module
 * needs the vendored reader (the tree walk).
 */
export const WALK_NODE_MAX_WGSL = /* wgsl */ `
fn startWalk(o: vec3f, d: vec3f) -> VdbMajorantIter {
    return vdbMajorantInitWorld(frame.opts.x, o, d, 0.0, FAR);
}
`;

export const TRACE_WGSL = /* wgsl */ `
struct Frame {
    eye: vec4f,         // xyz: camera position; w: tan(fov / 2)
    right: vec4f,       // xyz: camera right; w: aspect (width / height)
    up: vec4f,          // xyz: camera up; w: single-scattering albedo
    forward: vec4f,     // xyz: camera forward
    toSun: vec4f,       // xyz: unit vector toward the sun
    sun: vec4f,         // rgb: the sun's irradiance
    zenith: vec4f,      // rgb: sky radiance straight up
    horizon: vec4f,     // rgb: sky radiance at the horizon
    ground: vec4f,      // rgb: radiance from below the horizon
    extinction: vec4f,  // rgb: extinction per world unit at grid value 1, per colour channel
    phase: vec4f,       // x: g of the forward lobe; y: g of the back lobe; z: the back lobe's share (0: one lobe)
    size: vec4u,        // x, y: image size; z: index of this sample; w: seed
    opts: vec4u,        // x: grid id in the pool; y: most scattering events per path; z: mode; w: bit 0 jitter, bit 1 global bound, bit 2 environment map
    env: vec4f,         // x: the map's intensity; y: 1 when the map has light to sample (environment-wgsl.ts)
}

struct Pixel {
    sum: vec4f,      // rgb: radiance summed over the samples; a: luminance squared (for the noise estimate)
    counts: vec4f,   // majorant steps, density lookups, scattering events, truncated paths (sums)
}

struct Totals {
    buckets: array<atomic<u32>, ${TOTAL_BUCKETS * 4}>,
}

@group(0) @binding(1) var<uniform> frame: Frame;
@group(0) @binding(2) var<storage, read_write> accumulation: array<Pixel>;
@group(0) @binding(3) var<storage, read_write> totals: Totals;

const PI = 3.14159265358979;
const FAR = 1e30;
const MAX_LOOKUPS = ${MAX_LOOKUPS}u;
const SHADOW_CUTOFF = ${SHADOW_CUTOFF};

// What this path cost, for the debug views.
var<private> majorantSteps: u32;
var<private> densityLookups: u32;
var<private> scatterEvents: u32;
var<private> truncated: u32;

// ---------------------------------------------------------------------------------------------- random numbers (PCG)

var<private> rngState: u32;

fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

fn seedRandom(pixel: u32, sampleIndex: u32, seed: u32) {
    rngState = pcg(pixel + pcg(sampleIndex + pcg(seed)));
}

// Uniform in [0, 1). The library's trackers call it too (module option random: 'rand').
fn rand() -> f32 {
    rngState = rngState * 747796405u + 2891336453u;
    let w = ((rngState >> ((rngState >> 28u) + 4u)) ^ rngState) * 277803737u;
    return f32(((w >> 22u) ^ w) >> 8u) * (1.0 / 16777216.0);
}

// ---------------------------------------------------------------------------------------------- the two trackers

fn largest(v: vec3f) -> f32 {
    return max(v.x, max(v.y, v.z));
}

fn count(steps: u32, lookups: u32, cut: bool) {
    majorantSteps += steps;
    densityLookups += lookups;
    truncated |= u32(cut);
}

// Delta tracking: the next collision of the ray with the medium of the densest colour channel.
fn nextCollision(acc: ptr<function, VdbAccessor>, o: vec3f, d: vec3f) -> VdbCollision {
    var walk = startWalk(o, d);
    let hit = vdbDeltaTrack(&walk, acc, largest(frame.extinction.rgb), MAX_LOOKUPS - min(densityLookups, MAX_LOOKUPS));
    count(hit.steps, hit.lookups, hit.truncated);
    return hit;
}

// Ratio tracking: an unbiased estimate of how much light gets through along the ray to infinity, per channel.
fn transmittance(acc: ptr<function, VdbAccessor>, o: vec3f, d: vec3f) -> vec3f {
    var walk = startWalk(o, d);
    let through = vdbRatioTrack(&walk, acc, frame.extinction.rgb, SHADOW_CUTOFF, MAX_LOOKUPS - min(densityLookups, MAX_LOOKUPS));
    count(through.steps, through.lookups, through.truncated);
    return through.value;
}

// ---------------------------------------------------------------------------------------------- phase function, sky

fn henyeyGreenstein(cosTheta: f32, g: f32) -> f32 {
    let k = 1.0 + g * g - 2.0 * g * cosTheta;
    return (1.0 - g * g) / (4.0 * PI * k * sqrt(k));
}

// One or two Henyey-Greenstein lobes; cosTheta is between the direction of travel before and after the scattering.
fn phase(cosTheta: f32) -> f32 {
    return mix(henyeyGreenstein(cosTheta, frame.phase.x), henyeyGreenstein(cosTheta, frame.phase.y), frame.phase.z);
}

// The cosine of a scattering angle drawn from the phase function: pick a lobe, then invert its distribution.
fn samplePhaseCosine() -> f32 {
    var g = frame.phase.x;
    if rand() < frame.phase.z {
        g = frame.phase.y;
    }
    let u = rand();
    if abs(g) < 1e-3 {
        return 1.0 - 2.0 * u;
    }
    let s = (1.0 - g * g) / (1.0 - g + 2.0 * g * u);
    return clamp((1.0 + g * g - s * s) / (2.0 * g), -1.0, 1.0);
}

// A new direction of travel around the old one, w.
fn samplePhase(w: vec3f) -> vec3f {
    let cosTheta = samplePhaseCosine();
    let sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    let phi = 2.0 * PI * rand();
    let helper = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(w.x) > 0.9);
    let a = normalize(cross(w, helper));
    let b = cross(w, a);
    return normalize(a * (sinTheta * cos(phi)) + b * (sinTheta * sin(phi)) + w * cosTheta);
}

fn useMap() -> bool {
    return (frame.opts.w & 4u) != 0u;
}

// Radiance arriving from direction d, the sun excluded (the sun is added at each scattering event): the procedural
// sky, or the environment map.
fn sky(d: vec3f) -> vec3f {
    if useMap() {
        return envRadiance(d);
    }
    if d.y < 0.0 {
        return mix(frame.horizon.rgb, frame.ground.rgb, smoothstep(0.0, 0.2, -d.y));
    }
    return mix(frame.horizon.rgb, frame.zenith.rgb, sqrt(d.y));
}

// ---------------------------------------------------------------------------------------------- one path

fn tracePath(origin: vec3f, direction: vec3f) -> vec3f {
    let albedo = frame.up.w;
    let toSun = frame.toSun.xyz;
    // The channels share the density grid, so one walk serves all three: collisions are found for the densest
    // channel, and each is a real one for channel c with this probability (1 for a grey medium).
    let real = frame.extinction.rgb / largest(frame.extinction.rgb);
    var acc = vdbAccessorInit(frame.opts.x);
    var o = origin;
    var d = direction;
    var radiance = vec3f(0.0);
    var throughput = vec3f(1.0);
    // The density of the phase sample that chose d (0: the camera ray, which sees the sky with weight 1).
    var phasePdf = 0.0;
    loop {
        let hit = nextCollision(&acc, o, d);
        if !hit.hit {
            if truncated == 0u {
                // The path left the cloud: it sees the sky. With the map, a bounce's escape shares the map's light
                // with the light samples below (multiple importance sampling).
                var weight = 1.0;
                if useMap() && phasePdf > 0.0 {
                    weight = misWeight(phasePdf, envPdf(d));
                }
                radiance += throughput * sky(d) * weight;
            }
            break;
        }
        o += d * hit.t;
        // Scatter, or pass through (a null collision for the thinner channels)? One choice for the whole path,
        // weighted so that every channel keeps its own expectation.
        let scattered = throughput * real * albedo;
        let passed = throughput * (vec3f(1.0) - real);
        if largest(scattered) + largest(passed) <= 0.0 {
            break;                                 // nothing left to carry (albedo 0)
        }
        let chance = largest(scattered) / (largest(scattered) + largest(passed));
        if chance < 1.0 && rand() >= chance {
            throughput = passed / (1.0 - chance);
            continue;
        }
        throughput = scattered / chance;
        if scatterEvents >= frame.opts.y {
            truncated = 1u;                        // the bounce limit: the light this path would still gather is lost
            break;
        }
        scatterEvents += 1u;
        // Sunlight scattered toward us here, dimmed by the cloud between this point and the sun.
        if any(frame.sun.rgb > vec3f(0.0)) {
            radiance += throughput * phase(dot(d, toSun)) * transmittance(&acc, o, toSun) * frame.sun.rgb;
        }
        // The environment map's light sample (next-event estimation), weighted against the phase sample.
        if useMap() && frame.env.y > 0.0 {
            let light = envSample();
            if light.pdf > 0.0 {
                let f = phase(dot(d, light.dir));
                radiance += throughput * f * transmittance(&acc, o, light.dir) * light.radiance * (misWeight(light.pdf, f) / light.pdf);
            }
        }
        let next = samplePhase(d);
        phasePdf = phase(dot(d, next));
        d = next;
        // Russian roulette on absorbing media, once the path is long.
        let weight = largest(throughput);
        if scatterEvents > 8u && weight < 0.25 {
            if rand() * 0.25 >= weight {
                break;
            }
            throughput *= 0.25 / weight;
        }
    }
    return radiance;
}

@compute @workgroup_size(8, 8)
fn trace(@builtin(global_invocation_id) id: vec3u) {
    let size = frame.size.xy;
    if any(id.xy >= size) {
        return;
    }
    let index = id.y * size.x + id.x;
    seedRandom(index, frame.size.z, frame.size.w);
    majorantSteps = 0u;
    densityLookups = 0u;
    scatterEvents = 0u;
    truncated = 0u;

    // The camera ray through a random point of the pixel.
    var inPixel = vec2f(0.5);
    if (frame.opts.w & 1u) != 0u {
        inPixel = vec2f(rand(), rand());
    }
    let ndc = (vec2f(id.xy) + inPixel) / vec2f(size) * 2.0 - 1.0;
    let tanHalf = frame.eye.w;
    let d = normalize(frame.forward.xyz + frame.right.xyz * (ndc.x * tanHalf * frame.right.w) - frame.up.xyz * (ndc.y * tanHalf));

    var value: vec4f;
    var sampled = vec3f(0.0);   // mode 4: the sampled texel's radiance
    let mode = frame.opts.z;
    if mode == 0u {
        let radiance = tracePath(frame.eye.xyz, d);
        let luminance = dot(radiance, vec3f(0.2126, 0.7152, 0.0722));
        value = vec4f(radiance, luminance * luminance);
    } else if mode == 2u {
        // Check of the phase function: the sampled cosine and its square, and the density's integral and mean
        // cosine by uniform sampling of the sphere (checks.ts knows what each must average to).
        let c = samplePhaseCosine();
        let u = 1.0 - 2.0 * rand();
        value = vec4f(c, c * c, 4.0 * PI * phase(u), 4.0 * PI * phase(u) * u);
    } else if mode == 4u {
        // Check of the map's sampling (environment-wgsl.ts): the direction and its density; the counters below
        // carry the sampled radiance instead (checks.ts repeats each draw on the CPU).
        let s = envSample();
        value = vec4f(s.dir, s.pdf);
        sampled = s.radiance;
    } else {
        // Checks of the trackers: both on the camera ray (mode 1), or on the one ray (eye, forward) with a
        // different random stream per pixel (mode 3, which checks.ts repeats on the CPU draw for draw).
        // rgb: ratio tracking; a: delta tracking, 1 when it finds no collision (a coin whose chance of heads is the
        // transmittance), or in mode 3 the collision's distance (-1: none).
        var ray = d;
        if mode == 3u {
            ray = frame.forward.xyz;
        }
        var acc = vdbAccessorInit(frame.opts.x);
        let through = transmittance(&acc, frame.eye.xyz, ray);
        let hit = nextCollision(&acc, frame.eye.xyz, ray);
        value = vec4f(through, f32(!hit.hit));
        if mode == 3u {
            value.a = select(-1.0, hit.t, hit.hit);
        }
    }

    let counts = vec4u(majorantSteps, densityLookups, scatterEvents, truncated);
    var countsOut = vec4f(counts);
    if mode == 4u {
        countsOut = vec4f(sampled, 0.0);
    }
    if frame.size.z == 0u {
        accumulation[index] = Pixel(value, countsOut);   // the first sample replaces the old image
    } else {
        accumulation[index].sum += value;
        accumulation[index].counts += countsOut;
    }
    let bucket = (id.y & ${TOTAL_BUCKETS - 1}u) * 4u;
    atomicAdd(&totals.buckets[bucket], counts.x);
    atomicAdd(&totals.buckets[bucket + 1u], counts.y);
    atomicAdd(&totals.buckets[bucket + 2u], counts.z);
    atomicAdd(&totals.buckets[bucket + 3u], counts.w);
}
`;

/** Bytes of the `Display` uniform. */
export const DISPLAY_BYTES = 32;

/** What the present pass shows: the image, or one of the per-path counters as a heat map. */
export const VIEWS = ["image", "steps", "lookups", "nulls"] as const;
export type View = (typeof VIEWS)[number];

export const PRESENT_WGSL = /* wgsl */ `
struct Pixel {
    sum: vec4f,
    counts: vec4f,
}

struct Display {
    size: vec2u,     // the accumulation's size
    view: u32,       // 0 image, 1 majorant steps, 2 density lookups, 3 null collisions
    pad: u32,
    samples: f32,    // samples accumulated per pixel
    exposure: f32,
    heatMax: f32,    // the count per path at the top of the heat scale
    pad2: f32,
}

@group(0) @binding(0) var<uniform> display: Display;
@group(0) @binding(1) var<storage, read> accumulation: array<Pixel>;

struct VertexOut {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VertexOut {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return VertexOut(vec4f(p * 2.0 - 1.0, 0.0, 1.0), vec2f(p.x, 1.0 - p.y));
}

// ACES filmic (the fit three.js uses), then the sRGB curve.
fn toneMap(color: vec3f) -> vec3f {
    let toAces = mat3x3f(0.59719, 0.07600, 0.02840, 0.35458, 0.90834, 0.13383, 0.04823, 0.01566, 0.83777);
    let fromAces = mat3x3f(1.60475, -0.10208, -0.00327, -0.53108, 1.10813, -0.07276, -0.07367, -0.00605, 1.07602);
    let v = toAces * (color / 0.6);
    let fit = (v * (v + 0.0245786) - 0.000090537) / (v * (0.983729 * v + 0.432951) + 0.238081);
    let c = clamp(fromAces * fit, vec3f(0.0), vec3f(1.0));
    return select(1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, c * 12.92, c < vec3f(0.0031308));
}

// Black, blue, magenta, orange, yellow, white.
fn heat(x: f32) -> vec3f {
    let stops = array<vec3f, 6>(vec3f(0.0, 0.0, 0.02), vec3f(0.1, 0.12, 0.6), vec3f(0.65, 0.12, 0.55), vec3f(0.95, 0.42, 0.12), vec3f(1.0, 0.86, 0.3), vec3f(1.0));
    let s = clamp(x, 0.0, 1.0) * 5.0;
    let i = min(u32(s), 4u);
    return mix(stops[i], stops[i + 1u], s - f32(i));
}

@fragment
fn fs(in: VertexOut) -> @location(0) vec4f {
    let p = min(vec2u(in.uv * vec2f(display.size)), display.size - vec2u(1u));
    let pixel = accumulation[p.y * display.size.x + p.x];
    let n = max(display.samples, 1.0);
    if display.view == 0u {
        return vec4f(toneMap(pixel.sum.rgb / n * display.exposure), 1.0);
    }
    var count = pixel.counts.x;                        // majorant steps
    if display.view == 2u {
        count = pixel.counts.y;                        // density lookups
    } else if display.view == 3u {
        count = pixel.counts.y - pixel.counts.z;       // lookups that were not a scattering event
    }
    // a log scale: 1, 10 and 100 per path are equally far apart
    return vec4f(heat(log2(1.0 + count / n) / log2(1.0 + display.heatMax)), 1.0);
}
`;
