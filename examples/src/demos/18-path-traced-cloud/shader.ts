/**
 * Demo 18's own WGSL: a volumetric path tracer in one compute kernel, and the pass that shows its accumulation.
 * The `@pmndrs/vdb` module (`vdbModuleWgsl`, profile `majorant`) is prepended to `TRACE_WGSL` by tracer.ts; everything
 * the kernel knows about the grid goes through six of its functions:
 *
 *   vdbWorldToIndex / vdbWorldToIndexDir   the ray in the grid's index space
 *   vdbMajorantInit / vdbMajorantNext      segments of the ray with an upper bound of the density on each
 *   vdbAccessorInit / vdbSample            the trilinear density at a point
 *
 * Delta tracking (where does the path collide next?) and ratio tracking (how much light gets through?) both walk the
 * majorant segments and look the density up only at tentative collisions. A tight bound means few wasted lookups:
 * the kernel counts them so the page can show brick majorants against one global bound.
 *
 * The methods are the textbook ones: delta (Woodcock) tracking, ratio tracking (Novák et al., "Residual ratio
 * tracking", 2014) and Henyey-Greenstein sampling as in "Physically Based Rendering" (4th edition, chapter 11).
 */

/** Bytes of the `Frame` uniform (11 vec4s). */
export const FRAME_BYTES = 176;
/** Floats per pixel in the accumulation buffer: the radiance sum (+ luminance squared), then four counters. */
export const PIXEL_FLOATS = 8;
/** The frame's counter totals: 16 buckets (rows by `y & 15`) of 4 u32 sums, so no sum can pass 2^32. */
export const TOTAL_BUCKETS = 16;
export const TOTALS_BYTES = TOTAL_BUCKETS * 4 * 4;
/** A path stops after this many density lookups (a guard against a frame that never ends; counted as truncated). */
export const MAX_LOOKUPS = 32768;

export const TRACE_WGSL = /* wgsl */ `
struct Frame {
    eye: vec4f,      // xyz: camera position; w: tan(fov / 2)
    right: vec4f,    // xyz: camera right; w: aspect (width / height)
    up: vec4f,       // xyz: camera up; w: extinction per world unit at grid value 1
    forward: vec4f,  // xyz: camera forward; w: Henyey-Greenstein anisotropy g
    toSun: vec4f,    // xyz: unit vector toward the sun; w: single-scattering albedo
    sun: vec4f,      // rgb: the sun's irradiance
    zenith: vec4f,   // rgb: sky radiance straight up
    horizon: vec4f,  // rgb: sky radiance at the horizon
    ground: vec4f,   // rgb: radiance from below the horizon
    size: vec4u,     // x, y: image size; z: index of this sample; w: seed
    opts: vec4u,     // x: grid id in the pool; y: most scattering events per path; z: 1 = transmittance check; w: 1 = jitter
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
const ESCAPED = -1.0;
const MAX_LOOKUPS = ${MAX_LOOKUPS}u;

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

// Uniform in [0, 1).
fn rand() -> f32 {
    rngState = rngState * 747796405u + 2891336453u;
    let w = ((rngState >> ((rngState >> 28u) + 4u)) ^ rngState) * 277803737u;
    return f32(((w >> 22u) ^ w) >> 8u) * (1.0 / 16777216.0);
}

// ---------------------------------------------------------------------------------------------- tracking

// Delta tracking: the distance along the world ray (o, d) to the next real collision, or ESCAPED.
fn nextCollision(o: vec3f, d: vec3f) -> f32 {
    let grid = frame.opts.x;
    let sigma = frame.up.w;
    // The walk and the samples are in index space. d is not renormalized, so t stays a world distance.
    let oIndex = vdbWorldToIndex(grid, o);
    let dIndex = vdbWorldToIndexDir(grid, d);
    var accessor = vdbAccessorInit(grid);
    var walk = vdbMajorantInit(grid, oIndex, dIndex, 0.0, FAR);
    loop {
        let segment = vdbMajorantNext(&walk);      // (t0, t1, bound): every sample on [t0, t1) is <= bound
        if segment.y <= segment.x {
            break;                                 // the ray left the grid
        }
        majorantSteps += 1u;
        let majorant = segment.z * sigma;
        if majorant <= 0.0 {
            continue;                              // an empty brick: crossed without a single lookup
        }
        var t = segment.x;
        loop {
            t -= log(1.0 - rand()) / majorant;     // a tentative collision of the bounding medium
            if t >= segment.y {
                break;                             // it fell past this segment: go on with the next bound
            }
            if densityLookups >= MAX_LOOKUPS {
                truncated = 1u;
                return ESCAPED;
            }
            densityLookups += 1u;
            let density = vdbSample(&accessor, oIndex + dIndex * t) * sigma;
            if rand() * majorant < density {
                return t;                          // a real collision
            }
            // otherwise a null collision: nothing happened, keep going
        }
    }
    return ESCAPED;
}

// Ratio tracking: an unbiased estimate of the transmittance along the world ray (o, d) to infinity.
fn transmittance(o: vec3f, d: vec3f) -> f32 {
    let grid = frame.opts.x;
    let sigma = frame.up.w;
    let oIndex = vdbWorldToIndex(grid, o);
    let dIndex = vdbWorldToIndexDir(grid, d);
    var accessor = vdbAccessorInit(grid);
    var walk = vdbMajorantInit(grid, oIndex, dIndex, 0.0, FAR);
    var through = 1.0;
    loop {
        let segment = vdbMajorantNext(&walk);
        if segment.y <= segment.x {
            break;
        }
        majorantSteps += 1u;
        let majorant = segment.z * sigma;
        if majorant <= 0.0 {
            continue;
        }
        var t = segment.x;
        loop {
            t -= log(1.0 - rand()) / majorant;
            if t >= segment.y {
                break;
            }
            if densityLookups >= MAX_LOOKUPS {
                truncated = 1u;
                return through;
            }
            densityLookups += 1u;
            let density = vdbSample(&accessor, oIndex + dIndex * t) * sigma;
            through *= 1.0 - density / majorant;   // the share of this tentative collision that is null
            if through < 0.02 {
                // Russian roulette: stop most rays that carry almost nothing, without bias.
                if rand() * 0.02 >= through {
                    return 0.0;
                }
                through = 0.02;
            }
        }
    }
    return through;
}

// ---------------------------------------------------------------------------------------------- phase function, sky

// Henyey-Greenstein; cosTheta is between the direction of travel before and after the scattering.
fn phase(cosTheta: f32, g: f32) -> f32 {
    let k = 1.0 + g * g - 2.0 * g * cosTheta;
    return (1.0 - g * g) / (4.0 * PI * k * sqrt(k));
}

// A new direction of travel drawn from the phase function around the old one, w.
fn samplePhase(w: vec3f, g: f32) -> vec3f {
    let u = rand();
    var cosTheta = 1.0 - 2.0 * u;
    if abs(g) > 1e-3 {
        let s = (1.0 - g * g) / (1.0 - g + 2.0 * g * u);
        cosTheta = clamp((1.0 + g * g - s * s) / (2.0 * g), -1.0, 1.0);
    }
    let sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    let phi = 2.0 * PI * rand();
    let helper = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(w.x) > 0.9);
    let a = normalize(cross(w, helper));
    let b = cross(w, a);
    return normalize(a * (sinTheta * cos(phi)) + b * (sinTheta * sin(phi)) + w * cosTheta);
}

// Radiance arriving from direction d, the sun excluded (the sun is added at each scattering event).
fn sky(d: vec3f) -> vec3f {
    if d.y < 0.0 {
        return mix(frame.horizon.rgb, frame.ground.rgb, smoothstep(0.0, 0.2, -d.y));
    }
    return mix(frame.horizon.rgb, frame.zenith.rgb, sqrt(d.y));
}

// ---------------------------------------------------------------------------------------------- one path

fn tracePath(origin: vec3f, direction: vec3f) -> vec3f {
    let g = frame.forward.w;
    let albedo = frame.toSun.w;
    let toSun = frame.toSun.xyz;
    var o = origin;
    var d = direction;
    var radiance = vec3f(0.0);
    var throughput = 1.0;
    loop {
        let t = nextCollision(o, d);
        if t == ESCAPED {
            if truncated == 0u {
                radiance += throughput * sky(d);   // the path left the cloud: it sees the sky
            }
            break;
        }
        if scatterEvents >= frame.opts.y {
            truncated = 1u;                        // the bounce limit: the light this path would still gather is lost
            break;
        }
        scatterEvents += 1u;
        o += d * t;
        throughput *= albedo;
        // Sunlight scattered toward us here, dimmed by the cloud between this point and the sun.
        if any(frame.sun.rgb > vec3f(0.0)) {
            radiance += throughput * phase(dot(d, toSun), g) * transmittance(o, toSun) * frame.sun.rgb;
        }
        d = samplePhase(d, g);
        // Russian roulette on absorbing media, once the path is long.
        if scatterEvents > 8u && throughput < 0.25 {
            if rand() >= throughput * 4.0 {
                break;
            }
            throughput = 0.25;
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
    if frame.opts.w != 0u {
        inPixel = vec2f(rand(), rand());
    }
    let ndc = (vec2f(id.xy) + inPixel) / vec2f(size) * 2.0 - 1.0;
    let tanHalf = frame.eye.w;
    let d = normalize(frame.forward.xyz + frame.right.xyz * (ndc.x * tanHalf * frame.right.w) - frame.up.xyz * (ndc.y * tanHalf));

    var value: vec4f;
    if frame.opts.z == 1u {
        // The check of ?test=1: both trackers on the camera ray. r: ratio tracking; g: 1 when delta tracking
        // finds no collision (a coin whose chance of heads is that same transmittance).
        let ratio = transmittance(frame.eye.xyz, d);
        let free = f32(nextCollision(frame.eye.xyz, d) == ESCAPED);
        value = vec4f(ratio, free, 0.0, 0.0);
    } else {
        let radiance = tracePath(frame.eye.xyz, d);
        let luminance = dot(radiance, vec3f(0.2126, 0.7152, 0.0722));
        value = vec4f(radiance, luminance * luminance);
    }

    let counts = vec4u(majorantSteps, densityLookups, scatterEvents, truncated);
    if frame.size.z == 0u {
        accumulation[index] = Pixel(value, vec4f(counts));   // the first sample replaces the old image
    } else {
        accumulation[index].sum += value;
        accumulation[index].counts += vec4f(counts);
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
export const VIEWS = ["image", "steps", "lookups", "nulls", "transmittance"] as const;
export type View = (typeof VIEWS)[number];

export const PRESENT_WGSL = /* wgsl */ `
struct Pixel {
    sum: vec4f,
    counts: vec4f,
}

struct Display {
    size: vec2u,     // the accumulation's size
    view: u32,       // 0 image, 1 majorant steps, 2 density lookups, 3 null collisions, 4 transmittance check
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
    if display.view == 4u {
        return vec4f(vec3f(pixel.sum.r / n), 1.0);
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
