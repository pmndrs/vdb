/**
 * Demo 18's environment light, GPU half (EX1f-d, issue #68): the equirect map and its sampling table (environment.ts,
 * K6.R2's layout) as two textures, a nearest lookup, importance sampling of the map and the power heuristic. The
 * kernel (shader.ts) uses them for next-event estimation at each scattering event and weights the phase-sampled
 * escape against it (multiple importance sampling), so a small bright sun in the map is found by the light sample and
 * a wide sky by the phase sample, without counting either twice.
 *
 * Every function mirrors one of environment.ts (`examples/test/demo-18-environment.test.ts` checks those against the
 * reference renderer's): `envTexelOf` ↔ `texelOf`, `envTexelPdf` ↔ `texelPdf`, `envSample` ↔ `sampleEnvironment`,
 * `misWeight` ↔ `misWeight`. The sample turns the column edge by the in-texel azimuth with a polynomial, because WGSL's
 * `sin` / `cos` are only accurate to 2^-11, a third of a 4096-wide map's texel (as K6.R2's kernel does), and it returns
 * the SAMPLED texel's radiance and density, never a lookup of the sampled direction.
 */
export const ENVIRONMENT_WGSL = /* wgsl */ `
@group(0) @binding(4) var envMap: texture_2d<f32>;     // rgba32float radiance, row 0 at the zenith
@group(0) @binding(5) var envCdf: texture_2d<f32>;     // r32float sampling table (environment.ts)

fn envSize() -> vec2u {
    return textureDimensions(envMap);
}

// The texel a nearest lookup reads in direction d.
fn envTexelOf(d: vec3f) -> vec2u {
    let u = atan2(d.z, d.x) / (2.0 * PI) + 0.5;
    let v = asin(clamp(d.y, -1.0, 1.0)) / PI + 0.5;
    let size = vec2i(envSize());
    let x = clamp(i32(floor(u * f32(size.x))), 0, size.x - 1);
    let y = clamp(i32(floor((1.0 - v) * f32(size.y))), 0, size.y - 1);
    return vec2u(u32(x), u32(y));
}

// Radiance from direction d (the map times its intensity).
fn envRadiance(d: vec3f) -> vec3f {
    return textureLoad(envMap, envTexelOf(d), 0).rgb * frame.env.x;
}

fn envTable(x: u32, y: u32) -> f32 {
    return textureLoad(envCdf, vec2u(x, y), 0).x;
}

// The interval j with t[j] <= xi < t[j + 1] of table row 'row' (t[0 .. n]).
fn envSearch(row: u32, n: u32, xi: f32) -> u32 {
    var lo = 0u;
    var hi = n;
    loop {
        if hi - lo <= 1u {
            break;
        }
        let mid = (lo + hi) >> 1u;
        if envTable(mid, row) <= xi {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// Density per steradian of texel (x, y): P(y) P(x | y) / (the texel's solid angle).
fn envTexelPdf(x: u32, y: u32) -> f32 {
    let h = envSize().y;
    let py = envTable(y + 1u, h) - envTable(y, h);
    let px = envTable(x + 1u, y) - envTable(x, y);
    let omega = envTable(y, h + 4u);
    return select(0.0, py * px / omega, omega > 0.0);
}

// Density per steradian with which envSample picks direction d (0 for a black map).
fn envPdf(d: vec3f) -> f32 {
    if frame.env.y <= 0.0 {
        return 0.0;
    }
    let t = envTexelOf(d);
    return envTexelPdf(t.x, t.y);
}

// sin and cos of a small angle (at most one texel's azimuth) to f32 precision: a Taylor series of a / 8, doubled 3 times.
fn envSinCos(a: f32) -> vec2f {
    let h = a * 0.125;
    let h2 = h * h;
    var s = h * (1.0 - h2 / 6.0 * (1.0 - h2 / 20.0 * (1.0 - h2 / 42.0 * (1.0 - h2 / 72.0))));
    var c = 1.0 - h2 / 2.0 * (1.0 - h2 / 12.0 * (1.0 - h2 / 30.0 * (1.0 - h2 / 56.0 * (1.0 - h2 / 90.0))));
    for (var k = 0u; k < 3u; k++) {
        let s2 = 2.0 * s * c;
        c = c * c - s * s;
        s = s2;
    }
    return vec2f(s, c);
}

struct EnvSample {
    dir: vec3f,
    radiance: vec3f,
    pdf: f32,
}

// A direction from the map: row, then column, then a point uniform in the texel's solid angle.
fn envSample() -> EnvSample {
    let size = envSize();
    let w = size.x;
    let h = size.y;
    let y = envSearch(h, h, rand());
    let x = envSearch(y, w, rand());
    let sc = envSinCos(2.0 * PI / f32(w) * rand());
    let c0 = envTable(x, h + 1u);
    let s0 = envTable(x, h + 2u);
    let top = envTable(y, h + 3u);
    let bottom = envTable(y + 1u, h + 3u);
    let my = bottom + (top - bottom) * rand();
    let r = sqrt(max(0.0, 1.0 - my * my));
    let dir = normalize(vec3f(r * (c0 * sc.y - s0 * sc.x), my, r * (s0 * sc.y + c0 * sc.x)));
    return EnvSample(dir, textureLoad(envMap, vec2u(x, y), 0).rgb * frame.env.x, envTexelPdf(x, y));
}

// The power heuristic (beta = 2): the weight of a technique with density p against one with density q.
fn misWeight(p: f32, q: f32) -> f32 {
    let r = q / max(max(p, q * 1e-15), 1e-30);
    return 1.0 / (1.0 + r * r);
}
`;
