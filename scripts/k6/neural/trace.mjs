// Portions derived from mjurczyk/openvdb (MIT), commit 75e7345 (v0.26.0): scripts/neural-indirect/trace.mjs.
// Copyright (c) mjurczyk/openvdb contributors. Licensed under the MIT License (see packages/vdb/THIRD_PARTY_NOTICES.md).
// Changes (K6.N): a ratio-tracking next-event option (nee: 'ratio') and a bounce cap next to his light-depth grid; the estimator is otherwise his.
// Divergences: DIVERGES.md (K6.N rows).
// NOTE Reference path tracer of the neural indirect light. The medium is the world shadow grid (trilinear extinction,
// clamped at the edge texels, nothing outside the grid box), lit by one directional light of irradiance 1.
// It estimates the scattered fluence at a point: the integral over all directions of the radiance that was
// scattered one or more times before it arrives. That is total - direct of a shadow slot (isotropic weight 1).
// Delta tracking with a majorant for each trilinear cell, next event estimation with a grid of the optical depth
// to the light, Henyey-Greenstein phase (trainingPhaseG) at each scattering. K6.Nb2: or a dual-lobe phase (a `phase`
// object { g1, g2, w }: (1 − w) HG(g1) + w HG(g2), the core's 'dual-lobe'); a number g is HG g as before.

const maxBounces = 4096;

// K6.Nb: a work counter (trilinear density lookups: the estimator's dominant cost), so target variants can be compared at
// equal work without a timing. Per thread (each worker has its own module).
export const traceWork = { lookups: 0 };

// NOTE Trilinear cells are between voxel centres. Cell c (-1 to resolution - 1 on each axis) has the voxels c and c + 1.
// Its majorant is the largest extinction of its 8 corners (edge voxels clamped).
const buildMajorants = (resolution, data) => {
  const cells = resolution + 1;
  const majorants = new Float32Array(cells * cells * cells);
  const clampIndex = (value) => Math.min(Math.max(value, 0), resolution - 1);

  for (let z = 0; z < cells; z++) {
    for (let y = 0; y < cells; y++) {
      for (let x = 0; x < cells; x++) {
        let max = 0;

        for (let i = 0; i < 8; i++) {
          const vx = clampIndex(x - 1 + (i & 1));
          const vy = clampIndex(y - 1 + ((i >> 1) & 1));
          const vz = clampIndex(z - 1 + ((i >> 2) & 1));

          max = Math.max(max, data[(vx + (vy + vz * resolution) * resolution) * 2]);
        }

        majorants[x + (y + z * cells) * cells] = max;
      }
    }
  }

  return majorants;
};

// NOTE Trilinear value of a scalar voxel field in voxel coordinates (voxel centres at integer + 0.5), edges clamped
const trilinear = (field, stride, offset, resolution, gx, gy, gz) => {
  traceWork.lookups++;

  const fx = Math.min(Math.max(gx - 0.5, 0), resolution - 1);
  const fy = Math.min(Math.max(gy - 0.5, 0), resolution - 1);
  const fz = Math.min(Math.max(gz - 0.5, 0), resolution - 1);
  const x0 = Math.min(fx | 0, resolution - 1);
  const y0 = Math.min(fy | 0, resolution - 1);
  const z0 = Math.min(fz | 0, resolution - 1);
  const x1 = Math.min(x0 + 1, resolution - 1);
  const y1 = Math.min(y0 + 1, resolution - 1);
  const z1 = Math.min(z0 + 1, resolution - 1);
  const bx = fx - x0;
  const by = fy - y0;
  const bz = fz - z0;
  const r = resolution;
  const at = (x, y, z) => field[(x + (y + z * r) * r) * stride + offset];
  const c00 = at(x0, y0, z0) + (at(x1, y0, z0) - at(x0, y0, z0)) * bx;
  const c10 = at(x0, y1, z0) + (at(x1, y1, z0) - at(x0, y1, z0)) * bx;
  const c01 = at(x0, y0, z1) + (at(x1, y0, z1) - at(x0, y0, z1)) * bx;
  const c11 = at(x0, y1, z1) + (at(x1, y1, z1) - at(x0, y1, z1)) * bx;
  const c0 = c00 + (c10 - c00) * by;
  const c1 = c01 + (c11 - c01) * by;

  return c0 + (c1 - c0) * bz;
};

// NOTE Optical depth from each voxel centre to the light, along lightDirection (in voxel space), to the grid box exit.
// Steps of a quarter voxel, trilinear extinction.
// NOTE Optical depth from a voxel-space point to the grid box exit along the light, quarter-voxel midpoint steps.
const marchLightDepth = (scene, gx, gy, gz) => {
  const { resolution, data, lightVoxelDirection, lightStepWorld } = scene;
  const [dx, dy, dz] = lightVoxelDirection;
  const step = 0.25;
  let depth = 0;

  while (gx >= 0 && gx <= resolution && gy >= 0 && gy <= resolution && gz >= 0 && gz <= resolution) {
    gx += dx * step * 0.5;
    gy += dy * step * 0.5;
    gz += dz * step * 0.5;
    depth += trilinear(data, 2, 0, resolution, gx, gy, gz) * step * lightStepWorld;
    gx += dx * step * 0.5;
    gy += dy * step * 0.5;
    gz += dz * step * 0.5;

    if (depth > 60) {
      break;
    }
  }

  return depth;
};

const buildLightDepths = (scene) => {
  const { resolution } = scene;
  const depths = new Float32Array(resolution ** 3);

  for (let z = 0; z < resolution; z++) {
    for (let y = 0; y < resolution; y++) {
      for (let x = 0; x < resolution; x++) {
        depths[x + (y + z * resolution) * resolution] = marchLightDepth(scene, x + 0.5, y + 0.5, z + 0.5);
      }
    }
  }

  return depths;
};

// NOTE Scene of one medium and one light. lightDirection: unit world direction to the light.
// Path tracing is in voxel space (voxel side 1 on each axis). Distances in voxel space are converted to world
// length per direction for the optical depth.
export const createTraceScene = (grid, data, lightDirection, albedo) => {
  const { resolution, voxel } = grid;
  const toVoxel = (direction) => {
    const v = [direction[0] / voxel[0], direction[1] / voxel[1], direction[2] / voxel[2]];
    const length = Math.hypot(v[0], v[1], v[2]);

    // NOTE World length of one voxel-space unit along this direction
    return { direction: [v[0] / length, v[1] / length, v[2] / length], world: 1 / length };
  };
  const light = toVoxel(lightDirection);
  const scene = {
    grid,
    resolution,
    data,
    voxel,
    albedo,
    lightDirection,
    lightVoxelDirection: light.direction,
    lightStepWorld: light.world,
    majorants: buildMajorants(resolution, data),
    toVoxel,
  };

  // K6.Nb: the light-depth grid is built when the 'grid' next-event estimate first reads it (the other estimates never do)
  let lightDepths = null;

  Object.defineProperty(scene, 'lightDepths', { get: () => (lightDepths ??= buildLightDepths(scene)) });

  return scene;
};

const henyeyGreenstein = (cosTheta, g) => {
  const g2 = g * g;

  return (1 - g2) / (4 * Math.PI * Math.pow(Math.max(1 + g2 - 2 * g * cosTheta, 1e-6), 1.5));
};

// K6.Nb2: a phase as { g1, g2, w } (a number g: HG g, w 0). The mean cosine is (1 − w) g1 + w g2.
export const phaseLobes = (phase) => (typeof phase === 'number' ? { g1: phase, g2: phase, w: 0 } : phase);
export const phaseMeanCosine = (phase) => {
  const { g1, g2, w } = phaseLobes(phase);

  return (1 - w) * g1 + w * g2;
};

// K6.Nb2: the phase value of a dual-lobe phase (HG when w is 0: the same numbers as before)
const phaseValue = (cosTheta, lobes) =>
  lobes.w > 0 ? (1 - lobes.w) * henyeyGreenstein(cosTheta, lobes.g1) + lobes.w * henyeyGreenstein(cosTheta, lobes.g2) : henyeyGreenstein(cosTheta, lobes.g1);

// NOTE World direction of a new scattering direction, Henyey-Greenstein around direction
const sampleHenyeyGreenstein = (direction, g, random, out) => {
  const u = random();
  let cosTheta;

  if (Math.abs(g) < 1e-3) {
    cosTheta = 1 - 2 * u;
  } else {
    const s = (1 - g * g) / (1 - g + 2 * g * u);

    cosTheta = (1 + g * g - s * s) / (2 * g);
  }

  const sinTheta = Math.sqrt(Math.max(0, 1 - cosTheta * cosTheta));
  const phi = 2 * Math.PI * random();
  const [x, y, z] = direction;
  // NOTE Orthonormal basis (Duff et al. 2017)
  const sign = z >= 0 ? 1 : -1;
  const a = -1 / (sign + z);
  const b = x * y * a;
  const t = [1 + sign * x * x * a, sign * b, -sign * x];
  const bt = [b, sign + y * y * a, -y];
  const cp = Math.cos(phi) * sinTheta;
  const sp = Math.sin(phi) * sinTheta;

  out[0] = t[0] * cp + bt[0] * sp + x * cosTheta;
  out[1] = t[1] * cp + bt[1] * sp + y * cosTheta;
  out[2] = t[2] * cp + bt[2] * sp + z * cosTheta;

  const length = Math.hypot(out[0], out[1], out[2]);

  out[0] /= length;
  out[1] /= length;
  out[2] /= length;

  return out;
};

// K6.Nb2: a new direction from a phase { g1, g2, w } around `direction`: a dual-lobe phase picks its lobe first (one more
// random number), an HG phase draws exactly as before
export const samplePhase = (direction, lobes, random, out) =>
  sampleHenyeyGreenstein(direction, lobes.w > 0 && random() < lobes.w ? lobes.g2 : lobes.g1, random, out);

const position = [0, 0, 0];

// NOTE Delta tracking from position (voxel space) along the world direction. Returns true at a real collision
// (position moves there), false when the path leaves the grid box.
const trackCollision = (scene, worldDirection, random) => {
  const { resolution, data, majorants } = scene;
  const cells = resolution + 1;
  const { direction, world } = scene.toVoxel(worldDirection);
  const [dx, dy, dz] = direction;

  for (let guard = 0; guard < 1000000; guard++) {
    const [gx, gy, gz] = position;

    if (gx < 0 || gx > resolution || gy < 0 || gy > resolution || gz < 0 || gz > resolution) {
      return false;
    }

    // NOTE Trilinear cell (between voxel centres) and the distance to its exit
    const cx = Math.floor(gx - 0.5);
    const cy = Math.floor(gy - 0.5);
    const cz = Math.floor(gz - 0.5);
    const exitAxis = (g, c, d) => (d > 0 ? (c + 1.5 - g) / d : d < 0 ? (c + 0.5 - g) / d : Infinity);
    const exit = Math.min(exitAxis(gx, cx, dx), exitAxis(gy, cy, dy), exitAxis(gz, cz, dz)) + 1e-5;
    const majorant = majorants[cx + 1 + (cy + 1 + (cz + 1) * cells) * cells] * world;

    if (majorant <= 0) {
      position[0] += dx * exit;
      position[1] += dy * exit;
      position[2] += dz * exit;
      continue;
    }

    const distance = -Math.log(1 - random()) / majorant;

    if (distance >= exit) {
      position[0] += dx * exit;
      position[1] += dy * exit;
      position[2] += dz * exit;
      continue;
    }

    position[0] += dx * distance;
    position[1] += dy * distance;
    position[2] += dz * distance;

    if (
      position[0] < 0 ||
      position[1] < 0 ||
      position[2] < 0 ||
      position[0] > resolution ||
      position[1] > resolution ||
      position[2] > resolution
    ) {
      return false;
    }

    const extinction = trilinear(data, 2, 0, resolution, position[0], position[1], position[2]) * world;

    if (random() * majorant < extinction) {
      return true;
    }
  }

  return false;
};

// NOTE Ratio tracking (Novak et al. 2014) of the transmittance from a voxel-space point toward the light, to the grid
// box exit. Unbiased for any majorant that bounds the trilinear extinction of the cell (the corner maximum does).
const ratioTransmittance = (scene, from, random) => {
  const { resolution, data, majorants, lightDirection } = scene;
  const cells = resolution + 1;
  const { direction, world } = scene.toVoxel(lightDirection);
  let [gx, gy, gz] = from;
  let transmittance = 1;

  for (let guard = 0; guard < 1000000; guard++) {
    if (gx < 0 || gx > resolution || gy < 0 || gy > resolution || gz < 0 || gz > resolution) {
      return transmittance;
    }

    const cx = Math.floor(gx - 0.5);
    const cy = Math.floor(gy - 0.5);
    const cz = Math.floor(gz - 0.5);
    const exitAxis = (g, c, d) => (d > 0 ? (c + 1.5 - g) / d : d < 0 ? (c + 0.5 - g) / d : Infinity);
    const exit = Math.min(exitAxis(gx, cx, direction[0]), exitAxis(gy, cy, direction[1]), exitAxis(gz, cz, direction[2])) + 1e-5;
    const majorant = majorants[cx + 1 + (cy + 1 + (cz + 1) * cells) * cells] * world;
    const distance = majorant > 0 ? -Math.log(1 - random()) / majorant : Infinity;
    const step = Math.min(distance, exit);

    gx += direction[0] * step;
    gy += direction[1] * step;
    gz += direction[2] * step;

    if (distance < exit) {
      if (gx < 0 || gx > resolution || gy < 0 || gy > resolution || gz < 0 || gz > resolution) {
        return transmittance;
      }

      transmittance *= 1 - (trilinear(data, 2, 0, resolution, gx, gy, gz) * world) / majorant;

      if (transmittance < 0.05) {
        if (random() >= 0.5) {
          return 0;
        }

        transmittance *= 2;
      }
    }
  }

  return transmittance;
};

const pathDirection = [0, 0, 0];
const nextDirection = [0, 0, 0];

// NOTE Scattered fluence / light irradiance at a voxel-space point, from paths in uniform directions.
// Returns { mean, variance } of the estimate.
// options.bootstrap (K6.Nb): { at, fluence(voxelPoint) } ends each path at collision `at` with fluence(point).
// options.nee: 'grid' (his: the precomputed light-depth grid, quarter-voxel steps, interpolated linearly between voxel
// centres), 'march' (the same quadrature from the collision itself) or 'ratio' (K6.N: ratio tracking with the cell
// majorants, unbiased and noisier); options.maxBounces caps the scattering events of a path (1 = single
// scattering: the analytic check of the tests).
export const estimateScatteredFluence = (scene, point, paths, random, g, options = {}) => {
  const { resolution, albedo, lightDirection } = scene;
  // K6.Nb2: g may be a dual-lobe phase { g1, g2, w }; an HG phase draws the same random numbers as before (no lobe pick)
  const lobes = phaseLobes(g);
  const nee = options.nee ?? 'grid';
  const bounceLimit = options.maxBounces ?? maxBounces;
  let sum = 0;
  let sumSquares = 0;

  for (let path = 0; path < paths; path++) {
    const cosTheta = 1 - 2 * random();
    const sinTheta = Math.sqrt(Math.max(0, 1 - cosTheta * cosTheta));
    const phi = 2 * Math.PI * random();

    pathDirection[0] = sinTheta * Math.cos(phi);
    pathDirection[1] = sinTheta * Math.sin(phi);
    pathDirection[2] = cosTheta;
    position[0] = point[0];
    position[1] = point[1];
    position[2] = point[2];

    let weight = 1;
    let radiance = 0;

    for (let bounce = 0; bounce < bounceLimit; bounce++) {
      if (!trackCollision(scene, pathDirection, random)) {
        break;
      }

      weight *= albedo;

      // NOTE Light from the light direction, scattered at the collision toward the previous point
      const transmittance =
        nee === 'ratio'
          ? ratioTransmittance(scene, position, random)
          : nee === 'march'
            ? Math.exp(-marchLightDepth(scene, position[0], position[1], position[2]))
            : Math.exp(-trilinear(scene.lightDepths, 1, 0, resolution, position[0], position[1], position[2]));
      const cosLight =
        lightDirection[0] * pathDirection[0] + lightDirection[1] * pathDirection[1] + lightDirection[2] * pathDirection[2];

      radiance += weight * phaseValue(cosLight, lobes) * transmittance;

      // K6.Nb (K6-Nc §6, NRC style): end the path at collision `bootstrap.at` with a network's scattered fluence there,
      // taken as isotropic: the light scattered >= 1 times that leaves the collision toward the path's last point is
      // weight * F(y) / 4 pi (the phase integrates to 1). Less noise, some bias (the network, the isotropic assumption).
      if (options.bootstrap && bounce + 1 >= options.bootstrap.at) {
        radiance += (weight * options.bootstrap.fluence(position)) / (4 * Math.PI);
        break;
      }

      // NOTE Russian roulette for absorbing media
      if (weight < 0.1) {
        if (random() > 0.5) {
          break;
        }

        weight *= 2;
      }

      samplePhase(pathDirection, lobes, random, nextDirection);
      pathDirection[0] = nextDirection[0];
      pathDirection[1] = nextDirection[1];
      pathDirection[2] = nextDirection[2];
    }

    const fluence = 4 * Math.PI * radiance;

    sum += fluence;
    sumSquares += fluence * fluence;
  }

  const mean = sum / paths;

  return { mean, variance: Math.max(sumSquares / paths - mean * mean, 0) / paths };
};
