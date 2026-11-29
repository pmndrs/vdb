/**
 * K3.2f-c: the moving camera of the k3-timing harness (`?orbit=`), for timing the brick cache's warm-up and the cost of
 * SIMD groups whose lanes split between brick hits and tree misses (Traps: a per-lane "fast path, else fallback" runs
 * both paths in such a group).
 *
 * The camera's pose is a function of the ORBIT FRAME NUMBER only (never wall time), so a tree, a brick f32 and a brick
 * f16 run draw the same views in the same order (a paired A/B), and a frame can be re-rendered byte for byte:
 *
 * - frames before the orbit (the harness's shader-build frames and `?brickWarm=` frames) are orbit frame 0;
 * - orbit frame n ≥ 1 turns the start offset (the harness's still camera) about the world +y axis through the box
 *   centre by `start + deg · min(n, move)` degrees: `deg` per frame for the first `move` frames, then the camera holds
 *   (`move` = Infinity: it never stops). Distance and elevation stay those of the still camera.
 *
 * Pure (no DOM, no GPU): `examples/test/k3-orbit.test.ts` pins it.
 */

export type OrbitVec3 = readonly [number, number, number];

export interface OrbitOptions {
  /** Degrees per orbit frame (`?orbit=`; 0: a still camera through the orbit loop). */
  readonly deg: number;
  /** Orbit frames that move (`?orbitMove=`, default Infinity); the camera holds after them. */
  readonly move: number;
  /** The angle of orbit frame 0, degrees (`?orbitStart=`, default 0: the still camera's pose). */
  readonly start: number;
}

/** The query's orbit (null without `?orbit=`). Throws on a value that is not a finite number. */
export function parseOrbit(params: URLSearchParams): OrbitOptions | null {
  const raw = params.get("orbit");
  if (raw === null) return null;
  const num = (name: string, value: string | null, fallback: number): number => {
    if (value === null || value === "") return fallback;
    const v = Number(value);
    if (!Number.isFinite(v)) throw new Error(`?${name}= must be a finite number, got ${value}`);
    return v;
  };
  const deg = num("orbit", raw, 0);
  const move = params.get("orbitMove") === "inf" ? Infinity : num("orbitMove", params.get("orbitMove"), Infinity);
  if (move < 0 || (Number.isFinite(move) && !Number.isInteger(move))) throw new Error(`?orbitMove= must be a non-negative integer, got ${params.get("orbitMove")}`);
  return { deg, move, start: num("orbitStart", params.get("orbitStart"), 0) };
}

/** The camera angle (degrees) of orbit frame `n` (0: before the orbit). */
export function orbitAngle(n: number, o: OrbitOptions): number {
  if (!Number.isInteger(n) || n < 0) throw new RangeError(`orbit frame must be a non-negative integer, got ${n}`);
  return o.start + o.deg * Math.min(n, o.move);
}

/** The camera position of orbit frame `n`: `offset` (from `center`) turned about +y by {@link orbitAngle}. */
export function orbitPosition(n: number, o: OrbitOptions, center: OrbitVec3, offset: OrbitVec3): [number, number, number] {
  const a = (orbitAngle(n, o) * Math.PI) / 180;
  const c = Math.cos(a);
  const s = Math.sin(a);
  // right-handed rotation about +y: x' = x cos + z sin, z' = −x sin + z cos
  return [center[0] + offset[0] * c + offset[2] * s, center[1] + offset[1], center[2] - offset[0] * s + offset[2] * c];
}

/** Parses `?orbitImages=a,b,…` (orbit frames to read back in `?orbitCheck=1`); `last` is used when absent. */
export function parseOrbitImages(raw: string | null, last: number): number[] {
  if (raw === null || raw === "") return [last];
  const out = raw.split(",").map((s) => (s === "last" ? last : Number(s)));
  for (const n of out) if (!Number.isInteger(n) || n < 1 || n > last) throw new Error(`?orbitImages= takes orbit frames 1…${last} (or 'last'), got ${raw}`);
  return [...new Set(out)].sort((a, b) => a - b);
}
