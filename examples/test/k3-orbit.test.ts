import { describe, expect, it } from "vitest";
import { orbitAngle, orbitPosition, parseOrbit, parseOrbitImages } from "../src/harness/k3-orbit";

// K3.2f-c: the k3-timing moving camera is a function of the orbit frame number (paired tree / brick runs draw the same views).
describe("k3-timing orbit path", () => {
  const q = (s: string) => parseOrbit(new URLSearchParams(s));

  it("parses the query", () => {
    expect(q("")).toBeNull();
    expect(q("orbit=2")).toEqual({ deg: 2, move: Infinity, start: 0 });
    expect(q("orbit=1.5&orbitMove=6&orbitStart=30")).toEqual({ deg: 1.5, move: 6, start: 30 });
    expect(q("orbit=1&orbitMove=inf")).toEqual({ deg: 1, move: Infinity, start: 0 });
    expect(() => q("orbit=fast")).toThrow(/finite/);
    expect(() => q("orbit=1&orbitMove=2.5")).toThrow(/integer/);
    expect(() => q("orbit=1&orbitMove=-1")).toThrow(/integer/);
  });

  it("turns deg per frame, then holds after orbitMove frames", () => {
    const o = { deg: 3, move: 4, start: 10 };
    expect([0, 1, 2, 3, 4, 5, 9].map((n) => orbitAngle(n, o))).toEqual([10, 13, 16, 19, 22, 22, 22]);
    expect(orbitAngle(7, { deg: 0.5, move: Infinity, start: 0 })).toBe(3.5);
    expect(() => orbitAngle(-1, o)).toThrow(RangeError);
    expect(() => orbitAngle(1.5, o)).toThrow(RangeError);
  });

  it("moves the camera about +y through the centre at a fixed distance and height", () => {
    const center = [1, 2, 3] as const;
    const offset = [4, 1.5, 0] as const;
    const o = { deg: 90, move: Infinity, start: 0 };
    const near = (a: number[], b: number[]) => a.forEach((v, i) => expect(v).toBeCloseTo(b[i]!, 12));
    near(orbitPosition(0, o, center, offset), [5, 3.5, 3]);
    // +90° about +y takes +x to −z
    near(orbitPosition(1, o, center, offset), [1, 3.5, -1]);
    near(orbitPosition(2, o, center, offset), [-3, 3.5, 3]);
    for (let n = 0; n < 8; n++) {
      const p = orbitPosition(n, { deg: 17, move: 5, start: 3 }, center, [0.9, 0.35, 1.1]);
      expect(Math.hypot(p[0] - 1, p[2] - 3)).toBeCloseTo(Math.hypot(0.9, 1.1), 12);
      expect(p[1]).toBeCloseTo(2.35, 12);
    }
    // a pure function of n: the same frame twice gives the same bits
    expect(orbitPosition(5, { deg: 1.7, move: Infinity, start: 0 }, center, offset)).toEqual(orbitPosition(5, { deg: 1.7, move: Infinity, start: 0 }, center, offset));
  });

  it("parses the frames to read back", () => {
    expect(parseOrbitImages(null, 12)).toEqual([12]);
    expect(parseOrbitImages("3,last,1,3", 12)).toEqual([1, 3, 12]);
    expect(() => parseOrbitImages("0", 12)).toThrow(/1…12/);
    expect(() => parseOrbitImages("13", 12)).toThrow(/1…12/);
  });
});
