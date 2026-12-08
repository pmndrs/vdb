# G13c-b handoff: timing `backdrop: 'object'` on glass (issue #7)

Branch `worktree-agent-a8f0d4adc80621099` from main `b189d61`. Harness: `k3-levelset ?glassTiming=N&pieces=K&backdrop=render|object`
(`glassTimingCheck`: K copies of the teapot grid as demo 13's glass preset, overlapping along the view, a hemisphere light,
render into a half-float target then `onSubmittedWorkDone`, 8 warm-up frames, N timed). Script: `scripts/k3/glass-backdrop-abba.mjs`
(paired ABBA rounds, one page load per arm).

## Conditions

Apple M5 Pro, Chrome for Testing 151.0.7922.34 headless (Metal), GPU lock held, load average 1.7–4.7 (other sessions idle), served
from a frozen copy on its own port, 4 ABBA rounds per piece count, 60 frames per load. Wall ms per frame (submit to done), not GPU
timestamps: floor ≈ 5–6 ms, quantised ~0.1 ms. Provisional (D25). Raw: scratchpad `g13cb-metal*.json` (not committed).

## Result (median of 4 per-round medians; object vs render)

| size | pieces | render ms | object ms | object / render | delta per piece |
|---|---|---|---|---|---|
| 960×540 | 1 | 7.5 | 7.4 | 1.00 | 0.0 |
| 960×540 | 2 | 13.3 | 12.4 | 0.97 | −0.2 (noise) |
| 960×540 | 3 | 14.0 | 16.2 | 1.18 | 0.8 |
| 960×540 | 4 | 18.1 | 23.8 | 1.35 (1.31–1.37) | 1.55 |
| 960×540 | 6 | 18.6 | 26.0 | 1.41 | 1.3 |
| 1280×720 | 1 | 8.8 | 8.9 | 1.01 | 0.1 |
| 1280×720 | 4 | 17.8 | 22.9 | 1.29 (1.28–1.30) | 1.3 |

One piece costs nothing measurable (one copy either way). From three overlapping pieces on, `'object'` adds about 1.3 ms per
extra piece (copy plus mip chain of the frame), i.e. +30–40 % of a four-piece glass frame. The 1 to 2 piece rows sit inside the
wall-clock floor; the step between 2 and 3–4 pieces is not linear, so read the per-piece figure as ±0.5 ms. Not measured: GPU
timestamps per pass, other GPUs, demo 13's real scene (environment, shadow map, accumulation).

## Recommendation (D50)

Keep the library default `'render'` (three's rule, free); demo 13 keeps `'object'` (it is the only mode where glass sees glass,
and the cost is zero to 0.1 ms per frame with one glass piece; demo 13's piece count with glass chosen was not measured). A scene with 3+ overlapping glass
pieces that need to see each other pays ~1.3 ms per piece at 720p: opt in then. Flipping the default would charge every multi-glass
scene for a correctness feature only overlapping glass uses. Settle the owner question with demo 13's own frame if wanted
(`?material=glass`, all pieces loaded).
