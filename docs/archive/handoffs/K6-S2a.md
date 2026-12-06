# K6.S2a (#78): the temporal warm-up dip

2026-12-06, T3. Issue [#78](https://github.com/pmndrs/vdb/issues/78), from [TIMING-2026-12](TIMING-2026-12.md) §3.

## Cause

None of the three suspects. It is not the stochastic filter, not the reprojection and not the check, and it is not
specific to 1080p:

- With `?checkFilter=trilinear` (new: the check's N-frame loops run the trilinear filter, so every temporal frame should
  equal the reference) the curve dips the same way: 99 dB at frame 1, 17.9 / 20.6 / 23.0 dB at frames 2 / 3 / 4.
- It happens at 960 × 540 too, on smoke and WDAS, with `lod=pyramid` and `none`. Within one page load it is deterministic
  (the same 17.93 dB every time); across page loads it comes and goes (12 of 20 loads on the baseline). The TIMING pass
  happened to catch the 960 × 540 run on a good load.
- Read back after the first temporal frame (`?checkHistory=1`): in a dipping load both history textures hold Σ alpha 0.
  Frame 1 wrote `history 1` (CPU side identical in good and bad loads: same dispatch box, area, `useHistory` false,
  history index 0, the temporal resolve pipeline, one core update per frame, no uncaptured or validation error), but the
  write was lost. Frame 2 then reads an all-zero history; the 6-neighbour clamp pulls every froxel to its darkest
  neighbour and the blend (0.2) takes ~16 frames to recover: +40 % (smoke) to +97 % (WDAS) luminance bias at frame 2.
  The image shows it as eroded smoke edges.

So on Metal (Chrome for Testing 151, Apple M5 Pro, Dawn) the first write into a 3D storage texture made in the same
update is sometimes dropped. Things that did NOT help: zero copies recorded in the update's own encoder before the
passes (4 of 14 loads still dipped in that A/B, `ab2`), `renderer.prepare()` before the temporal frames (pipeline warm). What did:
zeroing the new textures in a command buffer of their own, submitted at creation (0 of 4, then 0 of 20 loads with the
final fix). The exact Dawn / Metal mechanism is not known (a lazy-clear ordering is the likeliest guess).

## Fix

`#initHistory` (`core/frame/renderer.ts`): when `#ensureTextures` makes a history pair it copies a zero slice buffer into
every slice of both textures and submits that encoder at once (history textures get `COPY_DST`). One submit per
history creation (temporal turned on, a size change, the K7.16a idle release); nothing per frame. The textures are zero
by WebGPU's rules already, so no frame changes anywhere (k6-frames temporal frames: see below). DIVERGES V480.

## Evidence (Metal, Chrome for Testing 151 headless, M5 Pro; quality only, no timings)

Temporal PSNR after k frames (`densityCheck=16`, 'frame' lighting, `lod=pyramid`), baseline / fix:

| scene | filter | baseline k = 1, 2, 4, 8, 16 | fix k = 1, 2, 4, 8, 16 |
|---|---|---|---|
| smoke hd | trilinear | 99, 17.45, 22.59, 31.49, 46.96 (one load; another load 99 flat) | 99 flat |
| smoke mid | trilinear | 99, 17.93, 23.04, 31.91, 47.33 | 99 flat |
| smoke hd | stochastic | 50.7, 52.2, 54.3, 56.3, 56.9 (good load) | 50.7, 52.2, 54.3, 56.3, 56.9 |
| smoke mid | stochastic | 54.0, 17.9, 23.0, 31.9, 47.2 | 56.9, 57.8, 59.2, 60.7, 60.9 |
| WDAS hd | trilinear | 99, 15.23, 20.73, 30.07, 46.03 | 99 flat |
| WDAS mid | trilinear | 99, 15.54, 21.06, 30.43, 46.38 | 99 flat |
| WDAS hd | stochastic | 48.9, 15.2, 20.7, 30.0, 45.7 (bad load) / 53.9, 55.3, 57.4, 59.2, 59.8 (good) | 49.1, 50.8, 53.4, 55.8, 56.9 |
| WDAS mid | stochastic | 57.8, 59.0, 60.6, 61.8, 62.2 | 57.8, 59.0, 60.6, 61.8, 62.2 |

Repro config (smoke 960 × 540 pyramid, trilinear, 6 frames, interleaved loads): baseline 6 of 9 dip, fix 0 of 9; WDAS hd
stochastic 3 loads each: baseline 2 dip, fix 0. Logs: the lead's scratchpad `k6s2a/logs/` (`ab1-base`, `ab3`, `wv`,
`probe9`, `probe11`).

Side observation (both trees): WDAS pyramid hd single-frame stochastic PSNR is 53.8 or 49.1 dB depending on the page load
(and the temporal plateau 59.8 or 56.9 with it). That is a per-load state before any history is read; not chased here.

## Tests

- `packages/vdb/test/core/frame/release.test.ts` "K6.S2a (#78): a new history pair is zeroed in its own submit": every
  slice of both textures copied, in one encoder submitted before the update's own, only when the pair is made, and
  `COPY_DST` on both. Fail-before: dropping the `#initHistory` call fails it.
- Harness (`k3-timing ?densityCheck=N`): `checkFilter=trilinear`, `checkImages=1` (PNGs of the reference and frames 1–4),
  `checkHistory=1` (`historyAfterFirst`: Σ alpha of scatter and both histories after frame 1; 0 = the lost write),
  `psnrTemporalCurve` / `relBiasTemporalCurve` (every frame).
- k6-frames temporal frames (`K6_FRAMES_ONLY=temporal`, SwiftShader, before set from the parent tree): both
  `scene-smoke-hemi-{frame,volume}-jitter-temporal` identical (max 0/255). Core unit tests: 1957 pass.

## For #4 (stochastic default with temporal on)

The dip was never the stochastic filter: trilinear has it identically, and with the fix both filters warm up
monotonically. Stochastic with temporal now reaches 56.9–62.2 dB against the trilinear frame within 16 frames (rising
from its single-frame 49–58 dB), so the owner's suggestion (stochastic the default only with `temporal` on) is no longer
blocked by #78. It still moves every frame and golden (noise), so it stays the owner's call.

## Follow-ups

- A minimal raw-WebGPU repro for Dawn (create a 3D storage texture, write it by compute in the same submit, sample it in
  the next one, many page loads on Metal); if confirmed, report upstream and revisit V480.
- Other froxel textures made in an update (scatter, integrated, partials) are written every frame, so a lost first write
  costs at most one frame there; not seen, not changed.
- The per-load single-frame PSNR difference on WDAS pyramid hd (above).
