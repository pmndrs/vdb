# K3.2c hardware timings

- Adapter: **apple metal-3 0x0000 Apple M5 Pro**; Chrome 151.0.7922.34; timestamp-query: yes (per-pass GPU ms)
- Quiet machine asserted (--quiet); load average 1.26 / 1.82 / 2.74 before, 1.94 / 1.94 / 2.77 after (18 CPUs); other headless browser processes: 18 before, 24 after
- Note: issue #7 K3.3b pass 2
- Medians of 30 frames after 10 warm-up; 1920x1080, froxels 512x512x24, 32 sub-steps, 32 shadow steps; ms. GPU ms are three's render-pass timestamps; "frame wall" is a whole frame from render() to queue.onSubmittedWorkDone().

## (2) Sparse ('coarse-pyramid', HDDA on) vs dense

| asset | lighting | dense froxels | sparse froxels | sparse/dense | dense top pass | sparse top pass | grid redraw dense / sparse | integrate | frame wall dense / sparse |
|---|---|---:|---:|---:|---|---|---:|---:|---:|
| cloud04 | frame | 0.62 | 2.36 | 3.78× | core 0.62 | core 2.36 | — / — | 0.07 | 1.10 / 2.90 |
| cloud04 | volume | 0.85 | 7.99 | 9.41× | core 0.85 | core 7.99 | — / — | 0.07 | 1.20 / 8.50 |
| bunny | frame | 0.76 | 3.12 | 4.11× | core 0.76 | core 3.12 | — / — | 0.08 | 1.20 / 3.60 |
| bunny | volume | 1.11 | 14.39 | 12.99× | core 1.11 | core 14.39 | — / — | 0.08 | 1.50 / 15.00 |
| smoke | frame | 0.70 | 3.73 | 5.33× | core 0.70 | core 3.73 | — / — | 0.07 | 1.10 / 4.20 |
| smoke | volume | 1.15 | 14.00 | 12.18× | core 1.15 | core 14.00 | — / — | 0.08 | 1.50 / 14.30 |
| wdas | frame | 0.75 | 8.55 | 11.46× | core 0.75 | core 8.55 | — / — | 0.08 | 1.20 / 9.10 |
| wdas | volume | 1.06 | 10.57 | 9.95× | core 1.06 | core 10.57 | — / — | 0.08 | 1.50 / 11.10 |

Per-pass medians (ms):

- cloud04/frame/dense: {"core":0.624391}; grid redraw {}
- cloud04/frame/sparse: {"core":2.359803}; grid redraw {}
- cloud04/volume/dense: {"core":0.848614}
- cloud04/volume/sparse: {"core":7.985754}
- bunny/frame/dense: {"core":0.758877}; grid redraw {}
- bunny/frame/sparse: {"core":3.11728}; grid redraw {}
- bunny/volume/dense: {"core":1.108256}
- bunny/volume/sparse: {"core":14.39353}
- smoke/frame/dense: {"core":0.700082}; grid redraw {}
- smoke/frame/sparse: {"core":3.729762}; grid redraw {}
- smoke/volume/dense: {"core":1.149531}
- smoke/volume/sparse: {"core":13.999947}
- wdas/frame/dense: {"core":0.746329}; grid redraw {}
- wdas/frame/sparse: {"core":8.551537}; grid redraw {}
- wdas/volume/dense: {"core":1.061477}
- wdas/volume/sparse: {"core":10.566881}

## Errors

- cloud04/frame/dense:  Failed to load resource: the server responded with a status of 404 (Not Found) 

