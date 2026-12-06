# K3.2c hardware timings

- Adapter: **apple metal-3 0x0000 Apple M5 Pro**; Chrome 151.0.7922.34; timestamp-query: yes (per-pass GPU ms)
- Quiet machine asserted (--quiet); load average 2.35 / 3.03 / 3.97 before, 1.82 / 2.79 / 3.82 after (18 CPUs); other headless browser processes: 4 before, 10 after
- Note: issue #7 K3.2g pass 1
- Medians of 30 frames after 10 warm-up; 1920x1080, froxels 512x512x24, 32 sub-steps, 32 shadow steps; ms. GPU ms are three's render-pass timestamps; "frame wall" is a whole frame from render() to queue.onSubmittedWorkDone().

## K3.2d sparse level-0 sampling ('coarse-pyramid', HDDA off): the core update (K6.8: the whole bracket, still camera)

| asset | lighting | dense pass | base pass | fast pass | cache pass | fastcache pass | dense wall | base wall | fast wall | cache wall | fastcache wall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cloud04 | frame | 1.27 | 4.79 | 3.09 | 4.55 | 2.36 | 1.80 | 5.30 | 3.60 | 5.10 | 2.90 |
| cloud04 | volume | 0.85 | 5.99 | 3.90 | 5.74 | 3.12 | 1.30 | 6.40 | 4.30 | 6.00 | 3.70 |
| bunny | frame | 0.76 | 5.82 | 3.82 | 5.60 | 3.12 | 1.20 | 6.40 | 4.30 | 6.20 | 3.60 |
| bunny | volume | 1.11 | 7.99 | 5.36 | 7.66 | 4.57 | 1.50 | 8.40 | 5.80 | 8.20 | 5.10 |
| smoke | frame | 0.72 | 7.46 | 4.77 | 7.06 | 3.73 | 1.10 | 8.00 | 5.30 | 7.60 | 4.20 |
| smoke | volume | 1.13 | 10.23 | 6.93 | 9.72 | 5.57 | 1.60 | 10.70 | 7.40 | 10.20 | 6.10 |
| wdas | frame | 0.75 | 13.47 | 10.01 | 12.38 | 8.54 | 1.20 | 14.00 | 10.60 | 13.00 | 9.10 |
| wdas | volume | 1.06 | 15.27 | 11.80 | 14.95 | 10.53 | 1.50 | 15.80 | 12.30 | 15.40 | 11.00 |

Per-pass medians (ms):

- cloud04/frame/dense: {"core":1.269507}
- cloud04/frame/base: {"core":4.785229}
- cloud04/frame/fast: {"core":3.089656}
- cloud04/frame/cache: {"core":4.553499}
- cloud04/frame/fastcache: {"core":2.356928}
- cloud04/volume/dense: {"core":0.848781}
- cloud04/volume/base: {"core":5.994517}
- cloud04/volume/fast: {"core":3.903636}
- cloud04/volume/cache: {"core":5.735784}
- cloud04/volume/fastcache: {"core":3.117434}
- bunny/frame/dense: {"core":0.761251}
- bunny/frame/base: {"core":5.822109}
- bunny/frame/fast: {"core":3.815634}
- bunny/frame/cache: {"core":5.603579}
- bunny/frame/fastcache: {"core":3.12453}
- bunny/volume/dense: {"core":1.108016}
- bunny/volume/base: {"core":7.98534}
- bunny/volume/fast: {"core":5.361628}
- bunny/volume/cache: {"core":7.663599}
- bunny/volume/fastcache: {"core":4.56829}
- smoke/frame/dense: {"core":0.721206}
- smoke/frame/base: {"core":7.46148}
- smoke/frame/fast: {"core":4.773145}
- smoke/frame/cache: {"core":7.064059}
- smoke/frame/fastcache: {"core":3.732954}
- smoke/volume/dense: {"core":1.129223}
- smoke/volume/base: {"core":10.230802}
- smoke/volume/fast: {"core":6.927955}
- smoke/volume/cache: {"core":9.717662}
- smoke/volume/fastcache: {"core":5.570122}
- wdas/frame/dense: {"core":0.74534}
- wdas/frame/base: {"core":13.474502}
- wdas/frame/fast: {"core":10.012486}
- wdas/frame/cache: {"core":12.380289}
- wdas/frame/fastcache: {"core":8.536036}
- wdas/volume/dense: {"core":1.060769}
- wdas/volume/base: {"core":15.274658}
- wdas/volume/fast: {"core":11.803362}
- wdas/volume/cache: {"core":14.954813}
- wdas/volume/fastcache: {"core":10.528131}

## Errors

- cloud04/frame/dense:  Failed to load resource: the server responded with a status of 404 (Not Found) 

