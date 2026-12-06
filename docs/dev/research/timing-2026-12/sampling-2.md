# K3.2c hardware timings

- Adapter: **apple metal-3 0x0000 Apple M5 Pro**; Chrome 151.0.7922.34; timestamp-query: yes (per-pass GPU ms)
- Quiet machine asserted (--quiet); load average 2.29 / 2.09 / 2.98 before, 2.06 / 2.07 / 2.92 after (18 CPUs); other headless browser processes: 14 before, 20 after
- Note: issue #7 K3.2g pass 2
- Medians of 30 frames after 10 warm-up; 1920x1080, froxels 512x512x24, 32 sub-steps, 32 shadow steps; ms. GPU ms are three's render-pass timestamps; "frame wall" is a whole frame from render() to queue.onSubmittedWorkDone().

## K3.2d sparse level-0 sampling ('coarse-pyramid', HDDA off): the core update (K6.8: the whole bracket, still camera)

| asset | lighting | dense pass | base pass | fast pass | cache pass | fastcache pass | dense wall | base wall | fast wall | cache wall | fastcache wall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cloud04 | frame | 0.62 | 4.79 | 3.08 | 4.62 | 2.36 | 1.10 | 5.30 | 3.60 | 5.10 | 2.90 |
| cloud04 | volume | 0.85 | 5.98 | 3.97 | 5.50 | 3.08 | 1.20 | 6.40 | 4.50 | 5.90 | 3.60 |
| bunny | frame | 0.76 | 5.82 | 3.83 | 5.66 | 3.12 | 1.20 | 6.40 | 4.30 | 6.20 | 3.70 |
| bunny | volume | 1.10 | 7.93 | 5.35 | 7.70 | 4.57 | 1.50 | 8.40 | 5.80 | 8.30 | 5.00 |
| smoke | frame | 0.72 | 7.43 | 4.77 | 7.04 | 3.75 | 1.20 | 8.00 | 5.30 | 7.70 | 4.30 |
| smoke | volume | 1.14 | 10.23 | 6.90 | 9.62 | 5.61 | 1.50 | 10.80 | 7.40 | 10.20 | 6.10 |
| wdas | frame | 0.75 | 13.47 | 10.00 | 12.48 | 8.55 | 1.20 | 14.10 | 10.60 | 13.00 | 9.10 |
| wdas | volume | 1.09 | 15.25 | 11.91 | 14.92 | 10.70 | 1.50 | 15.80 | 12.40 | 15.50 | 11.20 |

Per-pass medians (ms):

- cloud04/frame/dense: {"core":0.624058}
- cloud04/frame/base: {"core":4.786114}
- cloud04/frame/fast: {"core":3.07724}
- cloud04/frame/cache: {"core":4.615192}
- cloud04/frame/fastcache: {"core":2.361011}
- cloud04/volume/dense: {"core":0.849782}
- cloud04/volume/base: {"core":5.981692}
- cloud04/volume/fast: {"core":3.968153}
- cloud04/volume/cache: {"core":5.502414}
- cloud04/volume/fastcache: {"core":3.083104}
- bunny/frame/dense: {"core":0.75667}
- bunny/frame/base: {"core":5.818287}
- bunny/frame/fast: {"core":3.825716}
- bunny/frame/cache: {"core":5.661994}
- bunny/frame/fastcache: {"core":3.117185}
- bunny/volume/dense: {"core":1.102966}
- bunny/volume/base: {"core":7.933591}
- bunny/volume/fast: {"core":5.350543}
- bunny/volume/cache: {"core":7.703098}
- bunny/volume/fastcache: {"core":4.572819}
- smoke/frame/dense: {"core":0.716123}
- smoke/frame/base: {"core":7.431761}
- smoke/frame/fast: {"core":4.774937}
- smoke/frame/cache: {"core":7.03916}
- smoke/frame/fastcache: {"core":3.74722}
- smoke/volume/dense: {"core":1.144169}
- smoke/volume/base: {"core":10.226219}
- smoke/volume/fast: {"core":6.901434}
- smoke/volume/cache: {"core":9.617479}
- smoke/volume/fastcache: {"core":5.606204}
- wdas/frame/dense: {"core":0.75459}
- wdas/frame/base: {"core":13.469502}
- wdas/frame/fast: {"core":9.995597}
- wdas/frame/cache: {"core":12.477185}
- wdas/frame/fastcache: {"core":8.545239}
- wdas/volume/dense: {"core":1.092683}
- wdas/volume/base: {"core":15.247685}
- wdas/volume/fast: {"core":11.912235}
- wdas/volume/cache: {"core":14.92348}
- wdas/volume/fastcache: {"core":10.696756}

## Errors

- cloud04/frame/dense:  Failed to load resource: the server responded with a status of 404 (Not Found) 

