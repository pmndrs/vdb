# K3.2c hardware timings

- Adapter: **apple metal-3 0x0000 Apple M5 Pro**; Chrome 151.0.7922.34; timestamp-query: yes (per-pass GPU ms)
- Quiet machine asserted (--quiet); load average 2.07 / 2.05 / 2.99 before, 2.08 / 2.05 / 2.98 after (18 CPUs); other headless browser processes: 12 before, 18 after
- Note: issue #7 K3.3b pass 1
- Medians of 30 frames after 10 warm-up; 1920x1080, froxels 512x512x24, 32 sub-steps, 32 shadow steps; ms. GPU ms are three's render-pass timestamps; "frame wall" is a whole frame from render() to queue.onSubmittedWorkDone().

## (2) Sparse ('coarse-pyramid', HDDA on) vs dense

| asset | lighting | dense froxels | sparse froxels | sparse/dense | dense top pass | sparse top pass | grid redraw dense / sparse | integrate | frame wall dense / sparse |
|---|---|---:|---:|---:|---|---|---:|---:|---:|
| cloud04 | frame | 0.63 | 2.37 | 3.77× | core 0.63 | core 2.37 | — / — | 0.07 | 1.10 / 2.80 |
| cloud04 | volume | 0.85 | 7.95 | 9.34× | core 0.85 | core 7.95 | — / — | 0.07 | 1.30 / 8.50 |
| bunny | frame | 0.76 | 3.12 | 4.12× | core 0.76 | core 3.12 | — / — | 0.08 | 1.20 / 3.60 |
| bunny | volume | 1.11 | 14.40 | 12.98× | core 1.11 | core 14.40 | — / — | 0.08 | 1.60 / 15.00 |
| smoke | frame | 0.69 | 3.72 | 5.37× | core 0.69 | core 3.72 | — / — | 0.07 | 1.10 / 4.30 |
| smoke | volume | 1.13 | 13.73 | 12.09× | core 1.13 | core 13.73 | — / — | 0.08 | 1.50 / 14.30 |
| wdas | frame | 0.74 | 8.58 | 11.57× | core 0.74 | core 8.58 | — / — | 0.08 | 1.20 / 9.10 |
| wdas | volume | 1.08 | 10.61 | 9.80× | core 1.08 | core 10.61 | — / — | 0.08 | 1.50 / 11.20 |

Per-pass medians (ms):

- cloud04/frame/dense: {"core":0.628558}; grid redraw {}
- cloud04/frame/sparse: {"core":2.36973}; grid redraw {}
- cloud04/volume/dense: {"core":0.851031}
- cloud04/volume/sparse: {"core":7.951257}
- bunny/frame/dense: {"core":0.756663}; grid redraw {}
- bunny/frame/sparse: {"core":3.116321}; grid redraw {}
- bunny/volume/dense: {"core":1.109515}
- bunny/volume/sparse: {"core":14.396186}
- smoke/frame/dense: {"core":0.691916}; grid redraw {}
- smoke/frame/sparse: {"core":3.716372}; grid redraw {}
- smoke/volume/dense: {"core":1.134931}
- smoke/volume/sparse: {"core":13.725791}
- wdas/frame/dense: {"core":0.741664}; grid redraw {}
- wdas/frame/sparse: {"core":8.579488}; grid redraw {}
- wdas/volume/dense: {"core":1.083534}
- wdas/volume/sparse: {"core":10.61413}

## Errors

- cloud04/frame/dense:  Failed to load resource: the server responded with a status of 404 (Not Found) 

