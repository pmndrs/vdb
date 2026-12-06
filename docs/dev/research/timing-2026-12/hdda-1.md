# K3.2c hardware timings

- Adapter: **apple metal-3 0x0000 Apple M5 Pro**; Chrome 151.0.7922.34; timestamp-query: yes (per-pass GPU ms)
- Quiet machine asserted (--quiet); load average 1.69 / 2.73 / 3.78 before, 2.6 / 2.84 / 3.76 after (18 CPUs); other headless browser processes: 6 before, 12 after
- Note: issue #7 K3.2g pass 1
- Medians of 30 frames after 10 warm-up; 1920x1080, froxels 512x512x24, 32 sub-steps, 32 shadow steps; ms. GPU ms are three's render-pass timestamps; "frame wall" is a whole frame from render() to queue.onSubmittedWorkDone().

## (1) HDDA on vs off ('volume' lighting, sparse; the inject pass holds the shadow march)

| asset | LOD | inject on | inject off | on/off | froxels on | froxels off | frame wall on | frame wall off |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| cloud04 | none | — | — | — | 5.32 | 3.24 | 5.70 | 3.70 |
| cloud04 | pyramid | — | — | — | 8.07 | 3.11 | 8.60 | 3.60 |
| cloud04 | node | — | — | — | 10.91 | 7.14 | 11.40 | 7.40 |
| bunny | none | — | — | — | 8.48 | 4.40 | 9.00 | 4.90 |
| bunny | pyramid | — | — | — | 14.58 | 4.54 | 15.10 | 5.00 |
| bunny | node | — | — | — | 17.65 | 9.39 | 18.20 | 9.90 |
| smoke | none | — | — | — | 10.91 | 6.10 | 11.40 | 6.60 |
| smoke | pyramid | — | — | — | 14.08 | 5.61 | 14.30 | 6.10 |
| smoke | node | — | — | — | 23.77 | 15.11 | 24.30 | 15.70 |
| wdas | none | — | — | — | 23.88 | 11.15 | 24.50 | 11.60 |
| wdas | pyramid | — | — | — | 10.52 | 10.55 | 11.10 | 11.10 |
| wdas | node | — | — | — | 53.47 | 40.55 | 54.00 | 41.10 |

## Errors

- cloud04/volume/sparse-none/hdda1:  Failed to load resource: the server responded with a status of 404 (Not Found) 

