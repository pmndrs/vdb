# K3.2c hardware timings

- Adapter: **apple metal-3 0x0000 Apple M5 Pro**; Chrome 151.0.7922.34; timestamp-query: yes (per-pass GPU ms)
- Quiet machine asserted (--quiet); load average 1.9 / 2.04 / 2.9 before, 1.49 / 1.91 / 2.81 after (18 CPUs); other headless browser processes: 16 before, 22 after
- Note: issue #7 K3.2g pass 2
- Medians of 30 frames after 10 warm-up; 1920x1080, froxels 512x512x24, 32 sub-steps, 32 shadow steps; ms. GPU ms are three's render-pass timestamps; "frame wall" is a whole frame from render() to queue.onSubmittedWorkDone().

## (1) HDDA on vs off ('volume' lighting, sparse; the inject pass holds the shadow march)

| asset | LOD | inject on | inject off | on/off | froxels on | froxels off | frame wall on | frame wall off |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| cloud04 | none | — | — | — | 5.31 | 3.22 | 5.70 | 3.70 |
| cloud04 | pyramid | — | — | — | 8.13 | 3.11 | 8.60 | 3.60 |
| cloud04 | node | — | — | — | 10.87 | 6.91 | 11.40 | 7.30 |
| bunny | none | — | — | — | 8.36 | 4.43 | 8.80 | 4.90 |
| bunny | pyramid | — | — | — | 14.59 | 4.55 | 15.20 | 5.10 |
| bunny | node | — | — | — | 17.67 | 9.43 | 18.20 | 10.10 |
| smoke | none | — | — | — | 10.95 | 6.10 | 11.40 | 6.60 |
| smoke | pyramid | — | — | — | 13.83 | 5.59 | 14.40 | 6.10 |
| smoke | node | — | — | — | 23.72 | 15.10 | 24.40 | 15.70 |
| wdas | none | — | — | — | 23.86 | 11.11 | 24.60 | 11.60 |
| wdas | pyramid | — | — | — | 10.59 | 10.57 | 11.10 | 11.10 |
| wdas | node | — | — | — | 53.39 | 40.54 | 53.90 | 41.20 |

## Errors

- cloud04/volume/sparse-none/hdda1:  Failed to load resource: the server responded with a status of 404 (Not Found) 

