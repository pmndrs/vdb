# K3.2c hardware timings

- Adapter: **apple metal-3 0x0000 Apple M5 Pro**; Chrome 151.0.7922.34; timestamp-query: yes (per-pass GPU ms)
- Quiet machine asserted (--quiet); load average 1.41 / 1.88 / 2.78 before, 1.26 / 1.82 / 2.74 after (18 CPUs); other headless browser processes: 18 before, 24 after
- Note: issue #7 K3.2g / P1.5a pass 2
- Medians of 30 frames after 10 warm-up; 1920x1080, froxels 512x512x24, 32 sub-steps, 32 shadow steps; ms. GPU ms are three's render-pass timestamps; "frame wall" is a whole frame from render() to queue.onSubmittedWorkDone().

## Sampling microbenchmark (compute; ns per sample, median; mismatches vs 'init' bit for bit)

| asset | stride | noop | dense | init | fast-init | reuse | fast-reuse | private | fast-private | check | lean-init | lean-reuse | lean-lower-init | lean-lower-reuse | lean-both-init | lean-both-reuse | lean-both-unchecked |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cloud04 | 0.5 | 0.020 | 0.103 | 0.288 | 0.207 | 0.297 | 0.175 | 0.305 | 0.177 | 0.505 | 0.622 | 0.677 | 0.249 | 0.223 | 0.442 | 0.453 | 0.430 |
| cloud04 | 2 | 0.004 | 0.079 | 0.298 | 0.257 | 0.314 | 0.228 | 0.320 | 0.229 | 0.585 | 0.639 | 0.683 | 0.283 | 0.254 | 0.464 | 0.524 | 0.453 |
| cloud04 | 8 | 0.004 | 0.032 | 0.270 | 0.273 | 0.281 | 0.248 | 0.290 | 0.247 | 0.584 | 0.489 | 0.670 | 0.286 | 0.253 | 0.427 | 0.586 | 0.409 |
| bunny | 0.5 | 0.020 | 0.122 | 0.357 | 0.318 | 0.390 | 0.297 | 0.395 | 0.295 | 0.790 | 0.626 | 0.676 | 0.323 | 0.291 | 0.618 | 0.598 | 0.584 |
| bunny | 2 | 0.004 | 0.112 | 0.395 | 0.407 | 0.437 | 0.402 | 0.444 | 0.397 | 0.959 | 0.634 | 0.684 | 0.361 | 0.334 | 0.723 | 0.800 | 0.688 |
| bunny | 8 | 0.004 | 0.065 | 0.405 | 0.441 | 0.450 | 0.446 | 0.457 | 0.443 | 1.026 | 0.556 | 0.670 | 0.369 | 0.346 | 0.706 | 0.773 | 0.683 |
| smoke | 0.5 | 0.019 | 0.128 | 0.284 | 0.160 | 0.294 | 0.125 | 0.298 | 0.130 | 0.440 | 0.683 | 0.684 | 0.228 | 0.205 | 0.453 | 0.437 | 0.432 |
| smoke | 2 | 0.004 | 0.118 | 0.285 | 0.163 | 0.296 | 0.136 | 0.300 | 0.139 | 0.453 | 0.698 | 0.698 | 0.229 | 0.206 | 0.467 | 0.451 | 0.447 |
| smoke | 8 | 0.004 | 0.064 | 0.262 | 0.153 | 0.277 | 0.127 | 0.282 | 0.130 | 0.434 | 0.666 | 0.682 | 0.219 | 0.200 | 0.421 | 0.442 | 0.400 |
| wdas | 0.5 | 0.019 | 0.123 | 0.534 | 0.441 | 0.552 | 0.405 | 0.571 | 0.418 | 1.111 | 2.503 | 2.571 | 1.349 | 1.474 | 1.768 | 1.891 | 1.704 |
| wdas | 2 | 0.004 | 0.122 | 0.536 | 0.433 | 0.563 | 0.416 | 0.582 | 0.429 | 1.146 | 2.564 | 2.829 | 1.377 | 1.706 | 1.813 | 2.222 | 1.754 |
| wdas | 8 | 0.004 | 0.111 | 0.520 | 0.416 | 0.585 | 0.451 | 0.607 | 0.467 | 1.228 | 2.510 | 3.096 | 1.386 | 1.921 | 1.816 | 2.941 | 1.761 |

## Errors

- sample-bench:  Failed to load resource: the server responded with a status of 404 (Not Found) 

