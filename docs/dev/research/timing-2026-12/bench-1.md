# K3.2c hardware timings

- Adapter: **apple metal-3 0x0000 Apple M5 Pro**; Chrome 151.0.7922.34; timestamp-query: yes (per-pass GPU ms)
- Quiet machine asserted (--quiet); load average 2.58 / 2.83 / 3.75 before, 2.31 / 2.74 / 3.69 after (18 CPUs); other headless browser processes: 8 before, 14 after
- Note: issue #7 K3.2g / P1.5a pass 1
- Medians of 30 frames after 10 warm-up; 1920x1080, froxels 512x512x24, 32 sub-steps, 32 shadow steps; ms. GPU ms are three's render-pass timestamps; "frame wall" is a whole frame from render() to queue.onSubmittedWorkDone().

## Sampling microbenchmark (compute; ns per sample, median; mismatches vs 'init' bit for bit)

| asset | stride | noop | dense | init | fast-init | reuse | fast-reuse | private | fast-private | check | lean-init | lean-reuse | lean-lower-init | lean-lower-reuse | lean-both-init | lean-both-reuse | lean-both-unchecked |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cloud04 | 0.5 | 0.019 | 0.105 | 0.288 | 0.206 | 0.297 | 0.174 | 0.305 | 0.177 | 0.502 | 0.623 | 0.676 | 0.248 | 0.224 | 0.444 | 0.455 | 0.427 |
| cloud04 | 2 | 0.004 | 0.080 | 0.297 | 0.256 | 0.315 | 0.227 | 0.321 | 0.229 | 0.582 | 0.640 | 0.681 | 0.282 | 0.254 | 0.465 | 0.525 | 0.450 |
| cloud04 | 8 | 0.004 | 0.032 | 0.269 | 0.272 | 0.282 | 0.248 | 0.292 | 0.247 | 0.581 | 0.490 | 0.667 | 0.286 | 0.254 | 0.430 | 0.589 | 0.405 |
| bunny | 0.5 | 0.019 | 0.122 | 0.355 | 0.321 | 0.391 | 0.293 | 0.394 | 0.295 | 0.790 | 0.626 | 0.678 | 0.326 | 0.291 | 0.615 | 0.594 | 0.577 |
| bunny | 2 | 0.004 | 0.112 | 0.395 | 0.409 | 0.436 | 0.397 | 0.443 | 0.399 | 0.959 | 0.635 | 0.687 | 0.365 | 0.333 | 0.717 | 0.796 | 0.679 |
| bunny | 8 | 0.004 | 0.065 | 0.403 | 0.444 | 0.448 | 0.442 | 0.456 | 0.445 | 1.025 | 0.557 | 0.672 | 0.376 | 0.345 | 0.708 | 0.770 | 0.679 |
| smoke | 0.5 | 0.019 | 0.128 | 0.284 | 0.160 | 0.293 | 0.125 | 0.298 | 0.129 | 0.439 | 0.681 | 0.685 | 0.226 | 0.205 | 0.462 | 0.437 | 0.436 |
| smoke | 2 | 0.004 | 0.118 | 0.285 | 0.162 | 0.295 | 0.136 | 0.300 | 0.140 | 0.452 | 0.696 | 0.699 | 0.227 | 0.206 | 0.475 | 0.451 | 0.448 |
| smoke | 8 | 0.004 | 0.064 | 0.262 | 0.153 | 0.276 | 0.127 | 0.282 | 0.131 | 0.434 | 0.664 | 0.682 | 0.218 | 0.201 | 0.426 | 0.442 | 0.399 |
| wdas | 0.5 | 0.019 | 0.135 | 0.536 | 0.440 | 0.554 | 0.404 | 0.574 | 0.418 | 1.106 | 2.492 | 2.578 | 1.345 | 1.483 | 1.750 | 1.889 | 1.678 |
| wdas | 2 | 0.004 | 0.133 | 0.539 | 0.434 | 0.563 | 0.415 | 0.584 | 0.432 | 1.145 | 2.548 | 2.837 | 1.354 | 1.712 | 1.793 | 2.222 | 1.726 |
| wdas | 8 | 0.004 | 0.118 | 0.522 | 0.418 | 0.587 | 0.451 | 0.610 | 0.470 | 1.221 | 2.502 | 3.106 | 1.381 | 1.931 | 1.795 | 2.952 | 1.731 |

## Errors

- sample-bench:  Failed to load resource: the server responded with a status of 404 (Not Found) 

