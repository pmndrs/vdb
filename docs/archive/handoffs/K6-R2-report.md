# K6.R / K6.R1 / K6.R2 reference report

K6.R2 run (handoff: [K6-R2.md](./K6-R2.md)): every group after K6.3, from a frozen copy of the K6.R2 branch on the owner's Mac
(installed Chrome headless, "apple metal-3"). The groups `env`, `silhouette-full`, `mie`, `mie-rgb` came from their own
convergence pass (their caps and spp are in each group line); "(from the run of …)" marks groups kept from the parallel pass.

2026-11-28T22:27:01.221Z, Chrome 158.0.8127.88. Report only: nothing gates on these numbers; no timings.
Reference: brute-force volumetric path tracing (core/reference) at level 0, box-filtered pixels, per-cell majorants; stopped at
a mean relative standard error of Y of 3.0 % over the volume pixels (cap 300 s). Frames at 8× the size (his 1280 × 720 at
160 × 90), box-downsampled in linear light; his captures likewise. All composited with his sRGB blend over 0x598eff.
Columns: luminance bias Σ Y / Σ Y_ref − 1 over the volume pixels (the energy error), median relative luminance error
per pixel (floor ≈ the reference noise), SSIM and LDR-FLIP (K6.R2; lower is better, 67.02 ppd at 1280 px across) of the volume rectangle, PSNR of the whole frame, the silhouette band's
error Σ|A − R| / Σ|R − background| (V80), and vs single scattering the same (rows marked ms off compare there).

## volume: 'volume' lighting, his sun only (Step 1 isolated)

`step1-volume-dir-ms-on-isolated`, reference 160×90 (frames 8× down): volume mapping: multiple scattering 35872 × 1 spp (noise 3.00 %), single 3296 × 1 spp (noise 3.00 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| core ms off | -93.0 % | 94.7 % | 0.567 | 0.226 | 22.40 | 63.7 % | -5.9 % | 14.1 % | 0.027 | 6.3 % |
| his step1-volume-dir-ms-off-isolated | -93.1 % | 95.1 % | 0.566 | 0.227 | 22.38 | 65.2 % | -7.9 % | 14.7 % | 0.027 | 6.1 % |
| core ms on (diffusion) | -65.7 % | 61.8 % | 0.676 | 0.148 | 27.74 | 46.7 % | 359.8 % | 310.9 % | 0.157 | 22.3 % |
| his step1-volume-dir-ms-on-isolated | -65.8 % | 61.8 % | 0.676 | 0.148 | 27.73 | 47.4 % | 358.5 % | 309.2 % | 0.156 | 21.7 % |
| reference single scattering (volume) | -92.5 % | 94.3 % | 0.571 | 0.224 | 22.57 | 63.9 % | 0.0 % | 0.0 % | 0.000 | 0.0 % |

(from the run of 2026-11-28T19:15:15.271Z)

## frame: 'frame' lighting, his sun only (Step 3 default isolated, every multipleScattering mode)

`step3-default-dir-isolated`, reference 160×90 (frames 8× down): frame mapping: multiple scattering 35872 × 1 spp (noise 3.00 %), single 3296 × 1 spp (noise 3.00 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| core ms off (grid 64) | -94.2 % | 95.7 % | 0.558 | 0.228 | 22.19 | 65.6 % | -21.9 % | 28.3 % | 0.036 | 7.2 % |
| core ms diffusion (grid 64) | -65.7 % | 61.3 % | 0.679 | 0.148 | 27.79 | 45.5 % | 360.3 % | 294.6 % | 0.157 | 23.1 % |
| his step3-default-dir-isolated | -65.8 % | 61.3 % | 0.679 | 0.149 | 27.78 | 46.2 % | 358.8 % | 294.1 % | 0.157 | 22.4 % |
| core ms two-sided (grid 64) | 1.8 % | 28.8 % | 0.895 | 0.090 | 34.69 | 19.0 % | 1266.2 % | 1093.7 % | 0.217 | 51.5 % |
| his step4-multiple-scattering-two-sided-dir-isolated | 1.9 % | 28.8 % | 0.895 | 0.091 | 34.67 | 19.6 % | 1267.7 % | 1091.4 % | 0.217 | 51.2 % |
| core ms octaves (grid 64) | -62.3 % | 65.9 % | 0.778 | 0.157 | 27.87 | 29.0 % | 405.7 % | 384.2 % | 0.153 | 33.6 % |
| his step4-multiple-scattering-octaves-dir-isolated | -62.5 % | 66.4 % | 0.776 | 0.158 | 27.84 | 30.0 % | 403.2 % | 383.0 % | 0.152 | 32.6 % |
| core ms neural (generic MLP) (grid 64) | -6.0 % | 24.4 % | 0.920 | 0.078 | 37.85 | 22.1 % | 1161.1 % | 1008.6 % | 0.227 | 55.7 % |
| his step4-default-neural-dir-isolated | -12.1 % | 23.2 % | 0.922 | 0.078 | 37.74 | 21.3 % | 1078.8 % | 918.1 % | 0.222 | 52.8 % |
| core ms multi-scale (edge zero) (grid 64) | -66.0 % | 62.7 % | 0.672 | 0.150 | 27.70 | 44.9 % | 356.5 % | 252.0 % | 0.156 | 24.9 % |
| core ms multi-scale (edge clamp, his) (grid 64) | -66.1 % | 62.8 % | 0.673 | 0.151 | 27.69 | 44.8 % | 354.8 % | 249.3 % | 0.156 | 24.7 % |
| core ms multi-scale (σ = 2^k, paper) (grid 64) | -63.1 % | 60.7 % | 0.651 | 0.147 | 27.85 | 46.8 % | 395.6 % | 267.0 % | 0.163 | 27.7 % |
| reference single scattering (frame) | -92.5 % | 94.3 % | 0.571 | 0.224 | 22.57 | 63.9 % | 0.0 % | 0.0 % | 0.000 | 0.0 % |

(from the run of 2026-11-28T19:15:15.271Z)

## two: two overlapping bunnies, 'frame' lighting (density sums: order-independent, V90)

`step3-two-bunnies-dir-isolated`, reference 160×90 (frames 8× down): frame mapping: multiple scattering 28224 × 1 spp (noise 3.00 %), single 2944 × 1 spp (noise 2.98 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err | overlap bias (MS / SS) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| core diffusion (grid 64) | -66.9 % | 63.3 % | 0.654 | 0.184 | 25.91 | 45.3 % | 349.6 % | 282.2 % | 0.186 | 24.7 % | -73.0 % / 253.9 % |
| his step3-two-bunnies-dir-isolated | -67.0 % | 63.1 % | 0.654 | 0.184 | 25.90 | 45.8 % | 348.7 % | 282.6 % | 0.185 | 24.1 % | -73.0 % / 253.9 % |
| core ms off (grid 64) | -95.6 % | 96.9 % | 0.517 | 0.277 | 20.11 | 71.9 % | -39.8 % | 46.5 % | 0.061 | 8.0 % | -95.9 % / -46.2 % |
| reference single scattering (frame) | -92.6 % | 93.5 % | 0.549 | 0.269 | 20.86 | 67.5 % | 0.0 % | 0.0 % | 0.000 | 0.0 % | -92.4 % / 0.0 % |

(from the run of 2026-11-28T19:15:15.271Z)

## mix-red2: V79 (K6.8a): two overlapping bunnies, the second bunny red, absorbing, 'volume' lighting (the order-independent mixture; K6.11 deleted 'over')

`step3-two-bunnies-dir-isolated`, reference 160×90 (frames 8× down): volume mapping: multiple scattering 31680 × 1 spp (noise 3.00 %), single 2912 × 1 spp (noise 2.98 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err | overlap bias (MS / SS) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| core ms off | -91.4 % | 92.3 % | 0.731 | 0.242 | 22.45 | 27.1 % | -3.9 % | 14.6 % | 0.032 | 6.5 % | -91.8 % / -3.4 % |
| core ms on | -64.0 % | 61.5 % | 0.841 | 0.171 | 27.43 | 18.9 % | 300.8 % | 160.0 % | 0.148 | 16.7 % | -71.5 % / 234.5 % |
| reference single scattering (volume) | -91.0 % | 92.0 % | 0.737 | 0.239 | 22.64 | 25.3 % | 0.0 % | 0.0 % | 0.000 | 0.0 % | -91.5 % / 0.0 % |

(from the run of 2026-11-28T19:15:15.271Z)

## mix-red1: V79 (K6.8a): two overlapping bunnies, the first bunny red, absorbing, 'volume' lighting (the order-independent mixture; K6.11 deleted 'over')

`step3-two-bunnies-dir-isolated`, reference 160×90 (frames 8× down): volume mapping: multiple scattering 37472 × 1 spp (noise 3.00 %), single 2432 × 1 spp (noise 2.99 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err | overlap bias (MS / SS) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| core ms off | -87.7 % | 84.8 % | 0.725 | 0.169 | 25.69 | 40.3 % | -2.4 % | 12.5 % | 0.029 | 6.3 % | -77.0 % / -3.7 % |
| core ms on | -69.3 % | 73.4 % | 0.794 | 0.150 | 28.93 | 32.8 % | 143.8 % | 39.0 % | 0.068 | 12.2 % | -71.2 % / 20.2 % |
| reference single scattering (volume) | -87.4 % | 78.9 % | 0.736 | 0.162 | 25.84 | 36.4 % | 0.0 % | 0.0 % | 0.000 | 0.0 % | -76.1 % / 0.0 % |

(from the run of 2026-11-28T19:15:15.271Z)

## mix-dark2: V79 (K6.8a): two overlapping bunnies, the second bunny dark (albedo 0.1), 'volume' lighting (the order-independent mixture; K6.11 deleted 'over')

`step3-two-bunnies-dir-isolated`, reference 160×90 (frames 8× down): volume mapping: multiple scattering 42020 × 1 spp (noise 3.18 %, stopped by budget), single 2624 × 1 spp (noise 2.99 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err | overlap bias (MS / SS) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| core ms off | -92.1 % | 92.5 % | 0.745 | 0.208 | 22.71 | 22.6 % | -3.9 % | 15.6 % | 0.032 | 6.7 % | -91.7 % / -3.4 % |
| core ms on | -63.0 % | 53.9 % | 0.854 | 0.136 | 28.20 | 14.6 % | 347.3 % | 188.3 % | 0.147 | 16.5 % | -71.2 % / 236.0 % |
| reference single scattering (volume) | -91.7 % | 91.9 % | 0.751 | 0.202 | 22.92 | 20.0 % | 0.0 % | 0.0 % | 0.000 | 0.0 % | -91.4 % / 0.0 % |

(from the run of 2026-11-28T19:15:15.271Z)

## mix-dark1: V79 (K6.8a): two overlapping bunnies, the first bunny dark (albedo 0.1), 'volume' lighting (the order-independent mixture; K6.11 deleted 'over')

`step3-two-bunnies-dir-isolated`, reference 160×90 (frames 8× down): volume mapping: multiple scattering 11904 × 1 spp (noise 3.00 %), single 1696 × 1 spp (noise 2.99 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err | overlap bias (MS / SS) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| core ms off | -89.8 % | 67.4 % | 0.775 | 0.095 | 26.68 | 37.2 % | -0.1 % | 10.7 % | 0.023 | 6.4 % | -76.6 % / -4.2 % |
| core ms on | -67.1 % | 41.6 % | 0.848 | 0.073 | 31.28 | 30.1 % | 223.7 % | 44.3 % | 0.064 | 12.2 % | -54.9 % / 84.6 % |
| reference single scattering (volume) | -89.8 % | 26.0 % | 0.780 | 0.085 | 26.80 | 33.0 % | 0.0 % | 0.0 % | 0.000 | 0.0 % | -75.6 % / 0.0 % |

(from the run of 2026-11-28T19:15:15.271Z)

## mix: V79: two overlapping bunnies, 'volume' lighting (the order-independent mixture; K6.11 deleted 'over')

`step3-two-bunnies-dir-isolated`, reference 160×90 (frames 8× down): volume mapping: multiple scattering 28224 × 1 spp (noise 3.00 %), single 2944 × 1 spp (noise 2.98 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err | overlap bias (MS / SS) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| core ms off | -92.9 % | 93.9 % | 0.544 | 0.272 | 20.71 | 67.6 % | -4.2 % | 12.9 % | 0.032 | 6.1 % | -92.6 % / -3.6 % |
| core ms on | -68.2 % | 65.1 % | 0.642 | 0.187 | 25.61 | 47.7 % | 331.6 % | 285.9 % | 0.182 | 22.9 % | -73.8 % / 242.4 % |
| reference single scattering (volume) | -92.6 % | 93.5 % | 0.549 | 0.269 | 20.86 | 67.5 % | 0.0 % | 0.0 % | 0.000 | 0.0 % | -92.4 % / 0.0 % |

(from the run of 2026-11-28T19:15:15.271Z)

## silhouette: V80: silhouettes, 'volume' lighting ms off, reference single scattering at 4× the pixels (frames 2× down)

`step1-volume-dir-ms-off-isolated`, reference 640×360 (frames 2× down): volume mapping: single 2400 × 1 spp (noise 2.99 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| core ms off (prefix) | — | — | — | — | — | — | -8.3 % | 16.4 % | 0.052 | 52.5 % |
| his step1-volume-dir-ms-off-isolated | — | — | — | — | — | — | -10.2 % | 17.4 % | 0.055 | 56.3 % |

(from the run of 2026-11-28T19:15:15.271Z)

## silhouette-full: V80: silhouettes, 'volume' lighting ms off, reference single scattering at his full 1280 × 720

`step1-volume-dir-ms-off-isolated`, reference 1280×720 (frames 1× down): volume mapping: single 20512 × 1 spp (noise 1.00 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| core ms off (prefix) | — | — | — | — | — | — | -8.1 % | 17.2 % | 0.059 | 128.4 % |
| his step1-volume-dir-ms-off-isolated | — | — | — | — | — | — | -10.0 % | 18.0 % | 0.062 | 134.2 % |

## mie: Lorenz-Mie 'frame' phase (his table), sun only

`step4-frame-phase-lorenz-mie-dir-isolated`, reference 160×90 (frames 8× down): frame mapping: multiple scattering 219552 × 8 spp (noise 3.00 %), single 160 × 8 spp (noise 2.89 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| core ms neural (grid 64) | 3.7 % | 22.2 % | 0.871 | 0.072 | 38.36 | 31.4 % | 9833.4 % | 7760.4 % | 0.245 | 55.5 % |
| his step4-frame-phase-lorenz-mie-dir-isolated | -3.5 % | 23.5 % | 0.879 | 0.074 | 38.20 | 28.5 % | 9148.3 % | 7107.6 % | 0.242 | 52.8 % |
| core ms two-sided (grid 64) | -1.5 % | 31.7 % | 0.836 | 0.086 | 36.45 | 24.5 % | 9336.7 % | 6319.4 % | 0.245 | 48.3 % |
| core ms diffusion (grid 64) | -44.9 % | 45.1 % | 0.751 | 0.117 | 31.20 | 26.0 % | 5174.8 % | 3144.7 % | 0.220 | 34.2 % |
| core ms off (grid 64) | -99.0 % | 99.4 % | 0.593 | 0.238 | 21.16 | 45.1 % | -1.2 % | 28.4 % | 0.022 | 7.0 % |
| reference single scattering (frame) | -98.9 % | 99.2 % | 0.595 | 0.238 | 21.22 | 46.9 % | 0.0 % | 0.0 % | 0.000 | 0.0 % |

## mie-rgb: Mie RGB 'frame' phase (his tables), sun only

`step4-frame-phase-lorenz-mie-rgb-dir-isolated`, reference 160×90 (frames 8× down): frame mapping: multiple scattering 281920 × 8 spp (noise 3.00 %), single 160 × 8 spp (noise 2.89 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| core ms neural (grid 64) | 3.5 % | 22.1 % | 0.871 | 0.075 | 38.30 | 31.2 % | 9817.2 % | 7773.1 % | 0.245 | 55.5 % |
| his step4-frame-phase-lorenz-mie-rgb-dir-isolated | -3.6 % | 23.6 % | 0.879 | 0.077 | 38.15 | 28.5 % | 9133.3 % | 7100.5 % | 0.242 | 52.9 % |
| core ms two-sided (grid 64) | -1.7 % | 32.3 % | 0.836 | 0.089 | 36.43 | 24.5 % | 9321.3 % | 6297.7 % | 0.245 | 48.4 % |
| core ms diffusion (grid 64) | -45.0 % | 45.6 % | 0.750 | 0.119 | 31.18 | 26.0 % | 5166.2 % | 3129.8 % | 0.220 | 34.2 % |
| core ms off (grid 64) | -99.0 % | 99.4 % | 0.593 | 0.239 | 21.15 | 44.9 % | -1.2 % | 28.3 % | 0.022 | 7.0 % |
| reference single scattering (frame) | -98.9 % | 99.2 % | 0.595 | 0.239 | 21.21 | 46.7 % | 0.0 % | 0.0 % | 0.000 | 0.0 % |

## env: V96: his sky-midday environment only, 'frame' lighting: 'outward' irradiance (SH L2) and 'directional'

`step3-environment-sky-midday-env-isolated`, reference 160×90 (frames 8× down): frame mapping: multiple scattering 864 × 8 spp (noise 2.99 %), single 672 × 8 spp (noise 2.93 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| core outward, ms off (grid 64) | -85.9 % | 89.3 % | 0.606 | 0.211 | 24.04 | 55.9 % | 48.1 % | 49.4 % | 0.061 | 15.2 % |
| core outward, ms diffusion (grid 64) | -10.0 % | 42.1 % | 0.665 | 0.108 | 32.96 | 36.2 % | 846.5 % | 829.5 % | 0.216 | 56.4 % |
| core directional, ms diffusion (grid 64) | 7.1 % | 16.2 % | 0.931 | 0.060 | 41.08 | 14.9 % | 1026.8 % | 1135.3 % | 0.226 | 55.2 % |
| his step3-environment-sky-midday-env-isolated | 7.3 % | 17.0 % | 0.929 | 0.061 | 40.86 | 15.1 % | 1029.5 % | 1137.9 % | 0.225 | 54.5 % |
| core directional, ms two-sided (grid 64) | 7.1 % | 16.2 % | 0.931 | 0.060 | 41.08 | 14.9 % | 1026.8 % | 1135.3 % | 0.226 | 55.2 % |
| core directional, ms neural (grid 64) | 7.1 % | 16.2 % | 0.931 | 0.060 | 41.08 | 14.9 % | 1026.8 % | 1135.3 % | 0.226 | 55.2 % |
| reference single scattering (frame) | -90.5 % | 92.0 % | 0.599 | 0.220 | 23.55 | 65.2 % | 0.0 % | 0.0 % | 0.000 | 0.0 % |

## v80-phase-g-low: K6.3a / V80: step4-lighting-volume-phase-g-low-dir-isolated (his strict-bar failure through the core), 640 × 360

`step4-lighting-volume-phase-g-low-dir-isolated`, reference 640×360 (frames 2× down): volume mapping: multiple scattering 15808 × 1 spp (noise 3.00 %), single 3072 × 1 spp (noise 2.99 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| core (prefix) | -74.8 % | 71.7 % | 0.712 | 0.259 | 26.81 | 86.7 % | 48.4 % | 39.8 % | 0.137 | 46.5 % |
| his step4-lighting-volume-phase-g-low-dir-isolated | -75.0 % | 71.8 % | 0.711 | 0.261 | 26.77 | 91.1 % | 47.2 % | 39.4 % | 0.138 | 49.7 % |
| reference single scattering (volume) | -83.0 % | 87.0 % | 0.631 | 0.309 | 24.87 | 41.2 % | 0.0 % | 0.0 % | 0.000 | 0.0 % |

(from the run of 2026-11-28T19:15:15.271Z)

## v80-octave-extinction-high: K6.3a / V80: step4-octave-extinction-high-dir-isolated (his strict-bar failure through the core), 640 × 360

`step4-octave-extinction-high-dir-isolated`, reference 640×360 (frames 2× down): frame mapping: multiple scattering 28992 × 1 spp (noise 3.00 %), single 2400 × 1 spp (noise 2.99 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| core (prefix) (grid 64) | -79.9 % | 90.9 % | 0.617 | 0.338 | 23.99 | 72.4 % | 169.7 % | 164.3 % | 0.129 | 53.3 % |
| his step4-octave-extinction-high-dir-isolated | -80.1 % | 91.2 % | 0.615 | 0.340 | 23.96 | 76.8 % | 166.9 % | 161.3 % | 0.129 | 55.2 % |
| reference single scattering (frame) | -92.5 % | 95.0 % | 0.571 | 0.368 | 22.45 | 39.1 % | 0.0 % | 0.0 % | 0.000 | 0.0 % |

(from the run of 2026-11-28T19:15:15.271Z)

## v80-octaves-1: K6.3a / V80: step4-octaves-1-dir-isolated (his strict-bar failure through the core), 640 × 360

`step4-octaves-1-dir-isolated`, reference 640×360 (frames 2× down): frame mapping: multiple scattering 28992 × 1 spp (noise 3.00 %), single 2400 × 1 spp (noise 2.99 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| core (prefix) (grid 64) | -83.6 % | 88.0 % | 0.620 | 0.345 | 23.91 | 78.7 % | 119.8 % | 118.2 % | 0.118 | 48.1 % |
| his step4-octaves-1-dir-isolated | -83.8 % | 88.3 % | 0.618 | 0.347 | 23.89 | 83.3 % | 117.5 % | 116.4 % | 0.118 | 50.6 % |
| reference single scattering (frame) | -92.5 % | 95.0 % | 0.571 | 0.368 | 22.45 | 39.1 % | 0.0 % | 0.0 % | 0.000 | 0.0 % |

(from the run of 2026-11-28T19:15:15.271Z)

## wdas: WDAS cloud (sparse, Fp8), sun

`wdas`, reference 160×90 (frames 8× down): frame mapping: multiple scattering 8384 × 1 spp (noise 3.00 %), single 1536 × 1 spp (noise 3.00 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| volume core ms off | -86.8 % | 86.5 % | 0.481 | 0.356 | 15.43 | 99.2 % | 4.0 % | 9.1 % | 0.050 | 21.1 % |
| volume core ms on | -70.6 % | 71.1 % | 0.561 | 0.290 | 18.52 | 79.7 % | 131.0 % | 121.3 % | 0.186 | 26.1 % |
| volume core ms off, phase dipole | -86.8 % | 86.5 % | 0.481 | 0.356 | 15.43 | 99.2 % | 4.0 % | 9.1 % | 0.050 | 21.1 % |
| volume core ms on, phase dipole-ms | -70.6 % | 71.1 % | 0.561 | 0.290 | 18.52 | 79.7 % | 131.0 % | 121.3 % | 0.186 | 26.1 % |
| frame core ms off (grid 64) | -84.4 % | 84.1 % | 0.476 | 0.346 | 15.91 | 96.8 % | 22.4 % | 25.0 % | 0.081 | 21.9 % |
| frame core ms diffusion (grid 64) | -71.4 % | 71.7 % | 0.554 | 0.293 | 18.38 | 80.8 % | 125.3 % | 114.6 % | 0.181 | 25.1 % |
| frame core ms two-sided (grid 64) | -32.1 % | 31.7 % | 0.821 | 0.165 | 26.30 | 36.2 % | 434.2 % | 402.9 % | 0.297 | 58.5 % |
| frame core ms octaves (grid 64) | -54.3 % | 55.9 % | 0.715 | 0.229 | 21.14 | 40.0 % | 259.8 % | 250.2 % | 0.252 | 55.1 % |
| frame core ms neural (generic MLP) (grid 64) | -31.6 % | 33.1 % | 0.809 | 0.160 | 26.29 | 37.0 % | 438.1 % | 402.2 % | 0.307 | 57.6 % |
| frame core ms multi-scale (edge zero) (grid 64) | -69.3 % | 69.6 % | 0.578 | 0.284 | 18.71 | 76.2 % | 141.8 % | 129.4 % | 0.191 | 26.8 % |
| frame core ms multi-scale (edge clamp, his) (grid 64) | -69.3 % | 69.6 % | 0.578 | 0.284 | 18.71 | 76.2 % | 141.8 % | 129.4 % | 0.191 | 26.8 % |
| frame core ms multi-scale (σ = 2^k, paper) (grid 64) | -67.6 % | 67.9 % | 0.594 | 0.278 | 19.04 | 74.7 % | 154.9 % | 144.3 % | 0.199 | 27.6 % |
| reference single scattering (frame) | -87.3 % | 87.4 % | 0.481 | 0.352 | 15.31 | 75.4 % | 0.0 % | 0.0 % | 0.000 | 0.0 % |

(from the run of 2026-11-28T19:15:15.271Z)

## wdas-ambient: WDAS cloud, sun + ambient

`wdas-ambient`, reference 160×90 (frames 8× down): frame mapping: multiple scattering 5088 × 1 spp (noise 2.99 %), single 1568 × 1 spp (noise 2.99 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| volume core ms off | -85.0 % | 84.9 % | 0.433 | 0.358 | 15.01 | 107.4 % | 18.9 % | 19.0 % | 0.072 | 22.2 % |
| volume core ms on | -57.4 % | 57.7 % | 0.721 | 0.261 | 20.21 | 66.6 % | 237.0 % | 238.6 % | 0.253 | 42.3 % |
| volume core ms off, phase dipole | -86.9 % | 87.3 % | 0.420 | 0.365 | 14.60 | 108.3 % | 3.7 % | 8.9 % | 0.050 | 22.2 % |
| volume core ms on, phase dipole-ms | -64.8 % | 64.8 % | 0.644 | 0.284 | 18.72 | 70.8 % | 178.7 % | 172.8 % | 0.223 | 39.6 % |
| frame core ms off (grid 64) | -81.6 % | 81.3 % | 0.453 | 0.345 | 15.65 | 103.6 % | 45.2 % | 44.8 % | 0.113 | 24.7 % |
| frame core ms diffusion (grid 64) | -58.0 % | 58.2 % | 0.713 | 0.263 | 20.09 | 67.7 % | 232.2 % | 233.5 % | 0.250 | 41.2 % |
| frame core ms two-sided (grid 64) | -25.9 % | 25.6 % | 0.874 | 0.153 | 27.53 | 33.8 % | 486.2 % | 474.6 % | 0.323 | 82.1 % |
| frame core ms octaves (grid 64) | -55.2 % | 55.9 % | 0.734 | 0.245 | 20.27 | 46.6 % | 254.6 % | 254.7 % | 0.259 | 64.4 % |
| frame core ms neural (generic MLP) (grid 64) | -25.5 % | 27.6 % | 0.857 | 0.149 | 27.44 | 36.0 % | 489.5 % | 476.0 % | 0.326 | 81.2 % |
| frame core ms multi-scale (edge zero) (grid 64) | -56.3 % | 56.7 % | 0.735 | 0.255 | 20.38 | 64.2 % | 245.8 % | 242.0 % | 0.255 | 44.0 % |
| frame core ms multi-scale (edge clamp, his) (grid 64) | -56.3 % | 56.7 % | 0.735 | 0.255 | 20.38 | 64.2 % | 245.8 % | 242.0 % | 0.255 | 44.0 % |
| frame core ms multi-scale (σ = 2^k, paper) (grid 64) | -54.9 % | 55.4 % | 0.747 | 0.251 | 20.66 | 62.9 % | 256.6 % | 257.8 % | 0.259 | 45.1 % |
| reference single scattering (frame) | -87.4 % | 88.0 % | 0.420 | 0.360 | 14.51 | 88.8 % | 0.0 % | 0.0 % | 0.000 | 0.0 % |

(from the run of 2026-11-28T19:15:15.271Z)

## smoke: openvdb.org smoke (sparse), sun

`smoke`, reference 160×90 (frames 8× down): frame mapping: multiple scattering 6924 × 1 spp (noise 4.52 %, stopped by budget), single 2464 × 1 spp (noise 2.99 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| volume core ms off | -84.0 % | 77.9 % | 0.628 | 0.244 | 17.48 | 33.2 % | -5.6 % | 4.1 % | 0.028 | 6.0 % |
| volume core ms on | -57.6 % | 40.6 % | 0.719 | 0.164 | 22.17 | 20.7 % | 149.4 % | 124.0 % | 0.152 | 20.0 % |
| volume core ms off, phase dipole | -84.0 % | 77.9 % | 0.628 | 0.244 | 17.48 | 33.2 % | -5.6 % | 4.1 % | 0.028 | 6.0 % |
| volume core ms on, phase dipole-ms | -57.6 % | 40.6 % | 0.719 | 0.164 | 22.17 | 20.7 % | 149.4 % | 124.0 % | 0.152 | 20.0 % |
| frame core ms off (grid 64) | -83.8 % | 77.6 % | 0.627 | 0.243 | 17.47 | 34.3 % | -4.8 % | 6.5 % | 0.036 | 6.7 % |
| frame core ms diffusion (grid 64) | -58.0 % | 40.7 % | 0.714 | 0.165 | 22.10 | 20.6 % | 147.1 % | 120.1 % | 0.150 | 20.0 % |
| frame core ms two-sided (grid 64) | 29.8 % | 26.9 % | 0.855 | 0.108 | 28.08 | 16.4 % | 663.7 % | 442.9 % | 0.267 | 36.3 % |
| frame core ms octaves (grid 64) | -43.2 % | 53.5 % | 0.759 | 0.154 | 22.97 | 25.4 % | 234.5 % | 237.2 % | 0.199 | 42.5 % |
| frame core ms neural (generic MLP) (grid 64) | -2.0 % | 18.3 % | 0.828 | 0.086 | 31.47 | 24.9 % | 476.5 % | 377.3 % | 0.247 | 47.9 % |
| frame core ms multi-scale (edge zero) (grid 64) | -56.8 % | 39.8 % | 0.735 | 0.162 | 22.29 | 17.4 % | 154.1 % | 126.6 % | 0.153 | 20.3 % |
| frame core ms multi-scale (edge clamp, his) (grid 64) | -56.8 % | 39.8 % | 0.735 | 0.162 | 22.29 | 17.4 % | 154.1 % | 126.6 % | 0.153 | 20.3 % |
| frame core ms multi-scale (σ = 2^k, paper) (grid 64) | -56.1 % | 37.8 % | 0.740 | 0.158 | 22.24 | 17.2 % | 158.4 % | 133.3 % | 0.155 | 20.2 % |
| reference single scattering (frame) | -83.0 % | 77.0 % | 0.635 | 0.242 | 17.77 | 34.3 % | 0.0 % | 0.0 % | 0.000 | 0.0 % |

(from the run of 2026-11-28T19:15:15.271Z)

## smoke-ambient: smoke, sun + ambient

`smoke-ambient`, reference 160×90 (frames 8× down): frame mapping: multiple scattering 7220 × 1 spp (noise 3.04 %, stopped by budget), single 2624 × 1 spp (noise 3.00 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| volume core ms off | -80.5 % | 73.8 % | 0.527 | 0.249 | 16.92 | 53.6 % | 3.5 % | 10.5 % | 0.042 | 7.2 % |
| volume core ms on | -42.5 % | 26.6 % | 0.800 | 0.143 | 24.06 | 20.1 % | 205.1 % | 186.0 % | 0.195 | 33.5 % |
| volume core ms off, phase dipole | -82.7 % | 76.6 % | 0.514 | 0.257 | 16.47 | 54.0 % | -7.9 % | 7.4 % | 0.035 | 7.4 % |
| volume core ms on, phase dipole-ms | -50.2 % | 31.4 % | 0.733 | 0.160 | 22.25 | 21.5 % | 164.1 % | 144.2 % | 0.177 | 31.4 % |
| frame core ms off (grid 64) | -80.3 % | 73.9 % | 0.532 | 0.248 | 16.91 | 55.4 % | 4.5 % | 12.8 % | 0.049 | 8.3 % |
| frame core ms diffusion (grid 64) | -42.8 % | 26.5 % | 0.794 | 0.143 | 24.00 | 20.0 % | 203.4 % | 185.2 % | 0.194 | 33.5 % |
| frame core ms two-sided (grid 64) | 21.5 % | 18.0 % | 0.894 | 0.095 | 29.57 | 15.8 % | 545.1 % | 363.8 % | 0.269 | 50.4 % |
| frame core ms octaves (grid 64) | -47.5 % | 45.2 % | 0.747 | 0.161 | 21.76 | 29.2 % | 178.5 % | 158.6 % | 0.189 | 42.0 % |
| frame core ms neural (generic MLP) (grid 64) | -1.2 % | 12.8 % | 0.881 | 0.076 | 33.20 | 25.3 % | 424.3 % | 355.2 % | 0.253 | 63.2 % |
| frame core ms multi-scale (edge zero) (grid 64) | -41.9 % | 25.8 % | 0.808 | 0.140 | 24.19 | 17.0 % | 208.1 % | 183.7 % | 0.196 | 33.9 % |
| frame core ms multi-scale (edge clamp, his) (grid 64) | -41.9 % | 25.8 % | 0.808 | 0.140 | 24.19 | 17.0 % | 208.1 % | 183.7 % | 0.196 | 33.9 % |
| frame core ms multi-scale (σ = 2^k, paper) (grid 64) | -41.4 % | 24.8 % | 0.812 | 0.138 | 24.15 | 16.8 % | 211.0 % | 184.8 % | 0.197 | 33.7 % |
| reference single scattering (frame) | -81.2 % | 74.8 % | 0.521 | 0.252 | 16.80 | 50.7 % | 0.0 % | 0.0 % | 0.000 | 0.0 % |

(from the run of 2026-11-28T19:15:15.271Z)

## bunny-absorbing: absorbing bunny (albedo 0.5), sun

`bunny-absorbing`, reference 160×90 (frames 8× down): frame mapping: multiple scattering 4672 × 1 spp (noise 3.00 %), single 1280 × 1 spp (noise 2.98 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| volume core ms off | -46.6 % | 47.4 % | 0.958 | 0.108 | 30.73 | 5.9 % | -9.8 % | 11.8 % | 0.040 | 6.2 % |
| volume core ms on | -46.6 % | 47.4 % | 0.958 | 0.108 | 30.73 | 5.9 % | -9.8 % | 11.8 % | 0.040 | 6.2 % |
| volume core ms off, phase dipole | -46.6 % | 47.4 % | 0.958 | 0.108 | 30.73 | 5.9 % | -9.8 % | 11.8 % | 0.040 | 6.2 % |
| volume core ms on, phase dipole-ms | -46.6 % | 47.4 % | 0.958 | 0.108 | 30.73 | 5.9 % | -9.8 % | 11.8 % | 0.040 | 6.2 % |
| frame core ms off (grid 64) | -57.4 % | 57.7 % | 0.910 | 0.129 | 28.36 | 7.3 % | -28.1 % | 28.4 % | 0.069 | 6.4 % |
| frame core ms diffusion (grid 64) | -57.4 % | 57.7 % | 0.910 | 0.129 | 28.36 | 7.3 % | -28.1 % | 28.4 % | 0.069 | 6.4 % |
| frame core ms two-sided (grid 64) | -30.7 % | 32.7 % | 0.920 | 0.085 | 32.65 | 7.3 % | 16.9 % | 29.5 % | 0.066 | 9.2 % |
| frame core ms octaves (grid 64) | 63.5 % | 65.4 % | 0.931 | 0.108 | 30.99 | 20.5 % | 176.0 % | 173.2 % | 0.163 | 24.6 % |
| frame core ms neural (generic MLP) (grid 64) | -5.3 % | 12.5 % | 0.954 | 0.048 | 39.43 | 7.0 % | 59.9 % | 58.1 % | 0.090 | 10.6 % |
| frame core ms multi-scale (edge zero) (grid 64) | -57.4 % | 57.7 % | 0.910 | 0.129 | 28.36 | 7.3 % | -28.1 % | 28.4 % | 0.069 | 6.4 % |
| frame core ms multi-scale (edge clamp, his) (grid 64) | -57.4 % | 57.7 % | 0.910 | 0.129 | 28.36 | 7.3 % | -28.1 % | 28.4 % | 0.069 | 6.4 % |
| frame core ms multi-scale (σ = 2^k, paper) (grid 64) | -57.4 % | 57.7 % | 0.910 | 0.129 | 28.36 | 7.3 % | -28.1 % | 28.4 % | 0.069 | 6.4 % |
| reference single scattering (frame) | -40.8 % | 41.3 % | 0.977 | 0.094 | 32.56 | 5.7 % | 0.0 % | 0.0 % | 0.000 | 0.0 % |

(from the run of 2026-11-28T19:15:15.271Z)

## bunny-absorbing-ambient: absorbing bunny, sun + ambient

`bunny-absorbing-ambient`, reference 160×90 (frames 8× down): frame mapping: multiple scattering 3232 × 1 spp (noise 2.99 %), single 1536 × 1 spp (noise 2.98 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| volume core ms off | -38.5 % | 38.4 % | 0.962 | 0.097 | 32.03 | 7.8 % | 2.8 % | 10.2 % | 0.036 | 5.8 % |
| volume core ms on | -31.2 % | 31.0 % | 0.963 | 0.083 | 33.66 | 6.6 % | 15.1 % | 15.5 % | 0.047 | 6.7 % |
| volume core ms off, phase dipole | -47.0 % | 48.1 % | 0.954 | 0.115 | 29.97 | 8.0 % | -11.4 % | 12.4 % | 0.042 | 5.8 % |
| volume core ms on, phase dipole-ms | -43.6 % | 45.4 % | 0.955 | 0.108 | 30.54 | 7.0 % | -5.8 % | 10.7 % | 0.039 | 6.6 % |
| frame core ms off (grid 64) | -50.3 % | 50.4 % | 0.916 | 0.122 | 29.08 | 10.2 % | -16.9 % | 20.9 % | 0.058 | 6.6 % |
| frame core ms diffusion (grid 64) | -45.2 % | 44.9 % | 0.919 | 0.111 | 29.97 | 8.7 % | -8.4 % | 18.1 % | 0.054 | 6.3 % |
| frame core ms two-sided (grid 64) | -23.3 % | 24.7 % | 0.922 | 0.075 | 33.89 | 7.4 % | 28.2 % | 29.9 % | 0.072 | 8.4 % |
| frame core ms octaves (grid 64) | 56.4 % | 55.8 % | 0.933 | 0.105 | 31.10 | 16.6 % | 161.5 % | 159.2 % | 0.165 | 22.2 % |
| frame core ms neural (generic MLP) (grid 64) | -2.5 % | 11.2 % | 0.953 | 0.046 | 39.82 | 6.1 % | 63.0 % | 61.7 % | 0.098 | 9.2 % |
| frame core ms multi-scale (edge zero) (grid 64) | -45.2 % | 44.9 % | 0.919 | 0.111 | 29.97 | 8.7 % | -8.4 % | 18.1 % | 0.054 | 6.3 % |
| frame core ms multi-scale (edge clamp, his) (grid 64) | -45.2 % | 44.9 % | 0.919 | 0.111 | 29.97 | 8.7 % | -8.4 % | 18.1 % | 0.054 | 6.3 % |
| frame core ms multi-scale (σ = 2^k, paper) (grid 64) | -45.2 % | 44.9 % | 0.919 | 0.111 | 29.97 | 8.7 % | -8.4 % | 18.1 % | 0.054 | 6.3 % |
| reference single scattering (frame) | -40.2 % | 41.4 % | 0.975 | 0.099 | 31.90 | 7.3 % | 0.0 % | 0.0 % | 0.000 | 0.0 % |

(from the run of 2026-11-28T19:15:15.271Z)

## bunny-thin: thin bunny (extinction 5), sun

`bunny-thin`, reference 160×90 (frames 8× down): frame mapping: multiple scattering 15424 × 1 spp (noise 3.00 %), single 2592 × 1 spp (noise 3.00 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| volume core ms off | -53.0 % | 51.1 % | 0.868 | 0.123 | 29.30 | 17.9 % | -0.5 % | 2.8 % | 0.016 | 4.1 % |
| volume core ms on | -17.8 % | 17.0 % | 0.939 | 0.054 | 38.76 | 9.0 % | 74.1 % | 64.7 % | 0.097 | 12.2 % |
| volume core ms off, phase dipole | -53.0 % | 51.1 % | 0.868 | 0.123 | 29.30 | 17.9 % | -0.5 % | 2.8 % | 0.016 | 4.1 % |
| volume core ms on, phase dipole-ms | -17.8 % | 17.0 % | 0.939 | 0.054 | 38.76 | 9.0 % | 74.1 % | 64.7 % | 0.097 | 12.2 % |
| frame core ms off (grid 64) | -52.4 % | 50.6 % | 0.873 | 0.122 | 29.45 | 18.6 % | 0.7 % | 3.6 % | 0.019 | 4.4 % |
| frame core ms diffusion (grid 64) | -17.9 % | 17.0 % | 0.938 | 0.054 | 38.70 | 8.6 % | 73.8 % | 64.2 % | 0.097 | 12.4 % |
| frame core ms two-sided (grid 64) | 8.1 % | 9.0 % | 0.963 | 0.037 | 43.26 | 8.7 % | 128.8 % | 116.4 % | 0.133 | 22.6 % |
| frame core ms octaves (grid 64) | 36.3 % | 41.2 % | 0.933 | 0.082 | 35.66 | 39.1 % | 188.6 % | 185.4 % | 0.165 | 50.6 % |
| frame core ms neural (generic MLP) (grid 64) | 9.1 % | 10.9 % | 0.962 | 0.041 | 42.64 | 10.5 % | 131.0 % | 121.5 % | 0.134 | 23.6 % |
| frame core ms multi-scale (edge zero) (grid 64) | -17.4 % | 15.5 % | 0.953 | 0.051 | 39.35 | 7.0 % | 74.9 % | 68.6 % | 0.098 | 13.5 % |
| frame core ms multi-scale (edge clamp, his) (grid 64) | -17.3 % | 15.4 % | 0.953 | 0.051 | 39.39 | 7.0 % | 75.1 % | 68.8 % | 0.098 | 13.5 % |
| frame core ms multi-scale (σ = 2^k, paper) (grid 64) | -22.7 % | 20.3 % | 0.947 | 0.061 | 37.40 | 6.8 % | 63.7 % | 59.7 % | 0.089 | 12.2 % |
| reference single scattering (frame) | -52.7 % | 51.0 % | 0.867 | 0.123 | 29.32 | 18.4 % | 0.0 % | 0.0 % | 0.000 | 0.0 % |

(from the run of 2026-11-28T19:15:15.271Z)

## bunny-thin-ambient: thin bunny, sun + ambient

`bunny-thin-ambient`, reference 160×90 (frames 8× down): frame mapping: multiple scattering 6752 × 1 spp (noise 3.00 %), single 2496 × 1 spp (noise 2.98 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| volume core ms off | -50.1 % | 49.0 % | 0.761 | 0.129 | 28.17 | 30.1 % | -1.2 % | 4.6 % | 0.023 | 6.5 % |
| volume core ms on | -10.8 % | 10.2 % | 0.957 | 0.045 | 41.30 | 9.5 % | 76.8 % | 70.3 % | 0.116 | 19.5 % |
| volume core ms off, phase dipole | -51.4 % | 50.3 % | 0.753 | 0.131 | 27.88 | 29.9 % | -3.6 % | 5.3 % | 0.025 | 6.7 % |
| volume core ms on, phase dipole-ms | -13.3 % | 12.5 % | 0.949 | 0.050 | 39.85 | 9.9 % | 72.0 % | 65.0 % | 0.112 | 18.6 % |
| frame core ms off (grid 64) | -49.3 % | 48.3 % | 0.771 | 0.127 | 28.38 | 31.1 % | 0.5 % | 5.0 % | 0.025 | 7.1 % |
| frame core ms diffusion (grid 64) | -10.9 % | 10.4 % | 0.956 | 0.045 | 41.24 | 9.1 % | 76.6 % | 70.1 % | 0.116 | 19.7 % |
| frame core ms two-sided (grid 64) | 4.8 % | 5.8 % | 0.977 | 0.031 | 45.57 | 9.6 % | 107.9 % | 99.1 % | 0.135 | 29.6 % |
| frame core ms octaves (grid 64) | 9.0 % | 11.2 % | 0.973 | 0.043 | 42.91 | 31.5 % | 116.1 % | 111.9 % | 0.142 | 51.1 % |
| frame core ms neural (generic MLP) (grid 64) | 5.4 % | 6.8 % | 0.977 | 0.034 | 44.96 | 11.1 % | 109.1 % | 102.5 % | 0.135 | 30.7 % |
| frame core ms multi-scale (edge zero) (grid 64) | -10.6 % | 9.7 % | 0.966 | 0.043 | 41.85 | 7.8 % | 77.2 % | 72.6 % | 0.116 | 20.8 % |
| frame core ms multi-scale (edge clamp, his) (grid 64) | -10.5 % | 9.6 % | 0.966 | 0.043 | 41.89 | 7.8 % | 77.4 % | 72.8 % | 0.117 | 20.8 % |
| frame core ms multi-scale (σ = 2^k, paper) (grid 64) | -13.8 % | 12.4 % | 0.960 | 0.050 | 40.00 | 7.6 % | 70.9 % | 66.9 % | 0.112 | 19.5 % |
| reference single scattering (frame) | -49.6 % | 47.6 % | 0.746 | 0.127 | 28.12 | 26.3 % | 0.0 % | 0.0 % | 0.000 | 0.0 % |

(from the run of 2026-11-28T19:15:15.271Z)

## bunny-point: bunny, point light (falloff per lighting mode)

`bunny-point`, reference 160×90 (frames 8× down): volume mapping: multiple scattering 39232 × 1 spp (noise 3.00 %), single 4384 × 1 spp (noise 2.99 %); frame mapping: multiple scattering 55232 × 1 spp (noise 3.00 %), single 3776 × 1 spp (noise 2.99 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| volume core ms off | -87.7 % | 91.1 % | 0.716 | 0.247 | 19.55 | 24.6 % | -12.8 % | 18.5 % | 0.035 | 4.2 % |
| volume core ms on | -14.5 % | 29.0 % | 0.838 | 0.097 | 30.57 | 21.3 % | 504.5 % | 610.5 % | 0.230 | 31.4 % |
| volume core ms off, phase dipole | -87.7 % | 91.1 % | 0.716 | 0.247 | 19.55 | 24.6 % | -12.8 % | 18.5 % | 0.035 | 4.2 % |
| volume core ms on, phase dipole-ms | -14.5 % | 29.0 % | 0.838 | 0.097 | 30.57 | 21.3 % | 504.5 % | 610.5 % | 0.230 | 31.4 % |
| frame core ms off (grid 64) | -87.1 % | 91.3 % | 0.674 | 0.258 | 18.72 | 32.1 % | -7.4 % | 14.5 % | 0.032 | 4.5 % |
| frame core ms diffusion (grid 64) | -30.5 % | 26.8 % | 0.845 | 0.102 | 29.36 | 19.7 % | 398.9 % | 555.6 % | 0.225 | 32.2 % |
| frame core ms two-sided (grid 64) | 30.1 % | 28.1 % | 0.876 | 0.095 | 30.07 | 30.0 % | 833.7 % | 1068.7 % | 0.279 | 51.7 % |
| frame core ms octaves (grid 64) | -16.2 % | 32.5 % | 0.915 | 0.100 | 31.16 | 28.5 % | 501.2 % | 601.0 % | 0.237 | 50.4 % |
| frame core ms neural (generic MLP) (grid 64) | 23.6 % | 32.5 % | 0.904 | 0.092 | 31.99 | 29.3 % | 786.8 % | 1055.5 % | 0.282 | 51.2 % |
| frame core ms multi-scale (edge zero) (grid 64) | -22.5 % | 23.2 % | 0.847 | 0.094 | 30.56 | 20.7 % | 455.8 % | 607.4 % | 0.237 | 35.6 % |
| frame core ms multi-scale (edge clamp, his) (grid 64) | -22.6 % | 23.3 % | 0.847 | 0.094 | 30.58 | 20.7 % | 455.3 % | 608.5 % | 0.237 | 35.6 % |
| frame core ms multi-scale (σ = 2^k, paper) (grid 64) | -23.6 % | 24.5 % | 0.844 | 0.096 | 30.27 | 19.6 % | 448.2 % | 588.7 % | 0.236 | 34.7 % |
| reference single scattering (volume) | -85.9 % | 89.3 % | 0.732 | 0.241 | 19.97 | 27.2 % | 0.0 % | 0.0 % | 0.000 | 0.0 % |
| reference single scattering (frame) | -86.1 % | 90.7 % | 0.681 | 0.256 | 18.90 | 34.7 % | 0.0 % | 0.0 % | 0.000 | 0.0 % |

(from the run of 2026-11-28T19:15:15.271Z)

## smoke-hemi: smoke, sun + hemisphere light

`smoke-hemi`, reference 160×90 (frames 8× down): frame mapping: multiple scattering 8692 × 1 spp (noise 3.22 %, stopped by budget), single 2496 × 1 spp (noise 2.98 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| volume core ms off | -81.7 % | 75.0 % | 0.571 | 0.249 | 17.17 | 43.8 % | 0.8 % | 7.4 % | 0.039 | 7.5 % |
| volume core ms on | -47.9 % | 30.6 % | 0.759 | 0.151 | 23.45 | 19.8 % | 187.0 % | 165.5 % | 0.189 | 29.1 % |
| volume core ms off, phase dipole | -83.1 % | 76.8 % | 0.562 | 0.255 | 16.85 | 44.1 % | -6.8 % | 5.7 % | 0.034 | 7.6 % |
| volume core ms on, phase dipole-ms | -52.8 % | 33.9 % | 0.718 | 0.161 | 22.29 | 20.7 % | 160.1 % | 137.8 % | 0.174 | 28.0 % |
| frame core ms off (grid 64) | -81.5 % | 74.8 % | 0.572 | 0.248 | 17.15 | 45.3 % | 1.7 % | 9.4 % | 0.046 | 8.1 % |
| frame core ms diffusion (grid 64) | -48.3 % | 30.5 % | 0.754 | 0.152 | 23.39 | 19.8 % | 185.2 % | 162.8 % | 0.188 | 29.2 % |
| frame core ms two-sided (grid 64) | 25.1 % | 21.4 % | 0.878 | 0.103 | 28.89 | 16.3 % | 590.0 % | 394.9 % | 0.272 | 45.7 % |
| frame core ms octaves (grid 64) | -45.8 % | 49.1 % | 0.756 | 0.158 | 22.25 | 25.9 % | 199.1 % | 183.2 % | 0.195 | 43.1 % |
| frame core ms neural (generic MLP) (grid 64) | -1.2 % | 15.3 % | 0.857 | 0.085 | 32.48 | 28.1 % | 444.9 % | 371.7 % | 0.256 | 58.1 % |
| frame core ms multi-scale (edge zero) (grid 64) | -47.3 % | 30.1 % | 0.772 | 0.149 | 23.58 | 17.0 % | 190.7 % | 168.5 % | 0.190 | 29.6 % |
| frame core ms multi-scale (edge clamp, his) (grid 64) | -47.3 % | 30.1 % | 0.772 | 0.149 | 23.58 | 17.0 % | 190.7 % | 168.5 % | 0.190 | 29.6 % |
| frame core ms multi-scale (σ = 2^k, paper) (grid 64) | -46.7 % | 28.7 % | 0.778 | 0.147 | 23.53 | 16.9 % | 194.1 % | 169.3 % | 0.191 | 29.4 % |
| reference single scattering (frame) | -81.9 % | 75.6 % | 0.569 | 0.252 | 17.16 | 44.5 % | 0.0 % | 0.0 % | 0.000 | 0.0 % |

(from the run of 2026-11-28T19:15:15.271Z)

## wdas-probe: WDAS cloud, sun + light probe

`wdas-probe`, reference 160×90 (frames 8× down): frame mapping: multiple scattering 4480 × 1 spp (noise 3.00 %), single 1920 × 1 spp (noise 2.99 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| volume core ms off | -84.0 % | 83.9 % | 0.449 | 0.362 | 14.82 | 115.2 % | 27.8 % | 26.8 % | 0.093 | 23.1 % |
| volume core ms on | -52.5 % | 52.8 % | 0.788 | 0.254 | 20.95 | 61.0 % | 280.5 % | 283.4 % | 0.288 | 58.4 % |
| volume core ms off, phase dipole | -86.9 % | 87.6 % | 0.425 | 0.370 | 14.18 | 116.7 % | 5.0 % | 10.1 % | 0.056 | 22.9 % |
| volume core ms on, phase dipole-ms | -62.8 % | 62.8 % | 0.687 | 0.284 | 18.70 | 67.2 % | 198.3 % | 189.7 % | 0.245 | 53.2 % |
| frame core ms off (grid 64) | -80.3 % | 79.8 % | 0.485 | 0.349 | 15.54 | 109.9 % | 57.8 % | 56.8 % | 0.137 | 27.3 % |
| frame core ms diffusion (grid 64) | -53.0 % | 53.4 % | 0.780 | 0.257 | 20.85 | 61.9 % | 276.5 % | 277.5 % | 0.287 | 57.4 % |
| frame core ms two-sided (grid 64) | -23.7 % | 23.7 % | 0.891 | 0.156 | 28.11 | 33.6 % | 511.1 % | 497.3 % | 0.345 | 102.3 % |
| frame core ms octaves (grid 64) | -55.4 % | 56.4 % | 0.744 | 0.256 | 19.84 | 54.3 % | 257.0 % | 255.1 % | 0.269 | 74.5 % |
| frame core ms neural (generic MLP) (grid 64) | -23.3 % | 26.1 % | 0.868 | 0.156 | 27.88 | 39.0 % | 514.2 % | 501.1 % | 0.349 | 101.3 % |
| frame core ms multi-scale (edge zero) (grid 64) | -51.4 % | 52.0 % | 0.795 | 0.250 | 21.13 | 59.0 % | 289.1 % | 286.6 % | 0.290 | 60.6 % |
| frame core ms multi-scale (edge clamp, his) (grid 64) | -51.4 % | 52.0 % | 0.795 | 0.250 | 21.13 | 59.0 % | 289.1 % | 286.6 % | 0.290 | 60.6 % |
| frame core ms multi-scale (σ = 2^k, paper) (grid 64) | -50.2 % | 50.7 % | 0.804 | 0.245 | 21.40 | 57.7 % | 299.1 % | 299.9 % | 0.293 | 61.9 % |
| reference single scattering (frame) | -87.5 % | 88.1 % | 0.420 | 0.368 | 14.12 | 104.1 % | 0.0 % | 0.0 % | 0.000 | 0.0 % |

(from the run of 2026-11-28T19:15:15.271Z)

## bunny-absorbing-hemi: absorbing bunny, sun + hemisphere light

`bunny-absorbing-hemi`, reference 160×90 (frames 8× down): frame mapping: multiple scattering 3616 × 1 spp (noise 3.00 %), single 1344 × 1 spp (noise 3.00 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| volume core ms off | -41.4 % | 41.5 % | 0.962 | 0.102 | 31.63 | 6.7 % | -1.5 % | 8.8 % | 0.038 | 6.2 % |
| volume core ms on | -36.8 % | 36.9 % | 0.964 | 0.094 | 32.68 | 6.4 % | 6.2 % | 11.5 % | 0.043 | 7.1 % |
| volume core ms off, phase dipole | -46.7 % | 47.7 % | 0.956 | 0.112 | 30.25 | 6.8 % | -10.5 % | 11.5 % | 0.042 | 6.2 % |
| volume core ms on, phase dipole-ms | -44.7 % | 46.1 % | 0.957 | 0.108 | 30.63 | 6.6 % | -7.1 % | 10.7 % | 0.041 | 7.0 % |
| frame core ms off (grid 64) | -52.9 % | 53.0 % | 0.914 | 0.125 | 28.87 | 8.3 % | -20.8 % | 23.1 % | 0.063 | 6.4 % |
| frame core ms diffusion (grid 64) | -49.7 % | 49.7 % | 0.917 | 0.119 | 29.45 | 7.8 % | -15.5 % | 20.4 % | 0.060 | 6.7 % |
| frame core ms two-sided (grid 64) | -25.9 % | 27.3 % | 0.921 | 0.081 | 33.47 | 7.4 % | 24.5 % | 30.6 % | 0.072 | 9.2 % |
| frame core ms octaves (grid 64) | 59.6 % | 60.7 % | 0.932 | 0.108 | 31.04 | 18.8 % | 168.2 % | 163.8 % | 0.166 | 23.7 % |
| frame core ms neural (generic MLP) (grid 64) | -3.2 % | 11.4 % | 0.953 | 0.049 | 39.69 | 6.7 % | 62.7 % | 60.9 % | 0.097 | 10.3 % |
| frame core ms multi-scale (edge zero) (grid 64) | -49.7 % | 49.7 % | 0.917 | 0.119 | 29.45 | 7.8 % | -15.5 % | 20.4 % | 0.060 | 6.7 % |
| frame core ms multi-scale (edge clamp, his) (grid 64) | -49.7 % | 49.7 % | 0.917 | 0.119 | 29.45 | 7.8 % | -15.5 % | 20.4 % | 0.060 | 6.7 % |
| frame core ms multi-scale (σ = 2^k, paper) (grid 64) | -49.7 % | 49.7 % | 0.917 | 0.119 | 29.45 | 7.8 % | -15.5 % | 20.4 % | 0.060 | 6.7 % |
| reference single scattering (frame) | -40.5 % | 41.4 % | 0.976 | 0.098 | 32.14 | 6.7 % | 0.0 % | 0.0 % | 0.000 | 0.0 % |

(from the run of 2026-11-28T19:15:15.271Z)

## bunny-spectral: spectral 'dark-smoke' bunny (extinction 20), sun

`bunny-spectral`, reference 160×90 (frames 8× down): frame mapping: multiple scattering 26272 × 1 spp (noise 3.02 %), single 4736 × 1 spp (noise 2.99 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| volume core ms off | -79.2 % | 80.1 % | 0.820 | 0.211 | 21.84 | 14.8 % | -1.3 % | 3.8 % | 0.022 | 4.7 % |
| volume core ms on | -61.6 % | 60.2 % | 0.885 | 0.159 | 25.38 | 9.7 % | 82.4 % | 82.5 % | 0.102 | 9.6 % |
| volume core ms off, phase dipole | -79.2 % | 80.1 % | 0.820 | 0.211 | 21.84 | 14.8 % | -1.3 % | 3.8 % | 0.022 | 4.7 % |
| volume core ms on, phase dipole-ms | -61.6 % | 60.2 % | 0.885 | 0.159 | 25.38 | 9.7 % | 82.4 % | 82.5 % | 0.102 | 9.6 % |
| frame core ms off (grid 64) | -79.9 % | 80.6 % | 0.820 | 0.213 | 21.71 | 15.7 % | -4.8 % | 7.3 % | 0.029 | 4.6 % |
| frame core ms diffusion (grid 64) | -61.9 % | 60.4 % | 0.882 | 0.160 | 25.31 | 9.5 % | 80.9 % | 81.0 % | 0.101 | 9.6 % |
| frame core ms two-sided (grid 64) | -14.5 % | 18.4 % | 0.939 | 0.079 | 35.45 | 10.4 % | 305.4 % | 295.4 % | 0.202 | 23.0 % |
| frame core ms octaves (grid 64) | -14.4 % | 22.7 % | 0.946 | 0.082 | 34.97 | 18.3 % | 306.1 % | 306.9 % | 0.194 | 31.1 % |
| frame core ms neural (generic MLP) (grid 64) | -61.9 % | 60.4 % | 0.882 | 0.160 | 25.31 | 9.5 % | 80.9 % | 81.0 % | 0.101 | 9.6 % |
| frame core ms multi-scale (edge zero) (grid 64) | -61.9 % | 60.4 % | 0.882 | 0.160 | 25.31 | 9.5 % | 80.9 % | 81.0 % | 0.101 | 9.6 % |
| frame core ms multi-scale (edge clamp, his) (grid 64) | -61.9 % | 60.4 % | 0.882 | 0.160 | 25.31 | 9.5 % | 80.9 % | 81.0 % | 0.101 | 9.6 % |
| frame core ms multi-scale (σ = 2^k, paper) (grid 64) | -61.9 % | 60.4 % | 0.882 | 0.160 | 25.31 | 9.5 % | 80.9 % | 81.0 % | 0.101 | 9.6 % |
| reference single scattering (frame) | -78.9 % | 79.6 % | 0.823 | 0.210 | 21.98 | 18.6 % | 0.0 % | 0.0 % | 0.000 | 0.0 % |

(from the run of 2026-11-28T19:15:15.271Z)

## bunny-spectral-hemi: spectral 'dark-smoke' bunny, sun + hemisphere light (per-channel shadowed ambient)

`bunny-spectral-hemi`, reference 160×90 (frames 8× down): frame mapping: multiple scattering 15008 × 1 spp (noise 3.01 %), single 5792 × 1 spp (noise 3.00 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| volume core ms off | -74.5 % | 75.0 % | 0.804 | 0.209 | 21.90 | 18.5 % | 10.4 % | 11.7 % | 0.041 | 5.5 % |
| volume core ms on | -51.7 % | 50.5 % | 0.884 | 0.145 | 26.57 | 9.3 % | 108.7 % | 110.7 % | 0.136 | 13.2 % |
| volume core ms off, phase dipole | -78.1 % | 78.8 % | 0.780 | 0.223 | 20.99 | 18.7 % | -5.1 % | 6.8 % | 0.031 | 5.4 % |
| volume core ms on, phase dipole-ms | -58.2 % | 56.9 % | 0.851 | 0.164 | 24.81 | 9.9 % | 80.8 % | 79.2 % | 0.112 | 12.9 % |
| frame core ms off (grid 64) | -75.1 % | 75.6 % | 0.805 | 0.212 | 21.79 | 20.0 % | 7.8 % | 10.1 % | 0.040 | 5.1 % |
| frame core ms diffusion (grid 64) | -52.0 % | 50.5 % | 0.884 | 0.146 | 26.49 | 9.5 % | 107.4 % | 110.3 % | 0.135 | 12.8 % |
| frame core ms two-sided (grid 64) | -15.0 % | 16.4 % | 0.935 | 0.081 | 35.42 | 10.6 % | 267.8 % | 265.4 % | 0.213 | 25.5 % |
| frame core ms octaves (grid 64) | -20.2 % | 24.8 % | 0.940 | 0.090 | 33.30 | 14.4 % | 245.0 % | 252.7 % | 0.193 | 30.5 % |
| frame core ms neural (generic MLP) (grid 64) | -52.0 % | 50.5 % | 0.884 | 0.146 | 26.49 | 9.5 % | 107.4 % | 110.3 % | 0.135 | 12.8 % |
| frame core ms multi-scale (edge zero) (grid 64) | -52.0 % | 50.5 % | 0.884 | 0.146 | 26.49 | 9.5 % | 107.4 % | 110.3 % | 0.135 | 12.8 % |
| frame core ms multi-scale (edge clamp, his) (grid 64) | -52.0 % | 50.5 % | 0.884 | 0.146 | 26.49 | 9.5 % | 107.4 % | 110.3 % | 0.135 | 12.8 % |
| frame core ms multi-scale (σ = 2^k, paper) (grid 64) | -52.0 % | 50.5 % | 0.884 | 0.146 | 26.49 | 9.5 % | 107.4 % | 110.3 % | 0.135 | 12.8 % |
| reference single scattering (frame) | -76.9 % | 78.0 % | 0.787 | 0.221 | 21.30 | 22.4 % | 0.0 % | 0.0 % | 0.000 | 0.0 % |

(from the run of 2026-11-28T19:15:15.271Z)

## wdas-ambient-only: V128: wdas-ambient-only (single scattering, dual-lobe 0.8 / −0.3 / 0.2)

`wdas-ambient-only`, reference 160×90 (frames 8× down): frame mapping: single 12192 × 1 spp (noise 3.00 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| volume core ms off, AO on | — | — | — | — | — | — | 83.7 % | 127.5 % | 0.140 | 23.7 % |
| volume core ms off, AO on, phase dipole | — | — | — | — | — | — | -0.3 % | 19.7 % | 0.064 | 23.3 % |
| volume core ms off, AO off | — | — | — | — | — | — | 714.6 % | 1046.6 % | 0.332 | 54.2 % |
| frame core ms off, AO on (grid 64) | — | — | — | — | — | — | 145.6 % | 213.4 % | 0.180 | 26.0 % |
| frame core ms off, AO on, shadowRes 128 (grid 128) | — | — | — | — | — | — | 89.1 % | 138.1 % | 0.145 | 24.6 % |

(from the run of 2026-11-28T19:15:15.271Z)

## wdas-ambient-only-iso: V128: wdas-ambient-only-iso (single scattering, isotropic phase)

`wdas-ambient-only-iso`, reference 160×90 (frames 8× down): frame mapping: single 5888 × 1 spp (noise 3.00 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| volume core ms off, AO on | — | — | — | — | — | — | 5.4 % | 9.8 % | 0.049 | 21.0 % |
| volume core ms off, AO on, phase dipole | — | — | — | — | — | — | 5.4 % | 9.8 % | 0.049 | 21.0 % |
| volume core ms off, AO off | — | — | — | — | — | — | 367.2 % | 383.9 % | 0.288 | 53.7 % |
| frame core ms off, AO on (grid 64) | — | — | — | — | — | — | 40.9 % | 42.7 % | 0.100 | 23.2 % |
| frame core ms off, AO on, shadowRes 128 (grid 128) | — | — | — | — | — | — | 8.5 % | 11.7 % | 0.051 | 21.6 % |

(from the run of 2026-11-28T19:15:15.271Z)

## smoke-ambient-only: V128: smoke-ambient-only (single scattering, dual-lobe 0.8 / −0.3 / 0.2)

`smoke-ambient-only`, reference 160×90 (frames 8× down): frame mapping: single 8384 × 1 spp (noise 3.00 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| volume core ms off, AO on | — | — | — | — | — | — | 22.7 % | 24.7 % | 0.078 | 9.3 % |
| volume core ms off, AO on, phase dipole | — | — | — | — | — | — | -11.9 % | 17.7 % | 0.053 | 9.7 % |
| volume core ms off, AO off | — | — | — | — | — | — | 319.6 % | 238.7 % | 0.232 | 40.4 % |
| frame core ms off, AO on (grid 64) | — | — | — | — | — | — | 24.3 % | 26.5 % | 0.080 | 9.9 % |
| frame core ms off, AO on, shadowRes 128 (grid 128) | — | — | — | — | — | — | 24.1 % | 25.2 % | 0.079 | 9.3 % |

(from the run of 2026-11-28T19:15:15.271Z)

## smoke-ambient-only-iso: V128: smoke-ambient-only-iso (single scattering, isotropic phase)

`smoke-ambient-only-iso`, reference 160×90 (frames 8× down): frame mapping: single 5824 × 1 spp (noise 2.99 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| volume core ms off, AO on | — | — | — | — | — | — | -7.1 % | 7.4 % | 0.037 | 6.3 % |
| volume core ms off, AO on, phase dipole | — | — | — | — | — | — | -7.1 % | 7.4 % | 0.037 | 6.3 % |
| volume core ms off, AO off | — | — | — | — | — | — | 217.6 % | 172.8 % | 0.207 | 43.7 % |
| frame core ms off, AO on (grid 64) | — | — | — | — | — | — | -5.9 % | 7.8 % | 0.040 | 7.4 % |
| frame core ms off, AO on, shadowRes 128 (grid 128) | — | — | — | — | — | — | -6.1 % | 6.6 % | 0.035 | 6.1 % |

(from the run of 2026-11-28T19:15:15.271Z)

## bunny-absorbing-ambient-only: V128: bunny-absorbing-ambient-only (single scattering, dual-lobe 0.8 / −0.3 / 0.2)

`bunny-absorbing-ambient-only`, reference 160×90 (frames 8× down): frame mapping: single 12416 × 1 spp (noise 3.00 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| volume core ms off, AO on | — | — | — | — | — | — | 59.9 % | 89.7 % | 0.090 | 6.8 % |
| volume core ms off, AO on, phase dipole | — | — | — | — | — | — | -15.3 % | 29.6 % | 0.052 | 6.9 % |
| volume core ms off, AO off | — | — | — | — | — | — | 748.9 % | 1120.2 % | 0.266 | 26.7 % |
| frame core ms off, AO on (grid 64) | — | — | — | — | — | — | 34.4 % | 48.3 % | 0.071 | 7.1 % |
| frame core ms off, AO on, shadowRes 128 (grid 128) | — | — | — | — | — | — | 61.6 % | 91.9 % | 0.091 | 6.6 % |

(from the run of 2026-11-28T19:15:15.271Z)

## bunny-absorbing-ambient-only-iso: V128: bunny-absorbing-ambient-only-iso (single scattering, isotropic phase)

`bunny-absorbing-ambient-only-iso`, reference 160×90 (frames 8× down): frame mapping: single 5888 × 1 spp (noise 3.00 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| volume core ms off, AO on | — | — | — | — | — | — | -12.7 % | 14.0 % | 0.043 | 5.4 % |
| volume core ms off, AO on, phase dipole | — | — | — | — | — | — | -12.7 % | 14.0 % | 0.043 | 5.4 % |
| volume core ms off, AO off | — | — | — | — | — | — | 363.5 % | 382.8 % | 0.228 | 28.6 % |
| frame core ms off, AO on (grid 64) | — | — | — | — | — | — | -26.6 % | 29.0 % | 0.066 | 5.7 % |
| frame core ms off, AO on, shadowRes 128 (grid 128) | — | — | — | — | — | — | -11.7 % | 13.4 % | 0.041 | 5.4 % |

(from the run of 2026-11-28T19:15:15.271Z)

## wdas-probe-only: V128: wdas-probe-only (single scattering, dual-lobe 0.8 / −0.3 / 0.2)

`wdas-probe-only`, reference 160×90 (frames 8× down): frame mapping: single 13280 × 1 spp (noise 3.00 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| volume core ms off, AO on | — | — | — | — | — | — | 96.9 % | 115.6 % | 0.132 | 20.5 % |
| volume core ms off, AO on, phase dipole | — | — | — | — | — | — | 3.2 % | 26.7 % | 0.070 | 20.3 % |
| volume core ms off, AO off | — | — | — | — | — | — | 758.5 % | 929.4 % | 0.305 | 38.8 % |
| frame core ms off, AO on (grid 64) | — | — | — | — | — | — | 162.4 % | 198.6 % | 0.169 | 22.4 % |
| frame core ms off, AO on, shadowRes 128 (grid 128) | — | — | — | — | — | — | 101.7 % | 124.7 % | 0.136 | 21.1 % |

(from the run of 2026-11-28T19:15:15.271Z)

## wdas-probe-only-iso: V128: wdas-probe-only-iso (single scattering, isotropic phase)

`wdas-probe-only-iso`, reference 160×90 (frames 8× down): frame mapping: single 6400 × 1 spp (noise 3.00 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| volume core ms off, AO on | — | — | — | — | — | — | -2.5 % | 10.4 % | 0.053 | 20.7 % |
| volume core ms off, AO on, phase dipole | — | — | — | — | — | — | -2.5 % | 10.4 % | 0.053 | 20.7 % |
| volume core ms off, AO off | — | — | — | — | — | — | 325.1 % | 327.4 % | 0.256 | 36.1 % |
| frame core ms off, AO on (grid 64) | — | — | — | — | — | — | 29.9 % | 34.0 % | 0.087 | 21.2 % |
| frame core ms off, AO on, shadowRes 128 (grid 128) | — | — | — | — | — | — | -0.1 % | 9.6 % | 0.051 | 21.2 % |

(from the run of 2026-11-28T19:15:15.271Z)

## smoke-hemi-jitter: K6.11b: smoke-hemi, 'frame' neural, static vs jittered (multi-frame mode)

`smoke-hemi`, reference 160×90 (frames 8× down): frame mapping: multiple scattering 8700 × 1 spp (noise 3.22 %, stopped by budget), single 2496 × 1 spp (noise 2.98 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| frame neural ms off, static (1 frame of 4) (grid 64) | -81.5 % | 74.8 % | 0.572 | 0.248 | 17.15 | 45.3 % | 1.7 % | 9.4 % | 0.046 | 8.1 % |
| frame neural, static (1 frame of 4) (grid 64) | -1.2 % | 15.3 % | 0.857 | 0.085 | 32.48 | 28.0 % | 444.9 % | 371.7 % | 0.256 | 58.1 % |
| frame neural ms off, jitter + temporal, 32 frames (grid 64) | -81.5 % | 74.8 % | 0.572 | 0.248 | 17.17 | 45.0 % | 1.8 % | 9.2 % | 0.045 | 8.0 % |
| frame neural, jitter + temporal, 32 frames (grid 64) | -1.4 % | 15.4 % | 0.857 | 0.085 | 32.45 | 28.1 % | 443.9 % | 372.0 % | 0.256 | 58.2 % |
| frame neural ms off, jitter, mean of 32 frames (no temporal) (grid 64) | -81.4 % | 74.6 % | 0.574 | 0.248 | 17.20 | 45.0 % | 2.5 % | 9.3 % | 0.045 | 8.0 % |
| frame neural, jitter, mean of 32 frames (no temporal) (grid 64) | -1.3 % | 15.4 % | 0.857 | 0.085 | 32.45 | 28.2 % | 444.5 % | 372.0 % | 0.256 | 58.2 % |
| frame neural ms off, static, AO off (grid 64) | -82.6 % | 76.9 % | 0.570 | 0.252 | 16.93 | 47.5 % | -4.3 % | 10.3 % | 0.049 | 8.5 % |
| frame neural, static, AO off (grid 64) | -0.1 % | 15.4 % | 0.860 | 0.093 | 32.65 | 26.8 % | 450.8 % | 378.2 % | 0.262 | 57.6 % |
| reference single scattering (frame) | -81.9 % | 75.5 % | 0.569 | 0.252 | 17.16 | 44.5 % | 0.0 % | 0.0 % | 0.000 | 0.0 % |

(from the run of 2026-11-28T19:15:15.271Z)

## bunny-absorbing-hemi-jitter: K6.11b: bunny-absorbing-hemi, 'frame' neural, static vs jittered (multi-frame mode)

`bunny-absorbing-hemi`, reference 160×90 (frames 8× down): frame mapping: multiple scattering 3616 × 1 spp (noise 3.00 %), single 1344 × 1 spp (noise 3.00 %).

| Image | vs MS: lum. bias | median rel. err | SSIM (rect) | FLIP (rect) | PSNR dB | silhouette err | vs SS: lum. bias | median rel. err | FLIP (rect) | silhouette err |
|---|---|---|---|---|---|---|---|---|---|---|
| frame neural ms off, static (1 frame of 4) (grid 64) | -52.9 % | 53.0 % | 0.914 | 0.125 | 28.87 | 8.3 % | -20.8 % | 23.1 % | 0.063 | 6.4 % |
| frame neural, static (1 frame of 4) (grid 64) | -3.2 % | 11.4 % | 0.953 | 0.049 | 39.69 | 6.7 % | 62.7 % | 60.9 % | 0.097 | 10.3 % |
| frame neural ms off, jitter + temporal, 32 frames (grid 64) | -52.8 % | 52.8 % | 0.915 | 0.124 | 28.92 | 8.2 % | -20.7 % | 22.7 % | 0.062 | 6.4 % |
| frame neural, jitter + temporal, 32 frames (grid 64) | -4.1 % | 11.7 % | 0.953 | 0.049 | 39.77 | 6.7 % | 61.1 % | 58.1 % | 0.096 | 10.4 % |
| frame neural ms off, jitter, mean of 32 frames (no temporal) (grid 64) | -51.0 % | 51.0 % | 0.922 | 0.121 | 29.32 | 8.2 % | -17.7 % | 20.6 % | 0.059 | 6.4 % |
| frame neural, jitter, mean of 32 frames (no temporal) (grid 64) | -1.2 % | 11.1 % | 0.957 | 0.047 | 40.19 | 6.7 % | 66.0 % | 64.5 % | 0.100 | 10.5 % |
| frame neural ms off, static, AO off (grid 64) | -52.8 % | 52.7 % | 0.912 | 0.126 | 28.75 | 8.6 % | -20.7 % | 22.5 % | 0.066 | 6.5 % |
| frame neural, static, AO off (grid 64) | -3.2 % | 11.9 % | 0.954 | 0.052 | 38.93 | 6.8 % | 62.6 % | 61.2 % | 0.098 | 10.3 % |
| reference single scattering (frame) | -40.5 % | 41.4 % | 0.976 | 0.098 | 32.14 | 6.7 % | 0.0 % | 0.0 % | 0.000 | 0.0 % |

(from the run of 2026-11-28T19:15:15.271Z)
