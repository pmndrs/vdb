# K6.Nb2-d: a phase-weighted exit for the 'neural' multiple-scattering term (design note and oracle)

Issue [#15](https://github.com/pmndrs/vdb/issues/15); owner question 4 of [#31](https://github.com/pmndrs/vdb/issues/31).
Status 2026-11-29: **design written, oracle run, prototype not built.** The oracle says no to the design the issue names
(§5); §6 records the one variant that could pass, for the owner. Evidence and commands: the
[K6-Nb2-d handoff](../../archive/handoffs/K6-Nb2-d.md).

> **Correction (K6.Nb2-b-a, 2026-11-29).** The WDAS rows of §5 traced a scrambled medium (a transposed dense lattice in
> the oracle's loader, fixed). The corrected rows and means are in the K6-Nb2-d handoff's correction note; no conclusion
> here changes (WDAS dual-lobe: iso −2.9 %, a perfect mean cosine −10.7 %, two moments −7.3 %).

## 1. The problem

Every multiple-scattering (MS) mode of the frame renderer writes a slot total per grid voxel, and the gathers add the
scattered part S = total − direct as isotropic radiance: `direct · phasê + (total − direct)` (his `frameShadowedLight`,
V229). 'neural' predicts S as the scattered fluence at the voxel (K6.N: the trainer's target is total − direct of a slot,
isotropic weight 1). The fluence is view-independent, so no network input can say how much of it travels toward the
camera. With Henyey-Greenstein g 0.8 (our default phase) the scattered light near the lit side still travels away from the
light, and a view into the back lobe sees too much of it: the K7.4 HG bunny groups read +168 % (absorbing) and +194 % (thin)
with every network (K6-Nb2 §4).

K7.4c already built an exit for that part (internal `msExit`, V229): a MODELLED mean cosine μ of the scattered radiance along
the light (small-angle transport, Poisson orders: μ = (D^{1−αḡ} − D) / S clamped to [0, ḡ]) and an HG-lobe or dipole weight.
It fixed the thin and absorbing HG bunnies and over-darkened every thick medium (WDAS HG −3 → −44 %, the dual-lobe groups'
mean 13 → 25 %). The question here: would a LEARNED moment (a second network output) do better, and which form?

## 2. Estimators

Notation: at a point x, L_s(ω) is the scattered radiance (≥ 1 scattering) travelling in direction ω; o the direction toward
the camera (−view ray); l the unit direction to the light, so the light travels along a = −l. The phase p has Legendre
coefficients g_n (HG: gⁿ; dual-lobe (1 − w) g₁ⁿ + w g₂ⁿ), ḡ = g₁ its mean cosine. Its moments:
F = ∫ L_s dω (the fluence, today's output), J = ∫ L_s ω dω (the flux vector), m_n = ∫ L_s P_n(ω·a) dω (Legendre moments
about the light's travel; m₀ = F, m₁ = J·a). The exact MS in-scattering toward the camera is E = ∫ p(ω·o) L_s(ω) dω. The
models, each × α / 4π (the 4π · phase convention of the frame: `phasê`):

| model | in-scattering (× 1 / 4π) | per-slot outputs |
|---|---|---|
| iso (today) | F | F |
| dipole (the issue: 1 + 3 ḡ ĵ·ω) | Σ_i w_i max(F + 3 g_i J·o, 0) (P1 radiance; per-lobe clamp as K6.Q1c) | F, J (3) or J·a (1) |
| P2-L, P4-L | max(Σ_{n≤N} (2n + 1) g_n m_n P_n(a·o), 0) (truncated series about the light) | F, m₁ … m_N |
| hg-L | F Σ_i w_i HGˆ(g_i μ, a·o), μ = clamp(m₁ / F, 0, 0.99) (K7.4c 'hg' with a learned μ; HGˆ = 4π HG) | F, μ |
| model (K7.4c) | the same with μ = clamp((D^{1−αḡ} − D) / F, 0, ḡ) | F (D is in the stack) |
| iso+hg-L | F Σ_i w_i [β + (1 − β) HGˆ(g_i κ, a·o)], fitted to m₁, m₂: κ = m₂ / m₁, 1 − β = m₁² / (F m₂) | F, m₁, m₂ |

The last is the radiance as an isotropic part plus an HG lobe about the light (exact for that shape; Funk–Hecke gives each
term). The HG lobe forms keep energy (HGˆ averages to 1 over the sphere); the truncated series do not stay positive.

## 3. What the network and the trainer would need

- **Target** (`scripts/k6/neural/trace.mjs` `estimateScatteredFluence`): each path already starts at x in a uniform direction
  d and returns the radiance R arriving from d, which travels along −d. The moments need no new paths: m₁ = 4π mean(R (d·l))
  and m₂ = 4π mean(R P₂(d·l)) (ω·a = d·l). The ratios m₁ / F, m₂ / m₁ of noisy means are biased at small path counts
  (Jensen; the oracle's hg-L frame bias on the thin HG bunny reads +10.2 / +4.4 / +4.9 / +3.2 % at 32 / 128 / 256 / 512 paths): train the
  moments as fractions of F with the trainer's relative loss on (m̂ F_t − m_t) (unbiased in the noisy targets), not on
  ratios of targets.
- **Network**: the shipped 20 → 32 → 32 → 1 network gains one (hg-L) or two (iso+hg-L) output rows. To keep the shipped
  fluence output byte for byte, train only the new rows on the frozen trunk (+33 weights per output, a linear head on h₂) and
  fall back to a retrained trunk only if the head cannot fit. Output transform: a new `VdbFrameMlp.info.z` mode (2: o₀ →
  exp(min(o₀, 4)), o₁, o₂ → logistic × 0.99).
- **Kernel** (`core/frame/wgsl/lighting.ts`): `vdbFrameMlpForward` returns a vec4f (the outputs) instead of f32; both
  evaluators (generic, packed) and the spectral kernel (per channel, K7.4a). The transmittance pass stores the moments per
  slot in new stack targets.
- **Stack** (grey: t0–t3 hold sky up/down, 6 totals, 6 directs, the AO visibilities, 16 channels, full): hg-L needs 6 values
  per voxel (2 rgba16float targets per cascade, or 1 if only slots 0–3 get it), iso+hg-L 12 (3 targets). Layout after the
  slot groups and the K6.Q1d dipole targets (the `transmittanceOrigin` table grows; `vdbFrameStackTargets` /
  `vdbFrameFitGridResolution` count them; allocated only while the setting is on).
- **Gather**: `vdbFrameMsExit` gains a 'learned' mode that reads μ (and β, κ) from the stack at the visible position instead
  of `vdbFrameMsExitMean`; the HG chunk exists (K7.4c). Both lightings' gathers already call it at every scene light's
  scattered part; 'volume' lighting has no stack for the network (it runs 'neural' as diffusion), so 'volume' keeps the model.
- **Twins and probes**: `tools/frame/mlp.ts` (multi-output forward, the twin of the new info mode), `tools/frame/stack.ts`
  and `spectral-stack.ts` (the targets), `tools/frame/ms-exit.ts` (the mode); k6-core frame and gather probes with
  `?msExit=learned`, mutations `mlp-moment` (the twin drops output 1) and `wgsl-ms-exit-learned` (the kernel's μ halved);
  `frame-neural-train.test.ts`: m₁ of a single-scattering slab against its quadrature (the moment of HG single scattering
  is analytic in a thin slab).

## 4. Cost

| item | hg-L (one output) | iso+hg-L (two outputs) |
|---|---|---|
| weights | +33 (frozen-trunk head) | +66 |
| grey stack per voxel (today 48 B with the grids) | +16 B (+33 %); +8 B if slots 0–3 only | +24 B (+50 %) |
| spectral stack per voxel (today 120 B) | +40 B (18 values, 5 targets) | +72 B (36 values, 9 targets) |
| side 64, one cascade (grey) | 12 → 16 MiB | 12 → 18 MiB |
| WGSL | a second and third output row in each MLP transmittance kernel, one stack sample per slot in each 'frame' gather (≈ +0.5–1 KB minified per kernel, measured only if built) | the same plus the fit |
| evaluation | the output rows only (the trunk is shared): ≈ +2–4 % of the network's MACs | ≈ +4–8 % |

## 5. The oracle (2026-11-29) and the verdict

`scripts/k6/neural/dipole-oracle.mjs` asks how much of a frame's bias each model would remove if its moments were PERFECT.
For each pixel of the report scene's camera (k6-scenes.ts) a ray is delta-tracked through the FULL medium (the reference's
σ, his sun) to its first collision x; at x the single scattering is ratio-tracked and F, J, m₂ … m₄ are traced from 512
uniform directions, the exact E from 512 phase-sampled directions (E from the uniform paths agrees within 3 %, most scenes 1 %). The image is the sum over rays
of α × in-scattering, so each model's frame bias against the exact one is Σ (ss + model) / Σ (ss + E) − 1 over the volume
pixels, with the same single scattering and the same (perfect) F in every column. Scenes: his bunny thin (extinction 5) and
absorbing (100, albedo 0.5), WDAS (40), and procedural media of the trainer's kinds normalised as an asset (cumulus 40 and 5,
plume 40, wisps 20, blobs 100 at albedo 0.5), each with HG 0.8 and the dual-lobe (0.8, −0.3, 0.2) phase.

Frame bias (%; ±0.2–2 by subsets):

| scene | iso | model (K7.4c) | dipole | hg-L | P2-L | P4-L | iso+hg-L |
|---|---|---|---|---|---|---|---|
| bunny thin, HG | +202.6 | +33.3 | −43.2 | +3.2 | +60.2 | −13.2 | +16.5 |
| bunny absorbing, HG | +175.8 | +18.2 | −41.2 | +0.7 | +41.8 | −18.2 | +7.9 |
| blobs absorbing, HG | +174.5 | +34.5 | −34.9 | −3.1 | +20.5 | −10.1 | +2.9 |
| cumulus 5, HG | +131.1 | +25.9 | −60.4 | −15.4 | +25.2 | −32.5 | −2.2 |
| wisps 20, HG | +94.0 | +0.9 | −31.9 | −11.9 | +4.3 | −14.1 | +3.7 |
| WDAS, HG | +56.4 | −18.2 | −40.9 | −24.9 | −2.3 | −23.1 | −10.4 |
| cumulus 40, HG | +22.9 | −15.6 | −25.4 | −20.0 | +2.0 | −11.5 | −9.1 |
| plume 40, HG | +20.0 | −24.6 | −11.6 | −25.7 | −19.9 | −22.9 | −16.6 |
| bunny thin, dual-lobe | +16.1 | −5.6 | −14.6 | −6.8 | +10.4 | −0.3 | −0.7 |
| bunny absorbing, dual-lobe | +14.5 | −4.8 | −12.7 | −5.5 | +7.6 | −1.1 | +0.1 |
| blobs absorbing, dual-lobe | +15.6 | −3.0 | −12.8 | −6.5 | +2.9 | −1.2 | −0.4 |
| cumulus 5, dual-lobe | +2.5 | −13.5 | −21.1 | −15.9 | −0.3 | −10.2 | −10.6 |
| wisps 20, dual-lobe | +8.6 | −10.9 | −10.3 | −9.9 | +1.2 | −3.8 | −3.6 |
| WDAS, dual-lobe | −1.9 | −19.1 | −14.9 | −17.0 | −3.2 | −9.0 | −11.1 |
| cumulus 40, dual-lobe | −5.5 | −16.5 | −9.1 | −14.2 | +1.5 | −3.2 | −10.5 |
| plume 40, dual-lobe | −1.4 | −15.9 | −4.7 | −14.0 | −7.2 | −8.8 | −9.4 |
| **mean \|bias\| HG (8)** | 109.7 | 21.4 | 36.2 | 13.1 | 22.0 | 18.2 | **8.7** |
| **mean \|bias\| dual-lobe (8)** | 8.3 | 11.2 | 12.5 | 11.2 | **4.3** | 4.7 | 5.8 |

Reading it:

1. **The isotropic exit IS the HG overshoot.** With a perfect fluence, iso reads +203 % (thin) and +176 % (absorbing) on his
   HG bunny; the frame reads +194 / +168 % (K7.4). Nothing in the network's fluence is wrong there in kind; the angular
   model is.
2. **The issue's dipole (1 + 3 ḡ ĵ·ω) is the worst form**: a P1 radiance with ḡ 0.8 clamps to 0 over most back-lobe views,
   −35 … −60 % on every HG scene and −5 … −21 % on every dual-lobe one, worse than K7.4c's existing model on both classes
   (36.2 / 12.5 against 21.4 / 11.2). Rejected.
3. **One learned output (hg-L: the scattered radiance's mean cosine along the light, K7.4c's HG exit) gains only on thin and
   absorbing HG media**: 13.1 against the model's 21.4 on HG (thin bunny +33 → +3 %, absorbing +18 → +1 %), but nothing on
   dual-lobe media (11.2 = the model) and it moves EVERY albedo-1 thick medium 9–18 points darker than iso (WDAS dual-lobe
   −1.9 → −17.0 %, cumulus −5.5 → −14.2 %, plume −1.4 → −14.0 %; WDAS HG +56 → −25 %). A perfect μ is an upper bound for any
   μ-only model, the thickness-aware mean of K7.4c-a included: **a mean cosine alone cannot pass the K7.4c gate** ("WDAS HG and
   every dual-lobe group within 2 points of isotropic"). The radiance of a thick lit cloud is a forward beam plus diffuse light
   coming back from depth (moving toward the light); one moment mixes them.
4. **Two outputs (iso+hg-L: m₁ and m₂) are the only form better than iso on both classes** (HG 109.7 → 8.7, dual-lobe 8.3 →
   5.8), and P2-L is the best on dual-lobe (4.3) but bad on thin HG (+60 %). Yet even with perfect moments iso+hg-L darkens the
   thick dual-lobe clouds by 7–13 points (WDAS −1.9 → −11.1 %, cumulus 40 −5.5 → −10.5 %, plume −1.4 → −9.4 %, cumulus 5 +2.5 →
   −10.6 %): it also fails the K7.4c gate, and a network's moments will be worse than perfect.
5. On the dual-lobe phase (his v0.30 default, the K7.4 owner question) the isotropic exit with a perfect fluence is already
   within 8.3 % mean (−5.5 … +16 %): **the isotropy limit is an HG-phase problem**, which the phase default fixes without any
   network change (K7.4: dual-lobe 'frame' neural mean |bias| 13.1 % against HG 69.2 %).

**Verdict: no.** The single dipole or flux output the issue proposes gains nothing over the exit model we already have
except on thin and absorbing HG media, and regresses thick albedo-1 clouds by 9–18 points even when perfect; no
prototype, network or kernel change was built (step 3 of the brief was conditional on a clear gain). The shipped weights and
every default stay.

## 6. What could still pass, and the test that settles it

Only the two-moment form (§2 iso+hg-L) beats iso on both classes in the oracle, at +24 B per grey voxel (+50 %) and a second
and third network output. Its dual-lobe gain (8.3 → 5.8 %) comes from the thin and absorbing media and it loses 7–13 points
on every thick cloud, so it is worth building only if the owner keeps HG 0.8 as the default phase (K7.4, issue #1) and accepts
the thick-cloud regression for the HG fix. Settling test, CPU only, before any kernel work (K6.Nb2-d-a): train the two
moment heads on the frozen trunk (procedural media, §3 targets), rerun `dipole-oracle.mjs` with the network's moments at the
64³ grid voxel instead of the perfect ones, and build the kernel only if HG mean |bias| stays under the model's 21.4 % and no
dual-lobe scene moves more than 2 points from iso.
