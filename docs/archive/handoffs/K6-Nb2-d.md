# K6.Nb2-d: a phase-weighted (dipole) 'neural' multiple-scattering term: design note and oracle (issue #15)

Branch `worktree-agent-af22272a11615d3be`, from main `93dc57c`. Research only: no renderer, kernel, network or default
changed. No timings (D38 (4)); CPU only (no GPU, so no GPU lock was taken). The machine ran at load 8–200 from other sessions.

**Verdict: the oracle says no.** The design the issue names (a second 'neural' output, the flux along the light, and a
1 + 3 ḡ ĵ·ω weight in the gather) is worse than the exit model K7.4c already has; a learned mean cosine in K7.4c's HG form
helps only thin and absorbing HG media and, even when perfect, darkens every thick albedo-1 cloud by 9–18 points. Step 3 of the
brief (prototype, training, report A/B) was conditional on a clear gain and was not started. One variant (two moments along
the light) beats the isotropic exit on both phase classes in the oracle; it is an owner question with a CPU settling test
(K6.Nb2-d-a).

> **Correction (K6.Nb2-b-a, 2026-11-29, [handoff](./K6-Nb2-b-a.md) §3).** The two WDAS rows below traced a scrambled medium:
> the oracle transposed `vdbResampleDense`'s lattice (x fastest) as if it were x-major. Fixed in
> `scripts/k6/neural/oracle-assets.mjs`; on the real cloud the oracle's single-scattering share equals the report
> reference's (12.7 %). Corrected rows (iso | model | dipole | hg-L | P2-L | P4-L | iso+hg-L): WDAS HG +24.7 | −17.0 | −14.0 |
> −14.9 | +4.9 | −8.4 | −4.0; WDAS dual-lobe −2.9 | −14.3 | −4.3 | −10.7 | +2.9 | −1.5 | −7.3. Means of the 8 + 8 scenes: HG
> 105.7 | 21.3 | 32.8 | 11.9 | 22.4 | 16.4 | 7.9; dual-lobe 8.4 | 10.6 | 11.2 | 10.4 | 4.3 | 3.8 | 5.3. No conclusion below
> changes (the dipole is still worse than the model, a mean cosine alone still darkens WDAS dual-lobe by 8 points, two
> moments still win on HG); every "WDAS" number in this file and in the design note is superseded by these.

## 1. The design note

[docs/dev/design/K6-Nb2-d-dipole-neural.md](../../dev/design/K6-Nb2-d-dipole-neural.md): the estimators (§2: the issue's P1
dipole, truncated Legendre series about the light, K7.4c's HG lobe with a learned mean cosine, an isotropic + HG-lobe fit to two
moments), the trainer target (§3: the moments come from the trainer's existing paths, m_n = 4π mean(R P_n(d·l)); train them as
fractions of F on (m̂ F_t − m_t), not on ratios of noisy targets), the network (new output rows on the frozen trunk keep the
shipped fluence byte for byte), the kernel, stack, gather, twin and probe changes, the cost (§4: +16 B / +24 B per grey grid
voxel for one / two outputs, +33 / +66 weights), the oracle (§5) and the settling test (§6).

## 2. The oracle

`scripts/k6/neural/dipole-oracle.mjs` (new, ours, research): the report scene's camera (k6-scenes.ts: direction
(0.9, 0.35, 1.1), 0.8 diagonals, fov 60°, 16:9) and his sun over the reference's medium (σ = extinction × density / mean
non-zero / the box's largest side; density trilinear in the texels, edge-clamped, 0 outside the box; majorant cells of 8³
texels). Each pixel ray is delta-tracked through the FULL medium to its first collision x (pdf T σ_t: the image is the sum of
α × in-scattering at x). At x: the single scattering (4 ratio-tracked transmittances), F, the flux vector J and the Legendre
moments m₂ … m₄ about the light's travel from `paths` uniform directions, and the exact MS in-scattering E from `paths`
directions sampled from the phase about the view (weight 1). Every model gets the same single scattering and the same F, so a
column differs from iso only by its angular model; a frame bias is Σ (ss + model) / Σ (ss + E) − 1. Records (17 floats per
sample) go to `--out`; `scripts/k6/neural/dipole-oracle-table.mjs <dir> <paths>` re-reads them and adds the two-moment fit.

Checks: E from the uniform paths (the `check` column) agrees with the phase-sampled E within 3 % (most scenes ±1 %); error
bars from 8 interleaved subsets are ±0.2–2 points; iso with a perfect fluence reproduces the report's HG bunny overshoot
(+202.6 / +175.8 % against K7.4's frame +194.3 / +167.9 %), so the oracle sees the frame's failure.

Scenes (16): his bunny thin (extinction 5, albedo 1) and absorbing (100, 0.5) [his asset, evaluation only], WDAS (40, the
quarter Fp8 grid as the reference reads it), and procedural media of the trainer's `media.mjs` kinds sampled at 128³ and
normalised as an asset: cumulus seed 3 at extinction 40 and 5, plume seed 5 at 40, wisps seed 2 at 20, blobs seed 7 at 100 and
albedo 0.5; each with HG 0.8 and the dual-lobe (0.8, −0.3, 0.2) phase. 512 paths each way per collision; bunnies 320 × 180
rays, WDAS and procedural 160 × 90 (1000–8400 collisions per scene).

### Frame bias (%, perfect moments)

| scene | iso | model (K7.4c 'hg') | dipole (the issue) | hg-L (one output) | P2-L | P4-L | iso+hg-L (two outputs) |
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

The MS term's own bias (without single scattering) is in the logs; it has the same signs, larger (MS carries 41–96 % of these
images).

### Convergence in the path count

The per-collision ratios (μ = m₁ / F, κ = m₂ / m₁) are noisy, and the HG-lobe forms are convex in them (Jensen): a model that
divides moments reads too bright at few paths. Thin bunny HG, frame bias at 128 / 512 / 2048 paths: hg-L +3.9 / +3.2 / +1.9,
iso+hg-L +24.2 / +16.5 / +11.6, the model +41.1 / +33.3 / +31.5, the dipole −35.6 / −43.2 / −48.7; dual-lobe thin bunny and
the dual-lobe cumulus 40 move ≤ 1.9 points (cumulus at 128 / 512 / 2048: iso −6.8 / −5.5 / −6.6, hg-L −16.1 / −14.2 / −14.8,
iso+hg-L −12.1 / −10.5 / −11.3). The 512-path table therefore
slightly flatters the dipole and slightly penalises the two-moment fit on thin HG media; no ranking changes.

### Reading it

1. **The isotropic exit is the HG overshoot**, not the network's fluence (iso with a perfect F: +203 / +176 %).
2. **The issue's dipole is rejected**: a P1 radiance with ḡ 0.8 clamps to 0 over most back-lobe views (36.2 / 12.5 mean, worse
   than the model's 21.4 / 11.2 on both classes).
3. **A learned mean cosine (one output) is not worth a network change**: 13.1 against the model's 21.4 on HG, equal on
   dual-lobe (11.2), and 9–18 points darker than iso on every thick albedo-1 cloud even when perfect (WDAS dual-lobe −1.9 →
   −17.0 %). Since the perfect μ bounds any μ-only model, **K7.4c-a's thickness-aware mean cannot pass the K7.4c gate either**
   (WDAS and every dual-lobe group within 2 points of iso): useful for issue #17.
4. **Two moments (iso + an HG lobe fitted to m₁, m₂)** are the only form better than iso on both classes (8.7 / 5.8), but still
   darken the thick dual-lobe clouds by 7–13 points with perfect moments.
5. **Dual-lobe needs no angular fix**: iso with a perfect fluence is 8.3 % mean there. The HG isotropy limit is fixed more
   cheaply by the phase default (K7.4, issue #1).

## 3. Owner question (K6.Nb2-d-a, for #31 question 4)

**Build the two-moment exit?** Suggestion: **no, settle the phase default first** (K7.4 / issue #1). If HG 0.8 stays the
default and the HG thin / absorbing overshoot must go, run the CPU settling test before any kernel work.
- Pros: the only angular model in the oracle that beats the isotropic exit on both phase classes (HG 109.7 → 8.7 %, dual-lobe
  8.3 → 5.8 % mean |bias| with perfect moments); new output rows on the frozen trunk keep today's fluence byte for byte.
- Cons: thick dual-lobe clouds get 7–13 points darker even with perfect moments (WDAS −1.9 → −11.1 %, and the frame's WDAS
  'neural' row is already −31.6 %); +24 B per grey grid voxel (+50 %), +72 B spectral; two more MLP outputs in four kernels
  (grey / spectral × generic / packed), new stack targets and twins; a network's moments are worse than perfect.
- Test that settles it (CPU only): train the m₁, m₂ heads on the frozen trunk with the §3 targets (procedural media, D35 (2)),
  rerun `dipole-oracle.mjs` with the network's moments at the 64³ grid voxel instead of the traced ones; build the kernel only
  if HG mean |bias| stays under the model's 21.4 % and no dual-lobe scene moves more than 2 points from iso.

## 4. Files

| piece | where |
|---|---|
| design note | `docs/dev/design/K6-Nb2-d-dipole-neural.md` (new) |
| oracle | `scripts/k6/neural/dipole-oracle.mjs`, `scripts/k6/neural/dipole-oracle-table.mjs` (new; read `packages/vdb/dist`, so `pnpm build` first) |
| docs | TASKS K6.Nb2-d ✅ and K6.Nb2-d-a (owner, issue TODO); PHASES K6 status; DIVERGES V229 (the oracle's evidence on a learned mean; no new row: nothing departs from a source); CLAUDE.md Traps (2) |

No CHANGELOG entry (no library change), no api-surface or size snapshot change, no THIRD_PARTY change (no port).

## 5. Gates

| gate | result |
|---|---|
| `pnpm typecheck` | 0 |
| `pnpm docs:check` | 54 blocks match |
| `pnpm wgsl:size` | 464 variants match (nothing moved) |
| `pnpm test` | 122 / 129 files, 2867 passed, 26 failed, 28 skipped at load ~200 (other sessions); rerun of the 7 files with `--testTimeout 120000`: 5 pass, the 11 left are `points-hostile` hard-coded time budgets (206–587 ms against 200 / 400) and `compute`'s own 30 s timeout (both load-bound Traps). No source under `packages/vdb/src` changed |

No e2e: no source under `packages/vdb/src` or `examples/src` changed.

## 6. Reproduce

```
pnpm install --frozen-lockfile --ignore-scripts && pnpm build
O=<scratch>/run2
node scripts/k6/neural/dipole-oracle.mjs --scenes=bunny-thin-hg,bunny-thin,bunny-absorbing-hg,bunny-absorbing --size=320x180 --paths=512 --workers=14 --out=$O
node --max-old-space-size=16000 scripts/k6/neural/dipole-oracle.mjs --scenes=wdas-hg,wdas --size=160x90 --paths=512 --workers=14 --out=$O
node scripts/k6/neural/dipole-oracle.mjs --scenes=proc-cumulus-3-40-hg,proc-cumulus-3-40,proc-plume-5-40-hg,proc-plume-5-40,proc-cumulus-3-5-hg,proc-cumulus-3-5,proc-blobs-7-100-a0.5-hg,proc-blobs-7-100-a0.5,proc-wisps-2-20-hg,proc-wisps-2-20 --size=160x90 --paths=512 --workers=14 --out=$O
node scripts/k6/neural/dipole-oracle-table.mjs $O 512
# convergence: the same with --paths=128 --seed=2 and --paths=2048 --seed=3 on bunny-thin-hg,bunny-thin,proc-cumulus-3-40
```

Logs, records and tables: `/private/tmp/claude-502/-Users-dex-Developer-WebVDB/4b7267dd-5f7e-441d-93ef-9cafe6e20d24/scratchpad/K6.Nb2-d/`
(`run2/`, `run2-*.log`, `run2-table.md`; the earlier `oracle*/` runs predate the moment columns). Not committed.

## 7. What is left

- K6.Nb2-d-a (owner): the two-moment exit and its CPU settling test (§3).
- For K7.4c-a (issue #17): the oracle's perfect-μ column bounds any mean-only exit; a thickness-aware μ cannot beat it.
