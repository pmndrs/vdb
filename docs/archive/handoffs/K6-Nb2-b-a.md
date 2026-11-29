# K6.Nb2-b-a: #49's settling test (the 'neural' decomposition on the other gate groups) and the decision brief

Branch `worktree-agent-aed0950cb874ded62`, from main `a87981c`. Research only: no library source, kernel, network, default or
DECISIONS row changed; no issue commented on or closed. No timings (D38 (4)). His bunny, the WDAS cloud and openvdb.org's
smoke are used for EVALUATION ONLY: nothing was trained on them and nothing derived from them is committed beyond the
numbers here (D35 (2)). GPU work (seven stack dumps and a warm-up) ran on installed Chrome headless, adapter
"apple metal-3", from a frozen copy with its own Vite on port 5633, under the GPU lock (3.5 minutes, 22:26:57–22:30:33).
CPU work at 5–10 workers per job; the machine ran at load 25–295 from other sessions.

**Verdict: #49's criterion does not hold.** The network term stays within ±3 points only on the group K6.Nb2-b already
measured (the absorbing dual-lobe bunny). On the thin bunny, smoke and WDAS it is −5.6 to −31.7 points. The owner brief
built on this is [docs/dev/research/notes/phase-neural-decisions.md](../../dev/research/notes/phase-neural-decisions.md).
Task 3 of the brief (the prepared dual-lobe default flip) was conditional on the criterion holding and was not started (§6).

## 1. Method

K6.Nb2-b's three steps (its handoff §1), on more scenes. `scripts/k6/neural/bunny-decompose.mjs` now takes any sun-only
report scene of the new `scripts/k6/neural/oracle-assets.mjs` (the scene and medium definitions, shared with
`dipole-oracle.mjs`): his bunny thin / absorbing, WDAS, smoke, each with an `-hg` twin. New options of `targets`: `--fast`
(no centre-point target, a side column), `--tseed` (the targets' random stream), `--tag` (a second targets file of one dump).

| scene | oracle (seed 1) | dump | voxels read | paths per full-medium target | grid-medium target |
|---|---|---|---|---|---|
| thin bunny, dual-lobe and HG | 320 × 180 rays, 4549 collisions, 512 paths | side 64, voxel 1 | 10 856 | 512 | 256 |
| smoke, dual-lobe | 160 × 90, 1743, 512 | 64, voxels 1 × 2 × 1 | 10 082 | 512 | 256 |
| WDAS, dual-lobe, side 64 | 160 × 90, 1794, 512 | 64, voxels 8 × 8 × 16 | 4541 | 512 | 256 |
| WDAS, dual-lobe, side 80 (`shadowResMax=256`) | the same records | 80, voxels 8 × 4 × 8 | 8765 | 256 | 256 |
| WDAS, HG, sides 64 and 80 | 160 × 90, 1794, 512 | as above | 4541 / 8765 | 256 | 256 |

Every dump has one cascade. The thin bunny and the smoke keep side 64 with `shadowResMax=256` (the K6.Nb2 report run shows
grid 64 for them), so they have no second side. No sun-only smoke scene with HG exists in the report set
(`smoke-hemi-hg` has a hemisphere light the oracle does not trace): not run.

The report frames are K6.Nb2's (`scratchpad/K6.Nb2/reports/ship64.json`, `shipAdapt.json`: the shipped network, AO on,
Metal); nothing was re-rendered for them.

Checks:
- The oracle's single-scattering share against the report's "reference single scattering" row: thin bunny 47.3 / 47.3 %,
  thin HG 34.0 / 33.9 %, smoke 16.8 / 17.0 %, WDAS 12.7 / 12.7 %, WDAS HG 3.7 / 3.7 %.
- The CPU network on the dumped inputs equals the kernel's stack within 0.04–0.14 % (scattered) and 0.03 % (direct),
  read-weighted, on all seven dumps.
- Each column's error from 8 interleaved subsets: ±0.3–0.8 points dual-lobe, ±0.9–2.2 HG.
- Each table sums to the report frame by construction (the residual row closes it).

## 2. The decomposition (frame bias, points)

| term | thin bunny DL | thin bunny HG | smoke DL | WDAS DL, 64 | WDAS DL, 80 | WDAS HG, 64 | WDAS HG, 80 |
|---|---|---|---|---|---|---|---|
| **exit**: isotropic exit, perfect fluence (oracle iso) | **+16.1** | **+202.6** | **+2.9** | **−2.9** | **−2.9** | **+24.7** | **+24.7** |
| grid: the fluence held per stack voxel, the gather's lookup | +0.4 | −1.8 | −0.3 | +0.7 | +0.7 | +3.5 | +1.5 |
| network: the grid medium in its target (scene phase) | −1.4 | −3.6 | +0.4 | −12.8 | −2.8 | −23.5 | −4.9 |
| network: the training phase (HG 0.8) | −5.3 | +0.6 ¹ | −8.3 | −14.8 | −14.8 | −0.8 ¹ | +0.1 ¹ |
| network: its fit (the kernel vs its own target) | −2.8 | −11.8 | +2.3 | −4.1 | −3.9 | −6.9 | −6.7 |
| **network fluence error** (the three above) | **−9.4** | **−14.8** | **−5.6** | **−31.7** | **−21.6** | **−31.1** | **−11.5** |
| grid: the stack's direct for the exact single scattering | +0.5 | +0.4 | −0.6 | +2.6 | +0.0 | +0.8 | +0.0 |
| **grid total** | **+0.9** | **−1.4** | **−0.9** | **+3.3** | **+0.7** | **+4.3** | **+1.5** |
| **residual** (gather) | **+1.6** | **+7.9** | **+1.6** | **−0.3** | **+0.2** | **−1.2** | **−0.1** |
| **the report's frame ('neural', AO on)** | **+9.1** | **+194.3** | **−2.0** | **−31.6** | **−23.5** | **−3.4** | **+14.7** |

¹ The scene phase is the training phase: noise between two random streams.

K6.Nb2-b's absorbing bunny for comparison (dual-lobe 64 / 96, HG 64 / 96): exit +14.5 / +14.5 / +175.8 / +175.8, network
+1.1 / +2.1 / +12.3 / +22.4, grid −22.5 / −7.9 / −33.2 / −12.2, residual +1.7 / +2.8 / +12.9 / +20.3, frame −5.3 / +11.6 /
+167.9 / +206.3.

**The criterion (network term within ±3 points everywhere): fails on 7 of 7 new columns.** It holds only on the absorbing
dual-lobe bunny.

Second path counts (the network term is linear in the targets, so noise does not bias it; another oracle seed and another
target stream each time):

| scene | 128 paths (oracle seed 2) | 512 (seed 1) | 2048 (seed 3) |
|---|---|---|---|
| thin bunny DL: exit / network | +16.9 / −8.2 | +16.1 / −9.4 | +16.8 / −8.8 |
| thin bunny HG: exit / network | +201.0 / −16.6 | +202.6 / −14.8 | +205.4 / −15.1 |

Reading it:

1. **Frame rows near zero are cancellations.** Smoke −2.0 % is the exit's +2.9 and the network's −5.6. WDAS HG −3.4 % at 64
   is the exit's +24.7 and the network's −31.1; at side 80 the frame is +14.7 %. The thin dual-lobe bunny's +9.1 % is +16.1
   and −9.4.
2. **The training phase is the largest network piece on dual-lobe scenes**: −5.3 (thin bunny), −8.3 (smoke), −14.8 (WDAS).
   The shipped network predicts the HG 0.8 fluence, which is 8–17 % below the dual-lobe one at the voxels these frames read
   (per voxel, read-weighted: thin bunny −8.0 %, smoke −8.5 %, WDAS −17.4 %). K6.Nb2's dual-lobe networks gained 10–11
   points on WDAS: this term.
3. **WDAS's −31.6 % is all network**, and a third of it is the 64-side grid: the trainer's own target in the dumped grid
   medium (voxels 8 × 8 × 16 world units over a cloud of 0.83-unit voxels) is 15 % below the full medium's (21.5 % at the
   lit face). At side 80 that term is −2.8 points. The same term hides the HG exit at 64 (−23.5).
4. **The fit** (the kernel against the trainer's own target at the read voxels) is −4 to −7 points on WDAS, −2.8 / −11.8 on
   the thin bunny, +2.3 on smoke: per voxel −4.4 … −7.1 % everywhere but smoke (+2.9 %).
5. **What a perfect-fluence network would render** (frame − network term): thin bunny +18.5, smoke +3.6, WDAS +0.1 (64) /
   −1.9 (80), absorbing bunny −6.4 (64) / +9.5 (96). Mean |bias| of the four dual-lobe scenes at 64: 12.0 % shipped, 7.2 %
   perfect. The frame gate still rewards the right network, because WDAS outweighs the thin bunny.
6. **K6.Nb2's smoke loss is smaller than it looked.** Its dual-lobe networks render smoke at +10 … +12 %. Against the
   perfect-fluence frame (+3.6 %) that is an overshoot of about 8 points, not 13.

Per voxel (the kernel's total − direct against the full-medium cell target, read-weighted, all voxels): thin bunny DL
−13.6 %, thin HG −5.5 %, smoke −6.6 %, WDAS DL −37.3 % (64) / −25.4 % (80), WDAS HG −25.0 % / −9.3 %. The class tables (by
direct depth) are in the logs.

## 3. Found on the way: K6.Nb2-d's WDAS oracle rows traced a scrambled medium

`dipole-oracle.mjs` copied `vdbResampleDense`'s lattice with a transposition (`dense[(x·ny + y)·nz + z]`), but that
lattice is x fastest already. The medium was a shuffle of the WDAS voxels: 3644 collisions on 14 400 rays where the
reference has 2038 covered pixels, and a single-scattering share of 20.6 % against the report reference's 12.7 %. Fixed in
`oracle-assets.mjs` (1794 collisions, 12.7 %). The bunny and the procedural media never took that path.

Corrected K6.Nb2-d rows (frame bias %, perfect moments, 512 paths, seed 1), with smoke added:

| scene | iso | model (K7.4c 'hg') | dipole | hg-L | P2-L | P4-L | iso+hg-L |
|---|---|---|---|---|---|---|---|
| WDAS, HG (was +56.4 / −18.2 / −40.9 / −24.9 / −2.3 / −23.1 / −10.4) | +24.7 | −17.0 | −14.0 | −14.9 | +4.9 | −8.4 | −4.0 |
| WDAS, dual-lobe (was −1.9 / −19.1 / −14.9 / −17.0 / −3.2 / −9.0 / −11.1) | −2.9 | −14.3 | −4.3 | −10.7 | +2.9 | −1.5 | −7.3 |
| smoke, HG (new) | +40.4 | −19.3 | −15.9 | −15.3 | +5.4 | −4.2 | −1.0 |
| smoke, dual-lobe (new) | +2.9 | −14.0 | −5.2 | −9.5 | +3.2 | −0.0 | −4.0 |
| mean \|bias\| HG, K6.Nb2-d's 8 (was 109.7 / 21.4 / 36.2 / 13.1 / 22.0 / 18.2 / 8.7) | 105.7 | 21.3 | 32.8 | 11.9 | 22.4 | 16.4 | 7.9 |
| mean \|bias\| dual-lobe, 8 (was 8.3 / 11.2 / 12.5 / 11.2 / 4.3 / 4.7 / 5.8) | 8.4 | 10.6 | 11.2 | 10.4 | 4.3 | 3.8 | 5.3 |

No conclusion of K6.Nb2-d changes: the dipole is still worse than K7.4c's model, a perfect mean cosine still darkens WDAS
dual-lobe (−2.9 → −10.7), two moments still win on HG. A correction note is in that handoff and in the design note.

## 4. What it means for the open questions

The brief has the per-issue table. In short:

- **#49: no as worded.** A gate against the perfect-fluence baseline was meant to stop retrains chasing an exit error. That
  describes one group. Elsewhere the network carries 5.6–31.7 points. Suggestion: keep every group in the mean |bias| gate
  and report the network term beside it.
- **#16 should not wait on #49.** It has a target: the training phase (5–15 points on dual-lobe scenes) with smoke aimed at
  +3.6 %, not at the shipped −2.0 %.
- **#1 gets stronger.** K7.4's one argument for HG (WDAS −3.4 %) is the cancellation of point 1.
- **#32 gets weaker.** Of WDAS's 31.7 network points, 14.8 are the phase and 10 go with the grid side.
- **#45, #28, #46: unchanged** (the corrected oracle rows move no ranking).

## 5. Files

| piece | where |
|---|---|
| scenes and media | `scripts/k6/neural/oracle-assets.mjs` (new: `sceneDef`, `loadAsset`; the smoke asset; the lattice fix) |
| decomposition | `scripts/k6/neural/bunny-decompose.mjs` (any `oracle-assets` scene; `--fast`, `--tseed`, `--tag`) |
| oracle | `scripts/k6/neural/dipole-oracle.mjs` (imports the scenes and media; `smoke`, `smoke-hg`) |
| brief | `docs/dev/research/notes/phase-neural-decisions.md` (new), `docs/dev/research/INDEX.md` |
| docs | TASKS K6.Nb2-b-a (result; still ⬜, the owner's call) and K6.Nb2-d (correction); correction notes in `K6-Nb2-d.md` and `docs/dev/design/K6-Nb2-d-dipole-neural.md`; CLAUDE.md Traps (4) |

No DIVERGES row (nothing departs from a source), no CHANGELOG entry (no library change), no api-surface, size or
THIRD_PARTY change. Artifacts (git-ignored, derived from the assets: never committed):
`artifacts/k6-neural/decompose/*-{dump,targets}.json`.

## 6. Not done

- **Task 3 (the prepared dual-lobe default flip): not started**, as briefed (the criterion failed). What it would be, from
  reading the code, not from a run: the default in `packages/vdb/src/core/frame/settings.ts` (`phase: "henyey-greenstein"`,
  and its JSDoc), `VDBFrameVolume`'s `resolvedPhase` initial value in `three/frame/volume.ts`, two expectations in
  `packages/vdb/test/three/frame.test.ts`, the phase lines of `docs/site/three/frame-renderer.mdx` and
  `docs/snippets/three/frame-scattering.ts`, a CHANGELOG "Changed" line, DIVERGES V67, a DECISIONS row. The harnesses
  `k3-frame`, `k6-scene`, `k3-sparse`, `k3-timing` and gallery demos 10–12, 15–17 set dual-lobe themselves; `k3-frame-shadows`
  and `k6-occluders` set no phase, so their `e2e/k6-frames.spec.ts` frames would move. The before / after count was not
  rendered. That is a default, docs and re-baselined expectations: no more than the brief allowed.
- No smoke HG column (no such report group).
- The absorbing bunny was not re-run (K6.Nb2-b's numbers; its loader did not change).
- `pnpm test` in full was not run: no file under `packages/vdb/src`, `packages/vdb/test` or `examples/src` changed.
  `pnpm typecheck`, `pnpm docs:check` and the two test files nearest the scripts ran (§7).

## 7. Gates

| gate | result |
|---|---|
| `pnpm typecheck` | 0 |
| `pnpm docs:check` | 55 blocks match |
| `npx vitest run packages/vdb/test/tools/frame-neural-train.test.ts packages/vdb/test/third-party.test.ts` | 2 files, 8 tests passed (the trainer's static guard does not list `oracle-assets.mjs`: it is not a training source) |
| regression of the oracle refactor | thin bunny iso +16.1 / +202.6 %, as K6.Nb2-d to the digit (same seed) |

## 8. Reproduce

```
pnpm install --frozen-lockfile --ignore-scripts && pnpm build
O=<scratch>/oracle
node scripts/k6/neural/dipole-oracle.mjs --scenes=bunny-thin,bunny-thin-hg --size=320x180 --paths=512 --workers=10 --seed=1 --positions --out=$O
node --max-old-space-size=16000 scripts/k6/neural/dipole-oracle.mjs --scenes=smoke,wdas,wdas-hg,smoke-hg --size=160x90 --paths=512 --workers=10 --seed=1 --positions --out=$O
# frozen copy, GPU lock (mkdir <lead scratchpad>/gpu-lock), a Vite of its own (examples: npx vite --port 5633 --strictPort):
node scripts/k6/neural/bunny-decompose.mjs dump --base=http://127.0.0.1:5633 --scene=wdas --label=wdas-64
node scripts/k6/neural/bunny-decompose.mjs dump --base=… --scene=wdas --label=wdas-a256 --query=shadowResMax=256
#   (bunny-thin, bunny-thin-hg, smoke at 64; wdas-hg at 64 and a256); copy artifacts/k6-neural/decompose/*-dump.json here
node --max-old-space-size=12000 scripts/k6/neural/bunny-decompose.mjs targets --label=wdas-64 --oracle=$O --seed=1 --paths=512 --workers=8 --fast
node scripts/k6/neural/bunny-decompose.mjs gridtargets --label=wdas-64 --paths=256 --workers=8
node scripts/k6/neural/bunny-decompose.mjs table --label=wdas-64 --frame=-31.6
# a second path count: another oracle seed and --opaths=<n> --paths=<n> --tseed=<m> --tag=-p<n>, then table --tag=-p<n>
node scripts/k6/neural/dipole-oracle-table.mjs $O 512     # the exit-model rows of §3
```

Logs and tables:
`/private/tmp/claude-502/-Users-dex-Developer-WebVDB/f8c13182-e7da-4158-a711-13cf87e1f2f1/scratchpad/K6.Nb2-b-a/`
(`table-*.md`, `oracle/`, `oracle-conv/`, `oracle16-table.md`, `gpu.sh`, `chain*.sh`; `scrambled/` holds the discarded
first WDAS and smoke oracle runs). Not committed.

## 9. What is left

- The owner's answers (the brief, §3).
- If #1 is yes: the flip (T2), then #16 (T3) judged by the network term and the frame gate.
- A decomposition per candidate network costs a dump and a `targets` pass per scene (the targets file holds the dump's
  stack values); splitting the two would make the targets reusable across networks.
