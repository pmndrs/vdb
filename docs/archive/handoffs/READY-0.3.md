# Readiness pass before 0.3.0 (2026-12-08)

Agent run (Opus), one hour cap, SwiftShader only (no GPU timing: another agent held the GPU). Tree: `main` at `3f76834`
(74 commits since `v0.2.0` = `a270546`). Published: 0.2.0 on 2026-11-30; `packages/vdb/package.json` still says 0.2.0.

## Results

| Check | Result |
|---|---|
| CHANGELOG audit | Done: see below. Four sections added to `[Unreleased]`; D45 and D49 were already in. |
| Public API vs 0.2.0 | `packages/vdb/test/api-surface/*.txt` are byte-identical to `v0.2.0`: no export added or removed. One type member is new: `VDBModuleHelper` `'leafAddress'`. |
| README / package README / docs/site | Every `vdb*` / `VDB*` / `wvdb*` / `nvdb*` name matches the export lists, a WGSL function or an error code (script in the scratchpad); `pnpm docs:check` green (68 code blocks match their samples, snippets compile). Relative links: 0 broken over 61 tracked `.md`/`.mdx` outside `docs/archive` (one hit is a draft row inside a design doc, valid once pasted). |
| Examples list | `examples/index.html` has 18 demo cards plus 2 starters; matches `examples/src/demos` and `e2e/examples-site.spec.ts`. Stale counts fixed ("sixteen" in the docs introduction, "all 16 demos" in RELEASING). |
| Starters | Both pass against the published `@pmndrs/vdb` 0.2.0: `vite-three` (`npm install`, `tsc --noEmit`, `vite build`) and `r3f` (same). Pins untouched. |
| `pnpm typecheck` | Pass. |
| `pnpm build` | Pass. |
| `pnpm test` | 3588 passed, 39 skipped, 0 failed (153 files passed, 1 skipped), 70 s at load ~6 with the git-ignored fixtures linked. No timeout reruns needed. |
| `pnpm docs:check`, `wgsl:size`, `pack:dry`, `verify:packed-subpaths` | Pass (the release gate's other steps). |
| `pnpm examples:build` | Pass: 338 files, 321.4 MB (324.8 MB site); `gallery-car` skipped (`car.glb` pending). |
| `pnpm examples:smoke` | Pass: 29 of 29 specs. |
| `pnpm lint` | No such script (no ESLint in the repo; D20's boundary test is the check). |

## CHANGELOG audit

Sources read: the api-surface diff (empty), `git diff v0.2.0 -- packages/vdb/src`, `vdbFrameDefaultInternalSettings()` against
0.2.0's, DECISIONS D44 to D50, the TASKS rows marked done since 2026-11-30.

Already in `[Unreleased]` (Breaking): `diffusionBeam` default on (D45) and the stochastic density filter with `temporal`
on (D49).

Added by this pass:

- **Added:** the `'leafAddress'` module helper (the only public name).
- **Changed:** frame kernels about 3 % larger (`size-snapshot.json`).
- **Fixed:** #78 (K6.S2a, V480): the lost first history write on Metal.
- **Internal:** partial grids (#23, K4.22a-c1 to c9), brick admission / `brickConstant`, `pyramidBand` (placeholder; #80's
  entry belongs to that task).
- **Documentation:** starters, demo 18's environment lighting and skies, asset packs.

Not user-visible and left out: D44 (process), D46 and D50 (no default changed), D47/D48 (cache stays off), timing
harnesses, CI sharding, the native-parity schedule, the pathtracer's move to npm (P1.11).

Defaults compared with 0.2.0: only `densityFilter` (`'trilinear'` → `'auto'`) and `diffusionBeam` (new, true) moved; both
are in the Breaking section. `brickCache`, `brickConstant`, `pyramidBand`, `spectral`, `reader`, `hdda` keep their 0.2.0
defaults (D46, D48, D50).

## What is left

Blockers: none found.

Before tagging (owner or a follow-up agent):

1. #80 (`pyramidBand`) is still open: write its CHANGELOG entry (replace the HTML comment under Internal) once decided.
   The base-vs-narrow WDAS result recommends keeping `'base'`.
2. After the release, bump the starters' `@pmndrs/vdb` pin (`starters/*/package.json`, READMEs say "0.2.0") to 0.3.0
   once it is on npm; they must keep building against the PUBLISHED package, so do it after the publish, not in the
   release commit.

Nice to have:

- A "Migrating from 0.2 to 0.3" page is not needed (no API break), but the two Breaking entries would read better beside
  the 0.2 migration page; the short table in the 0.2.0 section is the model.
- `packages/vdb/README.md` headings say "(0.2.0)" for the froxel renderer and majorants: true, leave.
- Hosted-site items still open from RELEASING §3, §4, §7: logo/icon, the `pmndrs/docs` `libs.ts` PR, the announcement,
  `car.glb`, bandwidth. None blocks a package release.

## Board (`gh issue list --repo pmndrs/vdb --state open`: 15 open)

No issue whose rows are all done is still open, with two to look at:

- **#25** (K7.4b-a): K7.4b-a and K7.4b-a1 are done (D45), but K7.4b-a2 ('multi-scale' beam) and K7.4b-a3 (beam
  strength) are still open under it. Keep open, or close and split the two follow-ups into their own issue.
- **#7** (quiet-machine timing pass): the pass is done (D46, TIMING-2026-12) and its spawned issues are #78 (fixed, closed)
  and #79; the rows still open under it are K6.T (paused) and P1.5a. The owner decides whether the umbrella can close.
- **#42** has EX1f-d done (its numbers moved there); P1.10 is the open row.
- **#33**: K7.12a done, K7.13a (file the NanoVDB v14 bugs on OpenVDB) is the owner's open row.
- Every open TASKS row has an issue link (checked: no open row without one).

## 0.3.0 release checklist

The package is released by `.github/workflows/release.yml` (RELEASING.md "Later releases"), not by hand. The owner runs:

1. **Wait for the open work you want in 0.3.0** (#80 decision; anything on the board above). Everything else on `main`
   is ready.
2. **Pages assets are live.** `examples-assets-v3` is released (done 2026-12-08, EX1f-d). The first 0.3.0 commit needs no
   new pack unless a demo gained a fixture: `node scripts/examples-assets.mjs --check` (fixtures present) prints "nothing
   to pack" when every group matches its pin.
3. **CHANGELOG:** in `packages/vdb/CHANGELOG.md` rename `## [Unreleased]` to `## [0.3.0] - <YYYY-MM-DD>`, add a fresh empty
   `## [Unreleased]` above it, and write the one-paragraph summary under the heading like 0.2.0's (what the release is:
   the two Breaking defaults, the Metal fix, the internal partial-grid streaming).
4. **Version:** `cd packages/vdb && npm version 0.3.0 --no-git-tag-version && cd ../..`, then commit:
   `git commit -am "chore(release): 0.3.0"`.
5. **Gate locally (optional; the workflow repeats it):** `pnpm install --frozen-lockfile && pnpm typecheck && pnpm docs:check
   && WEBVDB_REQUIRE_FIXTURES=1 pnpm test && pnpm build && pnpm wgsl:size && pnpm pack:dry && pnpm verify:packed-subpaths`
   (needs `pnpm fixtures:bake && pnpm fixtures:vdb-samples`). This pass ran every step except the fixture-required mode.
6. **Push:** `git push` (main tracks the `pmndrs` remote), wait for CI green on that commit (e2e shards, Pages deploy).
7. **Release:** GitHub, Actions, Release, Run workflow from `main`, `version` empty (reads `package.json`). It checks the
   tag and npm are free, runs the gate, publishes with provenance over OIDC and pushes `v0.3.0`.
8. **Afterwards:** bump the starters' pins (`@pmndrs/vdb` 0.2.0 → 0.3.0 in `starters/*/package.json` and READMEs), and
   check one with `npm install && npx tsc --noEmit && npx vite build` in a scratch copy. Check
   `npm view @pmndrs/vdb version` and the docs site (Pages deploys on the push in step 6). Pathtracer: P1.11 consumes the
   npm package; bump it there when ready (outward: the owner's call).
9. **Announce:** pmndrs Discord (RELEASING §7, owner).

## Smoke

(filled in below)

29 of 29 specs passed (4.5 min, SwiftShader); only `gallery/car.glb` was missing (allowed).
