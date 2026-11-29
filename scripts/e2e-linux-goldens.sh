#!/usr/bin/env bash
# Run Playwright specs inside the official Linux image of the lockfile's Playwright version (K3.9-b), so goldens under the
# `-chromium-linux` names come from Linux SwiftShader, as on CI (GitHub ubuntu-24.04 = the image's `noble`).
#
#   bash scripts/e2e-linux-goldens.sh [--platform linux/amd64|linux/arm64] [--build] [--] <playwright test args>
#   bash scripts/e2e-linux-goldens.sh --platform linux/amd64 e2e/k3-9-wdas.spec.ts --workers=1 --update-snapshots=all
#
# - The repo is mounted at its host path; node_modules (root and every workspace package) live in Docker volumes named after
#   the platform and a hash of the repo path, so the host's macOS node_modules are never touched. Each run does
#   `pnpm install --frozen-lockfile --ignore-scripts` into them (fast after the first).
# - Git-ignored fixtures that are symlinks out of the repo (`fixtures/<dir>` -> the main checkout) are mounted read-only at
#   their target path, so the links resolve inside the container.
# - The image is the official one plus `fonts-dejavu-core` (the runner's default sans-serif) and pnpm, built once and tagged
#   `vdb-e2e:pw<version>-pnpm<version>-<arch>`.
# - `--platform` defaults to the host's arch. CI is x86_64: `linux/amd64` on an arm64 Mac runs emulated (slow) and is the set
#   to commit when the two differ (see the K3.9-b handoff for how far they differ).
# - Environment passed through: WEBVDB_*, K<n>_* (harness switches such as K3_9_MUTATE), VDB_*. The container has its own
#   network namespace, so WEBVDB_E2E_PORT cannot collide with a host Vite server.
# - `-u` alone means `--update-snapshots=changed` (only images that fail the tolerance are rewritten); pass
#   `--update-snapshots=all` to record exactly what this platform renders.
# Remove the volumes with `docker volume ls -q --filter name=vdb-e2e- | xargs docker volume rm`.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$ROOT"

case "$(uname -m)" in
  arm64 | aarch64) PLATFORM="linux/arm64" ;;
  *) PLATFORM="linux/amd64" ;;
esac
BUILD=0
ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --platform) PLATFORM="$2"; shift 2 ;;
    --platform=*) PLATFORM="${1#--platform=}"; shift ;;
    --build) BUILD=1; shift ;;
    --) shift; ARGS+=("$@"); break ;;
    *) ARGS+=("$1"); shift ;;
  esac
done

PW_VERSION="$(sed -n "s/^  '@playwright\/test@\([0-9][0-9.]*\)':.*/\1/p" pnpm-lock.yaml | head -n 1)"
PNPM_VERSION="$(sed -n 's/.*"packageManager": *"pnpm@\([0-9][0-9.]*\)".*/\1/p' package.json)"
if [ -z "$PW_VERSION" ] || [ -z "$PNPM_VERSION" ]; then
  echo "e2e-linux-goldens: cannot read the Playwright version (pnpm-lock.yaml) or pnpm version (package.json)" >&2
  exit 1
fi
BASE="mcr.microsoft.com/playwright:v${PW_VERSION}-noble"
ARCH="${PLATFORM#linux/}"
# The base image's default sans-serif is WenQuanYi Zen Hei; GitHub's ubuntu-24.04 runner renders DejaVu Sans, which the
# demo goldens' text (demo 06's panel) was drawn with. Add it, and bake pnpm in, once per version and arch.
IMAGE="vdb-e2e:pw${PW_VERSION}-pnpm${PNPM_VERSION}-${ARCH}"
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "e2e-linux-goldens: building $IMAGE from $BASE" >&2
  printf '%s\n' "FROM $BASE" \
    "RUN apt-get update && apt-get install -y --no-install-recommends fonts-dejavu-core && rm -rf /var/lib/apt/lists/*" \
    "RUN npm install -g pnpm@$PNPM_VERSION" |
    docker build --platform "$PLATFORM" -t "$IMAGE" -
fi
KEY="$(printf '%s' "$ROOT" | cksum | cut -d ' ' -f 1)"

MOUNTS=(-v "$ROOT:$ROOT" -v "vdb-e2e-${ARCH}-pnpm-store:/pnpm-store")
for dir in . packages/* examples; do
  [ -f "$dir/package.json" ] || continue
  name="$(printf '%s' "$dir" | tr -c 'a-zA-Z0-9' '-')"
  MOUNTS+=(-v "vdb-e2e-${ARCH}-${KEY}-nm${name}:$ROOT/$dir/node_modules")
done
if [ -d fixtures ]; then
  while IFS= read -r link; do
    target="$(readlink -f "$link")"
    case "$target" in "$ROOT"/*) continue ;; esac
    [ -e "$target" ] && MOUNTS+=(-v "$target:$target:ro")
  done < <(find fixtures -maxdepth 2 -type l)
fi

ENVS=()
while IFS= read -r name; do
  ENVS+=(-e "$name")
done < <(env | grep -Eo '^(WEBVDB|VDB|K[0-9][0-9A-Za-z]*)_[A-Za-z0-9_]*=' | sed 's/=$//')

echo "e2e-linux-goldens: $IMAGE ($PLATFORM), repo $ROOT" >&2
exec docker run --rm --init --ipc=host --platform "$PLATFORM" \
  "${MOUNTS[@]}" ${ENVS[@]+"${ENVS[@]}"} \
  -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" -e BUILD="$BUILD" \
  -w "$ROOT" "$IMAGE" bash -c '
    set -euo pipefail
    owner() { chown -R "$HOST_UID:$HOST_GID" e2e test-results* playwright-report 2>/dev/null || true; }
    trap owner EXIT
    pnpm config set store-dir /pnpm-store >/dev/null
    pnpm install --frozen-lockfile --ignore-scripts --reporter=silent
    if [ "$BUILD" = 1 ]; then pnpm build; fi
    echo "e2e-linux-goldens: $(uname -m), $(node -v), playwright $(pnpm exec playwright --version), sans-serif $(fc-match sans-serif)" >&2
    pnpm exec playwright test "$@"
  ' e2e-linux-goldens ${ARGS[@]+"${ARGS[@]}"}
