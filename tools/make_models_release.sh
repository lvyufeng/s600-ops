#!/usr/bin/env bash
# Package the prebuilt Qwen3-0.6B A3+QK4 supertask models as a release asset.
# Run after tools/make_release.sh (which recreates dist/release/).
#   bash tools/make_models_release.sh
# Output:
#   dist/release/s600ops-models-qwen3-0.6b-a3-<ver>.tar.gz
#   dist/release/s600ops-models-qwen3-0.6b-a3-<ver>.tar.gz.sha256
set -euo pipefail

cd "$(dirname "$0")/.."
VER=$(sed -n 's/^#define S600_OPS_VERSION "\(.*\)"/\1/p' include/s600ops.h)
[ -n "$VER" ] || { echo "cannot read S600_OPS_VERSION" >&2; exit 1; }

SRC=examples/qwen3_a3
[ -d "$SRC/models" ] || { echo "missing $SRC/models" >&2; exit 1; }
for f in "$SRC/README.md" "$SRC/MANIFEST.json"; do
    [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }
done

PKG="s600ops-models-qwen3-0.6b-a3-${VER}"
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/$PKG"
cp -r "$SRC/models" "$STAGE/$PKG/models"
cp "$SRC/README.md" "$STAGE/$PKG/README.md"
cp "$SRC/MANIFEST.json" "$STAGE/$PKG/MANIFEST.json"
# Strip any accidental fixtures / caches from the pack.
find "$STAGE/$PKG/models" -name 'in_*' -delete 2>/dev/null || true
find "$STAGE/$PKG/models" -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true

mkdir -p dist/release
TAR="dist/release/$PKG.tar.gz"
tar czf "$TAR" -C "$STAGE" "$PKG"
(cd dist/release && sha256sum "$PKG.tar.gz" > "$PKG.tar.gz.sha256")
echo "published $TAR"
ls -l "$TAR"
cat "dist/release/$PKG.tar.gz.sha256"
