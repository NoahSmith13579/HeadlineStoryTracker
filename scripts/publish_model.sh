#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: bash scripts/publish_model.sh <release-tag> <model-directory>" >&2
  exit 2
fi

release_tag="$1"
model_dir="$2"

if [[ ! -d "$model_dir" ]]; then
  echo "model directory does not exist: $model_dir" >&2
  exit 2
fi

archive="${model_dir%/}.tar.gz"
tar -czf "$archive" -C "$(dirname "$model_dir")" "$(basename "$model_dir")"
sha256sum "$archive" > "${archive}.sha256"

gh release create "$release_tag" "$archive" "${archive}.sha256" --title "Cross-encoder $release_tag" --notes "Headlines-only Phase 6 cross-encoder weights"
