#!/usr/bin/env bash
# Regenerate the deterministic SVG gallery from the synthetic examples.
#
# The output is byte-identical across platforms because every coordinate is
# snapped to six decimals and formatted to two decimals, and all group /
# condition ordering is deterministic.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -z "${PYTHONPATH:-}" ]]; then
  export PYTHONPATH="$ROOT/src"
fi

PY="${PYTHON:-python3}"
CLI=("$PY" -m clinical_nonparam_cli)

mkdir -p gallery

"${CLI[@]}" plot-comparison \
  --input examples/biomarker_two_group.csv \
  --group group --outcome biomarker_ng_ml \
  --out gallery/comparison_biomarker.svg \
  --title "Synthetic biomarker by treatment arm" >/dev/null

"${CLI[@]}" plot-comparison \
  --input examples/los_three_group.csv \
  --group group --outcome los_days \
  --out gallery/comparison_los.svg \
  --title "Synthetic length of stay by arm" >/dev/null

"${CLI[@]}" plot-hl-ci \
  --input examples/biomarker_two_group.csv \
  --group group --outcome biomarker_ng_ml \
  --out gallery/hl_ci_biomarker.svg \
  --title "Hodges-Lehmann shift: biomarker" >/dev/null

"${CLI[@]}" plot-hl-ci \
  --input examples/los_three_group.csv \
  --group group --outcome los_days \
  --out gallery/hl_ci_los_pairwise.svg \
  --title "Pairwise Hodges-Lehmann shifts: length of stay" >/dev/null

echo "gallery rebuilt:"
ls -1 gallery/*.svg
