#!/usr/bin/env bash
# Run the four independent higher-fidelity Article 1 validation reruns.
# It is restartable: simulate_reutilizavel.py records completed configuration
# IDs in processed.txt and will only re-run an interrupted configuration.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG_CSV="$PROJECT_ROOT/02_dados/resultados_mobo/final_validation/final_validation_configs.csv"
OUTPUT_BASE="$PROJECT_ROOT/02_dados/resultados_mobo/final_validation/openmc_reruns"

test -f "$CONFIG_CSV" || {
  echo "Missing candidate configuration CSV. Run select_article1_final_validations.py first." >&2
  exit 2
}

cd "$PROJECT_ROOT"
python 01_codigo/openmc/simulate_reutilizavel.py \
  --config-csv "$CONFIG_CSV" \
  --output-base "$OUTPUT_BASE" \
  --batches 1000 \
  --inactive 200 \
  --particles 1000000 \
  --threads 68 \
  --random-seed 2026092801
