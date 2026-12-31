#!/usr/bin/env bash
# Diagnósticos do Artigo 1 antes da campanha v1.6 (~4 h com 68 threads).
# Rodar na raiz do projeto, com o ambiente do OpenMC ativo:
#   nohup bash 01_codigo/openmc/run_article1_diagnostics.sh > diag.log 2>&1 &
# Reexecutar retoma: etapas com summary.json já gravado são puladas.
set -euo pipefail
THREADS="${THREADS:-68}"
D=01_codigo/openmc/diagnose_article1_convergence.py

PYTHONPATH=01_codigo/openmc python -c "import openmc, simulate_reutilizavel as s; assert s.PSV_PER_MSV == 1e9, 'simulador antigo (1e12)'"
echo "[$(date)] 0) teste do sinal"
python 01_codigo/utils/test_article1_acquisition_sign.py || echo "teste do sinal falhou (seguindo com os diagnósticos)"

run() { local out=$1; shift
  if [ -f "$out/summary.json" ]; then echo "[$(date)] $out já concluído"; return; fi
  echo "[$(date)] início $out"; python "$D" "$@" --threads "$THREADS" --out "$out"; echo "[$(date)] fim $out"; }

run diag/doe0        --doe-index 0 --batches 100 --inactive 20
run diag/fv3_default --design FV3 --batches 300 --inactive 20
run diag/fv3_uniform --design FV3 --batches 300 --inactive 20 --source uniform
python "$D" --compare diag/fv3_default diag/fv3_uniform | tee diag/compare.txt
python -c "import shutil; shutil.make_archive('diag_resultados', 'zip', '.', 'diag')"
echo "[$(date)] PRONTO: $(pwd)/diag_resultados.zip"
