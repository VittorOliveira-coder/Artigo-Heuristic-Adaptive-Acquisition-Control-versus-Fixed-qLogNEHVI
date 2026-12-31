#!/usr/bin/env bash
# Artigo 1, protocolo v1.6: reavalia o DOE e roda a campanha (8 seeds x 2 políticas x 20).
# Rodar na raiz do projeto, com o ambiente do OpenMC ativo (conda activate openmc-q1):
#   THREADS=32 nohup nice -n 10 bash 01_codigo/mobo/run_article1_v1_6.sh > v1_6.log 2>&1 &
# Retomável: rodar de novo continua do ponto em que parou (DOE linha a linha,
# campanha pelos checkpoints). O número de threads pode mudar entre retomadas
# sem alterar resultados (cada avaliação tem a sua seed do OpenMC).
set -euo pipefail
THREADS="${THREADS:-32}"
ROOT="$(pwd)"
export AL_OPENMC_CONFIG="$ROOT/01_codigo/mobo/config_v1_6.json"

PYTHONPATH=01_codigo/openmc python -c "import openmc, simulate_reutilizavel as s; assert s.PSV_PER_MSV == 1e9 and hasattr(s, 'SOURCE_MODE'), 'simulador antigo'"

echo "[$(date)] DOE v1.6 (50 projetos, $THREADS threads)"
python 01_codigo/mobo/reevaluate_doe_v1_6.py --openmc-threads "$THREADS"
n=$(python -c "import pandas as pd; print(len(pd.read_csv('02_dados/resultados_mobo/openmc_results_v1_6.csv')))")
if [ "$n" -lt 50 ]; then echo "DOE incompleto ($n/50): rode de novo"; exit 1; fi

echo "[$(date)] Campanha v1.6 (8 seeds x 2 políticas x 20 avaliações, $THREADS threads)"
cd 01_codigo/mobo
python al_openmc.py --strategy both --seed-start 44 --n-repetitions 8 \
       --execution-workers 1 --openmc-threads "$THREADS"
echo "[$(date)] PRONTO"
