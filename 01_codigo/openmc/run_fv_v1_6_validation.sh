#!/usr/bin/env bash
# Recálculo independente de FV1–FV4 da v1.6 (Artigo 1, pontos 1 e 2 do parecer).
# 8 corridas OpenMC (4 projetos x 2 sementes novas), 300 lotes, 100 inativos,
# fonte uniforme, entropia e statepoint a cada 10 lotes.
# Rodar na raiz do pacote, com o ambiente do OpenMC ativo:
#   THREADS=32 nohup nice -n 10 bash 01_codigo/openmc/run_fv_v1_6_validation.sh > validacao.log 2>&1 &
# Retomável: rodar de novo pula as corridas já concluídas (perde-se só a que estava em andamento).
set -euo pipefail
THREADS="${THREADS:-$(nproc)}"
V=01_codigo/openmc/validate_fv_v1_6.py
if [ -z "${OPENMC_CROSS_SECTIONS:-}" ]; then
  for c in "$HOME/endfb-vii.1-hdf5/cross_sections.xml" "$HOME/endfb71_hdf5/cross_sections.xml" /home/*/endfb-vii.1-hdf5/cross_sections.xml; do
    if [ -f "$c" ]; then export OPENMC_CROSS_SECTIONS="$c"; break; fi
  done
fi
echo "[$(date)] THREADS=$THREADS  OPENMC_CROSS_SECTIONS=${OPENMC_CROSS_SECTIONS:-NAO_DEFINIDO}"
[ -f "${OPENMC_CROSS_SECTIONS:-/nao}" ] || { echo "ERRO: dados nucleares não encontrados (ver PASSO_A_PASSO.md, etapa 2)"; exit 1; }
export ARTICLE1_MATERIAL_FIX=none
for rep in 1 2; do
  for fv in FV1 FV2 FV3 FV4; do
    echo "[$(date)] início ${fv} rep${rep}"
    python "$V" run --fv "$fv" --rep "$rep" --threads "$THREADS"
    echo "[$(date)] fim ${fv} rep${rep}"
  done
done
python "$V" analyze
python - <<'EOF'
import zipfile, pathlib
root = pathlib.Path("validacao_fv")
with zipfile.ZipFile("resultados_validacao_fv.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(root.rglob("*")):
        if f.is_file() and f.suffix != ".h5":
            z.write(f)
    z.write("validacao.log") if pathlib.Path("validacao.log").exists() else None
print("zip pronto")
EOF
echo "[$(date)] PRONTO: $(pwd)/resultados_validacao_fv.zip"
