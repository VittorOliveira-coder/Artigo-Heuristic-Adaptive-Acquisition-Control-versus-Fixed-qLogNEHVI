# Recálculo independente de FV1–FV4 (v1.6)

Corridas: 8 | 300 lotes, 100 inativos, 1e+06 partículas, fonte uniforme, sementes novas.

| FV | rep | entropia converge | z rad (180) | z ax (180) | razão rad (300) | razão ax (300) | R ax 180 | ρ n–γ rad | ρ n–γ ax | σ blocos/quad ax | k 300 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FV1 | 1 | 216 | +0.29 | +0.65 | 0.993 | 1.003 | 3.2% | +0.97 | +0.98 | 1.02 | 1.10574 |
| FV1 | 2 | 72 | -0.48 | -0.12 | 0.992 | 1.006 | 3.8% | +0.98 | +0.98 | 1.02 | 1.10564 |
| FV2 | 1 | 115 | +0.18 | +1.13 | 1.065 | 1.011 | 5.1% | +0.92 | +0.97 | 1.02 | 1.10571 |
| FV2 | 2 | 70 | +0.69 | +1.09 | 1.062 | 1.040 | 5.9% | +0.98 | +0.96 | 1.02 | 1.10573 |
| FV3 | 1 | 95 | -1.63 | +1.07 | 0.953 | 1.092 | 6.1% | +0.98 | +0.95 | 1.02 | 1.10572 |
| FV3 | 2 | 70 | -0.58 | +0.43 | 0.983 | 1.009 | 5.5% | +0.94 | +0.96 | 1.02 | 1.10566 |
| FV4 | 1 | 202 | +0.05 | -1.21 | 0.998 | 0.992 | 2.7% | +0.97 | +0.98 | 1.02 | 1.10574 |
| FV4 | 2 | 246 | -0.80 | +0.23 | 0.990 | 1.013 | 2.6% | +0.97 | +0.99 | 1.02 | 1.10580 |

Não dominância (doses do FV trocadas pela média dos recálculos com 300 lotes, contra os 354 projetos únicos):

- FV1: produção ND → recálculo ND
- FV2: produção ND → recálculo ND
- FV3: produção ND → recálculo ND
- FV4: produção ND → recálculo ND

Critérios: |z| ≤ 2 indica concordância com a produção. A entropia deve convergir antes do lote 100 (fim dos inativos). k esperado ≈ 1,1059 (média das 370 avaliações de produção); um k muito diferente indica outra biblioteca de dados ou outro modelo.