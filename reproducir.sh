#!/bin/bash
# Reproduce TODOS los experimentos de la memoria y sus figuras (≈ 1 h en un portátil con 10 núcleos).
set -e
for c in barrido_alpha barrido_bins barrido_lr barrido_objetivo barrido_lambda rejilla_qlearning principal sin_moldeado; do
  python experimento.py configs/$c.yaml
done
python figuras.py
python video.py double_dqn
