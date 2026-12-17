#!/bin/bash
# Genera el dataset V12 (original + poly_norm max + aditivo), entrena DICtr y ejecuta la comparativa.
# Uso, desde la raíz de simple_repo en la máquina con GPU:
#   conda activate deepdic
#   bash dictr_v12/run_all.sh ~/dictr /home/data/datasets/dictr/dataset_v12_norm_aditivo 10
set -e
DICTR=${1:-~/dictr}
DATA=${2:-/home/data/datasets/dictr/dataset_v12_norm_aditivo}
EPOCHS=${3:-10}
CK=$DICTR/checkpoints_nn_v1_original_dataset_v12_norm_aditivo

echo ">>> 1/3 dataset: 3000 train + 300 eval en $DATA"
python -m speckle_dataset.export_dictr --preset original_norm_aditivo --train 3000 --eval 300 --out "$DATA"

echo ">>> 2/3 entrenamiento ($EPOCHS épocas) -> $CK"
python dictr_v12/train_dictr_v12.py --dictr "$DICTR" --data "$DATA" --out "$CK" --epochs "$EPOCHS"

echo ">>> 3/3 notebook de comparativa"
jupyter nbconvert --to notebook --execute dictr_v12/comparativa_dictr_normal_vs_v12.ipynb \
    --output comparativa_dictr_normal_vs_v12_resultados.ipynb
echo "Listo: dictr_v12/comparativa_dictr_normal_vs_v12_resultados.ipynb"
