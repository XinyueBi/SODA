#!/bin/bash
# ImageNet-1K, IPC 50, torchvision (online) ImageNet-1K teachers (paper: ResNet-50/101 columns;
# the ResNet-18 column uses ipc50_cov05.sh).
# usage: GPU=0 SEEDS="0 1" bash scripts/imagenet1k/ipc50.sh   (STUDENTS="ResNet50" runs a single student)
source "${SODA_CONFIG:-$(dirname "${BASH_SOURCE[0]}")/../../config.sh}"
DATASET=imagenet1k; IPC=50; NCLS=1000; EXP=soda_ipc50
TEACHERS=(ResNet18 Densenet121 MobileNetV2 ShuffleNetV2)
RECOVER_ARGS=(
    --teacher-model-list        "${TEACHERS[@]}"
    --pretrained-model-type     online
    --input-size-lis            224 224 224 224
    --optimization-budgets      500 500 500 500
    --batch-size                100
    --lr                        0.25
    --r-bn                      0.01
    --alpha                     0.5
    --apply-data-augmentation
    --scale-min                 0.08
    --bn-skip-ratio-start       0
    --bn-skip-ratio-end         0.6
    --bn-score-type             mismatch_only
    --bn-selection-mode         coverage
    --bn-selection-coverage     0.5
    --bn-score-interval         5
    --bn-selection-min-layers   1
    --initialisation-method     Patches
    --patch-diff                new
)
RELABEL_TEACHERS=("${TEACHERS[@]}"); RELABEL_ONLINE=1
RELABEL_EPOCHS=300; RELABEL_MIN_SCALE=0.08; BS=16
VAL_EPOCHS=300; VAL_SIMPLE=1
declare -A LR_ETA=([ResNet50]="0.001 1" [ResNet101]="0.0005 1")
source "$(dirname "${BASH_SOURCE[0]}")/../pipeline.sh"
