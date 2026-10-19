#!/bin/bash
# CIFAR-100, IPC 1. Teachers: the CIFAR-100 model pool released with FADRM (see README).
# usage: GPU=0 SEEDS="0 1" bash scripts/cifar100/ipc1.sh   (STUDENTS="ResNet50" runs a single student)
source "${SODA_CONFIG:-$(dirname "${BASH_SOURCE[0]}")/../../config.sh}"
DATASET=cifar100; IPC=1; NCLS=100; EXP=soda_ipc1
T=$Main_Data_Path/pretrained_models/cifar100_fadrm
TEACHERS=($T/ResNet18.pth $T/Densenet121.pth $T/MobileNetV2.pth $T/ShuffleNetV2_0_5.pth)
PATCH_SET=new
RECOVER_ARGS=(
    --teacher-model-list        "${TEACHERS[@]}"
    --pretrained-model-type     offline
    --input-size-lis            32 32 32 32
    --optimization-budgets      500 500 500 500
    --batch-size                100
    --lr                        0.25
    --r-bn                      0.01
    --alpha                     0.5
    --apply-data-augmentation
    --scale-min                 0.2
    --bn-skip-ratio-start       0
    --bn-skip-ratio-end         0.6
    --bn-score-type             mismatch_only
    --bn-selection-mode         coverage
    --bn-selection-coverage     0.5
    --bn-score-interval         5
    --bn-selection-min-layers   1
    --initialisation-method     Patches
    --patch-diff                $PATCH_SET
)
RELABEL_TEACHERS=("${TEACHERS[@]}"); RELABEL_ONLINE=0
RELABEL_EPOCHS=1000; RELABEL_MIN_SCALE=0.08; BS=16
VAL_EPOCHS=1000; VAL_SIMPLE=0
declare -A LR_ETA=([ResNet18]="0.0005 2" [ResNet50]="0.0005 2" [ResNet101]="0.0005 2")
source "$(dirname "${BASH_SOURCE[0]}")/../pipeline.sh"
