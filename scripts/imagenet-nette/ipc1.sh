#!/bin/bash
# ImageNette, IPC 1. Teachers: epoch-10 snapshot of the 50-epoch teachers (squeeze/scripts/imagenet-nette/train_all_rc_e50.sh).
# usage: GPU=0 SEEDS="0 1" bash scripts/imagenet-nette/ipc1.sh   (STUDENTS="ResNet50" runs a single student)
source "${SODA_CONFIG:-$(dirname "${BASH_SOURCE[0]}")/../../config.sh}"
DATASET=imagenet-nette; IPC=1; NCLS=10; EXP=soda_ipc1
T=$Main_Data_Path/pretrained_models/imagenet-nette
TEACHERS=(
    $T/resnet18_e50_rc/snapshots/ResNet18_ep0010.pth
    $T/densenet121_e50_rc/snapshots/DenseNet121_ep0010.pth
    $T/mobilenetv2_e50_rc/snapshots/MobileNetV2_ep0010.pth
    $T/shufflenetv2_e50_rc/snapshots/ShuffleNetV2_ep0010.pth
)
RECOVER_ARGS=(
    --teacher-model-list        "${TEACHERS[@]}"
    --pretrained-model-type     offline
    --input-size-lis            224 224 224 224
    --optimization-budgets      500 500 500 500
    --batch-size                10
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
    --patch-diff                medium
)
RELABEL_TEACHERS=("${TEACHERS[@]}"); RELABEL_ONLINE=0
RELABEL_EPOCHS=300; RELABEL_MIN_SCALE=0.08; BS=10
VAL_EPOCHS=300; VAL_SIMPLE=1
declare -A LR_ETA=([ResNet18]="0.0005 2" [ResNet50]="0.0005 2" [ResNet101]="0.0005 2")
source "$(dirname "${BASH_SOURCE[0]}")/../pipeline.sh"
