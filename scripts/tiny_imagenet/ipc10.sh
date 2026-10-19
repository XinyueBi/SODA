#!/bin/bash
# Tiny-ImageNet, IPC 10. Teachers: squeeze/scripts/tiny_imagenet/train_all_rc_e50.sh.
# usage: GPU=0 SEEDS="0 1" bash scripts/tiny_imagenet/ipc10.sh   (STUDENTS="ResNet50" runs a single student)
source "${SODA_CONFIG:-$(dirname "${BASH_SOURCE[0]}")/../../config.sh}"
DATASET=tiny_imagenet; IPC=10; NCLS=200; EXP=soda_ipc10
T=$Main_Data_Path/pretrained_models/tiny_imagenet
TEACHERS=(
    $T/resnet18_e50_rc/snapshots/ResNet18_ep0050.pth
    $T/densenet121_e50_rc/snapshots/DenseNet121_ep0050.pth
    $T/mobilenetv2_e50_rc/snapshots/MobileNetV2_ep0050.pth
    $T/shufflenetv2_e50_rc/snapshots/ShuffleNetV2_ep0050.pth
)
RECOVER_ARGS=(
    --teacher-model-list        "${TEACHERS[@]}"
    --pretrained-model-type     offline
    --input-size-lis            64 64 64 64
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
    --patch-diff                medium
)
RELABEL_TEACHERS=("${TEACHERS[@]}"); RELABEL_ONLINE=0
RELABEL_EPOCHS=300; RELABEL_MIN_SCALE=0.08; BS=100
VAL_EPOCHS=300; VAL_SIMPLE=1
declare -A LR_ETA=([ResNet18]="0.001 2" [ResNet50]="0.0005 2" [ResNet101]="0.0005 2")
source "$(dirname "${BASH_SOURCE[0]}")/../pipeline.sh"
