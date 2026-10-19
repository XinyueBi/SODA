#!/bin/bash
# CIFAR-100, IPC 50. Teachers: squeeze/scripts/cifar100/train_all_rc_e50.sh.
# usage: GPU=0 SEEDS="0 1" bash scripts/cifar100/ipc50.sh   (STUDENTS="ResNet50" runs a single student)
source "${SODA_CONFIG:-$(dirname "${BASH_SOURCE[0]}")/../../config.sh}"
DATASET=cifar100; IPC=50; NCLS=100; EXP=soda_ipc50
T=$Main_Data_Path/pretrained_models/cifar100
TEACHERS=($T/resnet18_e50_rc/snapshots/ResNet18_ep0050.pth $T/densenet121_e50_rc/snapshots/DenseNet121_ep0050.pth
          $T/mobilenetv2_e50_rc/snapshots/MobileNetV2_ep0050.pth $T/shufflenetv2_e50_rc/snapshots/ShuffleNetV2_ep0050.pth)
PATCH_SET=medium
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
RELABEL_EPOCHS=1000; RELABEL_MIN_SCALE=0.2; BS=16
VAL_EPOCHS=1000; VAL_SIMPLE=0
declare -A LR_ETA=([ResNet18]="0.001 1" [ResNet50]="0.001 1" [ResNet101]="0.0001 1")
source "$(dirname "${BASH_SOURCE[0]}")/../pipeline.sh"
