#!/bin/bash
# ImageWoof, IPC 10. Teachers: squeeze/scripts/imagewoof/train_all_rc_e30.sh.
# usage: GPU=0 SEEDS="0 1" bash scripts/imagewoof/ipc10.sh   (STUDENTS="ResNet50" runs a single student)
source "${SODA_CONFIG:-$(dirname "${BASH_SOURCE[0]}")/../../config.sh}"
DATASET=imagewoof; IPC=10; NCLS=10; EXP=soda_ipc10
T=$Main_Data_Path/pretrained_models/imagewoof
TEACHERS=(
    $T/resnet18_e30_rc/snapshots/ResNet18_ep0030.pth
    $T/densenet121_e30_rc/snapshots/DenseNet121_ep0030.pth
    $T/mobilenetv2_e30_rc/snapshots/MobileNetV2_ep0030.pth
    $T/shufflenetv2_e30_rc/snapshots/ShuffleNetV2_ep0030.pth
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
    --patch-diff                new_cr4
)
RELABEL_TEACHERS=("${TEACHERS[@]}"); RELABEL_ONLINE=0
RELABEL_EPOCHS=300; RELABEL_MIN_SCALE=0.08; BS=10
VAL_EPOCHS=300; VAL_SIMPLE=1
declare -A LR_ETA=([ResNet18]="0.0005 1" [ResNet50]="0.0005 1" [ResNet101]="0.0005 1")
source "$(dirname "${BASH_SOURCE[0]}")/../pipeline.sh"
