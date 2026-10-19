#!/bin/bash
# ImageNet-1K, IPC 50, BN coverage 0.5, offline teachers, soft labels from the ResNet-18 teacher only
# (paper: ResNet-18 column; also the source images of ipc10_cov05.sh).
# Teachers: squeeze/scripts/imagenet1k/train_all_rc_e90.sh.
# usage: GPU=0 SEEDS="0 1" bash scripts/imagenet1k/ipc50_cov05.sh   (STUDENTS="ResNet50" runs a single student)
source "${SODA_CONFIG:-$(dirname "${BASH_SOURCE[0]}")/../../config.sh}"
DATASET=imagenet1k; IPC=50; NCLS=1000; EXP=soda_ipc50_cov05
T=$Main_Data_Path/pretrained_models/imagenet1k
TEACHERS=(
    $T/resnet18_e90_rc/snapshots/ResNet18_ep0090.pth
    $T/densenet121_e90_rc/snapshots/DenseNet121_ep0090.pth
    $T/mobilenetv2_e90_rc/snapshots/MobileNetV2_ep0090.pth
    $T/shufflenetv2_e90_rc/snapshots/ShuffleNetV2_ep0090.pth
)
RECOVER_ARGS=(
    --teacher-model-list        "${TEACHERS[@]}"
    --pretrained-model-type     offline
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
    --patch-diff                medium
)
RELABEL_TEACHERS=("${TEACHERS[0]}"); RELABEL_ONLINE=0
RELABEL_EPOCHS=300; RELABEL_MIN_SCALE=0.08; BS=16
VAL_EPOCHS=300; VAL_SIMPLE=0
declare -A LR_ETA=([ResNet18]="0.001 1")
source "$(dirname "${BASH_SOURCE[0]}")/../pipeline.sh"
