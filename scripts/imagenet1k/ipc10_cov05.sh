#!/bin/bash
# ImageNet-1K, IPC 10 = image ids 0-9 of ipc50_cov05.sh (run that first; paper: ResNet-50/101 columns).
# Teachers: squeeze/scripts/imagenet1k/train_all_rc_e90.sh.
# usage: GPU=0 SEEDS="0 1" bash scripts/imagenet1k/ipc10_cov05.sh   (STUDENTS="ResNet50" runs a single student)
source "${SODA_CONFIG:-$(dirname "${BASH_SOURCE[0]}")/../../config.sh}"
DATASET=imagenet1k; IPC=10; NCLS=1000; EXP=soda_ipc10_cov05
T=$Main_Data_Path/pretrained_models/imagenet1k
TEACHERS=(
    $T/resnet18_e90_rc/snapshots/ResNet18_ep0090.pth
    $T/densenet121_e90_rc/snapshots/DenseNet121_ep0090.pth
    $T/mobilenetv2_e90_rc/snapshots/MobileNetV2_ep0090.pth
    $T/shufflenetv2_e90_rc/snapshots/ShuffleNetV2_ep0090.pth
)
RECOVER_ARGS=()
SUBSET_OF=soda_ipc50_cov05
RELABEL_TEACHERS=("${TEACHERS[@]}"); RELABEL_ONLINE=0
RELABEL_EPOCHS=300; RELABEL_MIN_SCALE=0.08; BS=16
VAL_EPOCHS=300; VAL_SIMPLE=0
declare -A LR_ETA=([ResNet50]="0.0005 2" [ResNet101]="0.0003 2")
source "$(dirname "${BASH_SOURCE[0]}")/../pipeline.sh"
