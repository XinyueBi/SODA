#!/bin/bash
# ImageWoof teachers, 30 epochs, 1 GPU x 256 images (DenseNet-121: 128).
# Used by scripts/imagewoof/ipc10.sh.
# usage: GPU=0 bash squeeze/scripts/imagewoof/train_all_rc_e30.sh   (ARCHS="resnet18" trains a single teacher)
DATASET=imagewoof; EPOCHS=30; SNAPSHOT_EPOCHS="30"; MODE=single
RUN_ARCHS="resnet18 densenet121 mobilenetv2 shufflenetv2"
declare -A BATCH_SIZE=([densenet121]=128)
source "$(dirname "${BASH_SOURCE[0]}")/../squeeze.sh"
