#!/bin/bash
# ImageWoof teachers, 10 epochs, 1 GPU x 128 images.
# Used by scripts/imagewoof/ipc1.sh.
# usage: GPU=0 bash squeeze/scripts/imagewoof/train_all_rc_e10.sh   (ARCHS="resnet18" trains a single teacher)
DATASET=imagewoof; EPOCHS=10; SNAPSHOT_EPOCHS="10"; MODE=single
RUN_ARCHS="resnet18 densenet121 mobilenetv2 shufflenetv2"
source "$(dirname "${BASH_SOURCE[0]}")/../squeeze.sh"
