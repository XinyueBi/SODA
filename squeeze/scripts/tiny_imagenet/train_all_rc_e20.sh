#!/bin/bash
# Tiny-ImageNet teachers, 20 epochs, 1 GPU x 128 images (no DenseNet-121 in this pool).
# Used by scripts/tiny_imagenet/ipc1.sh.
# usage: GPU=0 bash squeeze/scripts/tiny_imagenet/train_all_rc_e20.sh   (ARCHS="resnet18" trains a single teacher)
DATASET=tiny_imagenet; EPOCHS=20; SNAPSHOT_EPOCHS="20"; MODE=single
RUN_ARCHS="resnet18 mobilenetv2 shufflenetv2"
source "$(dirname "${BASH_SOURCE[0]}")/../squeeze.sh"
