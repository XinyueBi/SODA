#!/bin/bash
# Tiny-ImageNet teachers, 50 epochs, 1 GPU x 128 images.
# Used by scripts/tiny_imagenet/ipc10.sh, ipc50.sh.
# usage: GPU=0 bash squeeze/scripts/tiny_imagenet/train_all_rc_e50.sh   (ARCHS="resnet18" trains a single teacher)
DATASET=tiny_imagenet; EPOCHS=50; SNAPSHOT_EPOCHS="50"; MODE=single
RUN_ARCHS="resnet18 densenet121 mobilenetv2 shufflenetv2"
source "$(dirname "${BASH_SOURCE[0]}")/../squeeze.sh"
