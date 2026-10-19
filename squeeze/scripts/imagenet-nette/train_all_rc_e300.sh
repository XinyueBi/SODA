#!/bin/bash
# ImageNette teachers, 300 epochs, 1 GPU x 128 images.
# Used by scripts/imagenet-nette/ipc50.sh.
# usage: GPU=0 bash squeeze/scripts/imagenet-nette/train_all_rc_e300.sh   (ARCHS="resnet18" trains a single teacher)
DATASET=imagenet-nette; EPOCHS=300; SNAPSHOT_EPOCHS="300"; MODE=single
RUN_ARCHS="resnet18 densenet121 mobilenetv2 shufflenetv2"
source "$(dirname "${BASH_SOURCE[0]}")/../squeeze.sh"
