#!/bin/bash
# ImageNette teachers, 50-epoch schedule, 1 GPU x 128 images; the epoch-10 snapshot is used.
# Used by scripts/imagenet-nette/ipc1.sh, ipc10.sh (epoch-10 snapshot).
# usage: GPU=0 bash squeeze/scripts/imagenet-nette/train_all_rc_e50.sh   (ARCHS="resnet18" trains a single teacher)
DATASET=imagenet-nette; EPOCHS=50; SNAPSHOT_EPOCHS="10"; MODE=single
RUN_ARCHS="resnet18 densenet121 mobilenetv2 shufflenetv2"
source "$(dirname "${BASH_SOURCE[0]}")/../squeeze.sh"
