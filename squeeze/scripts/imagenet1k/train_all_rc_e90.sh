#!/bin/bash
# ImageNet-1K teachers, 90 epochs, 4-GPU DDP x 128 images, lr 0.1 x 4 (linear scaling).
# Used by scripts/imagenet1k/ipc1.sh, ipc10.sh, ipc10_cov05.sh, ipc50_cov05.sh.
# usage: GPUS=0,1,2,3 bash squeeze/scripts/imagenet1k/train_all_rc_e90.sh   (ARCHS="resnet18" trains a single teacher)
DATASET=imagenet1k; EPOCHS=90; SNAPSHOT_EPOCHS="90"; MODE=ddp
RUN_ARCHS="resnet18 densenet121 mobilenetv2 shufflenetv2"
source "$(dirname "${BASH_SOURCE[0]}")/../squeeze.sh"
