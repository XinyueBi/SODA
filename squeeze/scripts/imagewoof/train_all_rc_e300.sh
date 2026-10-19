#!/bin/bash
# ImageWoof teachers, 300 epochs, 4-GPU DDP x 64 images, lr 0.1 (the config sets lr_scale: false).
# Used by scripts/imagewoof/ipc50.sh.
# usage: GPUS=0,1,2,3 bash squeeze/scripts/imagewoof/train_all_rc_e300.sh   (ARCHS="resnet18" trains a single teacher)
DATASET=imagewoof; EPOCHS=300; SNAPSHOT_EPOCHS="300"; MODE=ddp
RUN_ARCHS="resnet18 densenet121 mobilenetv2 shufflenetv2"
source "$(dirname "${BASH_SOURCE[0]}")/../squeeze.sh"
