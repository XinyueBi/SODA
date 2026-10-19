#!/bin/bash
# CIFAR-100 teachers, 50 epochs, 1 GPU x 128 images.
# Used by scripts/cifar100/ipc10.sh, ipc50.sh (ipc1.sh uses the FADRM pool).
# usage: GPU=0 bash squeeze/scripts/cifar100/train_all_rc_e50.sh   (ARCHS="resnet18" trains a single teacher)
DATASET=cifar100; EPOCHS=50; SNAPSHOT_EPOCHS="50"; MODE=single
RUN_ARCHS="resnet18 densenet121 mobilenetv2 shufflenetv2"
source "$(dirname "${BASH_SOURCE[0]}")/../squeeze.sh"
