#!/bin/bash
# train_teachers.sh -- train every teacher run of one dataset (stage 1, squeeze), i.e. run all of
# squeeze/scripts/<dataset>/train_all_rc_e*.sh. Each of those scripts can also be run on its own.
# Checkpoints: $Main_Data_Path/pretrained_models/<dataset>/<arch>_e<epochs>_rc/snapshots/<Arch>_ep<NNNN>.pth
#
# usage: GPU=0 GPUS=0,1,2,3 bash squeeze/scripts/train_teachers.sh <dataset>
#        Single-GPU runs use $GPU. Runs marked "ddp" use 4-GPU DistributedDataParallel on $GPUS, as the
#        paper's teachers did: ImageNet-1K 90 epochs (4 x 128 images, lr 0.1 x 4) and ImageWoof
#        300 epochs (4 x 64 images, lr 0.1 since its config sets lr_scale: false).

set -e
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASET=${1:?usage: train_teachers.sh <cifar100|tiny_imagenet|imagenet-nette|imagewoof|imagenet1k>}
[ -d "$DIR/$DATASET" ] || { echo "unknown dataset $DATASET"; exit 1; }

for RUN in $(ls "$DIR/$DATASET"/train_all_rc_e*.sh | sort -V); do
    bash "$RUN"
done
echo "=== teachers of $DATASET done"
