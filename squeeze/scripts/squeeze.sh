#!/bin/bash
# squeeze.sh -- train the teachers of one teacher run (stage 1, squeeze).
# Sourced by squeeze/scripts/<dataset>/train_all_rc_e<epochs>.sh, which set:
#   DATASET EPOCHS                 config: squeeze/configs/<dataset>_resnet18_e<EPOCHS>_randomcrop.yml
#   SNAPSHOT_EPOCHS                epochs whose weights are saved (the ones scripts/<dataset>/ipc*.sh load)
#   MODE=single|ddp                ddp: torchrun DistributedDataParallel on $GPUS
#   RUN_ARCHS                      teachers of the run
#   declare -A BATCH_SIZE=([arch]=N)   (optional) per-teacher batch size that overrides the config
# Every teacher of a run uses the ResNet-18 config of that run; the architecture is passed with --model.
# Checkpoints: $Main_Data_Path/pretrained_models/<dataset>/<arch>_e<epochs>_rc/snapshots/<Arch>_ep<NNNN>.pth
#
# Environment knobs:
#   GPU=0                          GPU of single-GPU runs
#   GPUS=0,1,2,3                   GPUs of ddp runs
#   MASTER_PORT=29500              torchrun port of ddp runs
#   ARCHS="resnet18 ..."           train only these teachers of the run (default: RUN_ARCHS)

set -e
set -o pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${SODA_CONFIG:-$ROOT/config.sh}"

GPU=${GPU:-0}
GPUS=${GPUS:-0,1,2,3}
ARCHS=${ARCHS:-$RUN_ARCHS}
declare -A BATCH_SIZE
declare -A MODEL_NAME=([resnet18]=ResNet18 [densenet121]=DenseNet121 [mobilenetv2]=MobileNetV2 [shufflenetv2]=ShuffleNetV2)

CONFIG=$ROOT/squeeze/configs/${DATASET/imagenet-nette/imagenet_nette}_resnet18_e${EPOCHS}_randomcrop.yml
[ -f "$CONFIG" ] || { echo "[ERROR] missing config $CONFIG"; exit 1; }
LOG_DIR=$ROOT/logs/squeeze
mkdir -p "$LOG_DIR"

for ARCH in $ARCHS; do
    [ -n "${MODEL_NAME[$ARCH]}" ] || { echo "[ERROR] unknown teacher $ARCH (one of: ${!MODEL_NAME[*]})"; exit 1; }
    OUT=$Main_Data_Path/pretrained_models/$DATASET/${ARCH}_e${EPOCHS}_rc
    LOG=$LOG_DIR/${DATASET}_${ARCH}_e${EPOCHS}.log
    ARGS=(--config "$CONFIG" --model "${MODEL_NAME[$ARCH]}" --snapshot-epochs $SNAPSHOT_EPOCHS
          --train-dir "$train_data_dir/$DATASET/train" --val-dir "$val_dir/$DATASET" --output-dir "$OUT")
    [ -n "${BATCH_SIZE[$ARCH]}" ] && ARGS+=(--batch-size "${BATCH_SIZE[$ARCH]}")
    echo "=== $DATASET $ARCH ${EPOCHS} epochs ($MODE) -> $OUT (log: $LOG)"
    if [ "$MODE" = ddp ]; then
        NGPU=$(echo "$GPUS" | tr ',' '\n' | wc -l)
        CUDA_VISIBLE_DEVICES=$GPUS torchrun --nproc_per_node="$NGPU" --master_port="${MASTER_PORT:-29500}" \
            "$ROOT/squeeze/train_multi_gpu.py" "${ARGS[@]}" > "$LOG" 2>&1
    else
        CUDA_VISIBLE_DEVICES=$GPU python -u "$ROOT/squeeze/train.py" "${ARGS[@]}" > "$LOG" 2>&1
    fi
    echo "    $(grep 'Training done' "$LOG" || echo '[ERROR] no "Training done" line')"
done
echo "=== done: $DATASET teachers, ${EPOCHS} epochs"
