#!/bin/bash
# pipeline.sh -- recover -> relabel -> validate for one (dataset, ipc) setting.
# Sourced by scripts/<dataset>/ipc*.sh, which set:
#   DATASET IPC NCLS EXP           output name of the synthetic set
#   RECOVER_ARGS=(...)             recover.py arguments (teachers, schedule, BN selection, patches)
#   SUBSET_OF=<exp> (optional)     instead of recovering, take image ids 0..IPC-1 of every class of
#                                  the larger set <exp> (each image id is optimised independently,
#                                  so this equals a separate recover with --ipc-end IPC)
#   RELABEL_TEACHERS=(...) RELABEL_ONLINE(0|1) RELABEL_EPOCHS RELABEL_MIN_SCALE BS
#   VAL_EPOCHS VAL_SIMPLE(0|1)
#   declare -A LR_ETA=([ResNet18]="lr eta" ...)   students and their AdamW lr / eta
#
# Environment knobs:
#   GPU=0                         GPU to use
#   STAGES="recover relabel validate"
#   STUDENTS="ResNet18 ResNet50 ResNet101"   (default: every key of LR_ETA)
#   SEEDS="0"                     student seeds
#   WANDB=0                       1: log validate runs to wandb (project SODA)

set -e
set -o pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${SODA_CONFIG:-$ROOT/config.sh}"

GPU=${GPU:-0}
STAGES=${STAGES:-"recover relabel validate"}
SEEDS=${SEEDS:-0}
STUDENTS=${STUDENTS:-"${!LR_ETA[*]}"}

SYN_BASE=$Main_Data_Path/generated_data/syn_data/$DATASET
SYN_DATA=$SYN_BASE/$EXP
FKD_PATH=$Main_Data_Path/generated_data/new_labels/$DATASET/$EXP
FKD_ACTUAL=${FKD_PATH}_bs${BS}_ipc${IPC}
VAL_OUTPUT=$Main_Data_Path/generated_data/validate_output
LOG_DIR=$ROOT/logs/$DATASET
mkdir -p "$LOG_DIR"

count_imgs() { (find "$1" -type f -name '*.png' 2>/dev/null || true) | wc -l; }
has_stage() { [[ " $STAGES " == *" $1 "* ]]; }

echo "=== SODA $DATASET ipc=$IPC exp=$EXP gpu=$GPU stages=[$STAGES] ==="

# ---------------------------------------------------------------- recover
if has_stage recover; then
    if [ "$(count_imgs "$SYN_DATA")" -ge $((NCLS * IPC)) ]; then
        echo "--- recover: $SYN_DATA already has $((NCLS * IPC)) images, skipped"
    elif [ -n "$SUBSET_OF" ]; then
        SRC=$SYN_BASE/$SUBSET_OF
        echo "--- recover: ids 000-$(printf '%03d' $((IPC - 1))) of $SRC -> $SYN_DATA"
        for d in "$SRC"/new*; do
            mkdir -p "$SYN_DATA/$(basename "$d")"
            for ((k = 0; k < IPC; k++)); do
                cp "$d"/class*_id$(printf '%03d' $k).png "$SYN_DATA/$(basename "$d")/"
            done
        done
    else
        echo "--- recover -> $SYN_DATA"
        CUDA_VISIBLE_DEVICES=$GPU python -u "$ROOT/recover/recover.py" \
            --exp-name        "$EXP" \
            --dataset-name    "$DATASET" \
            --syn-data-path   "$SYN_BASE" \
            --patch-dir       "$patch_dir/$DATASET" \
            --ipc-start       0 \
            --ipc-end         "$IPC" \
            --store-best-images \
            "${RECOVER_ARGS[@]}" \
            2>&1 | tee "$LOG_DIR/${EXP}_recover.log"
    fi
    N=$(count_imgs "$SYN_DATA")
    [ "$N" -eq $((NCLS * IPC)) ] || { echo "[ERROR] $SYN_DATA has $N images, expected $((NCLS * IPC))"; exit 1; }
fi

# ---------------------------------------------------------------- relabel
if has_stage relabel; then
    if [ -f "$FKD_ACTUAL/.done" ]; then
        echo "--- relabel: $FKD_ACTUAL already done, skipped"
    else
        echo "--- relabel -> $FKD_ACTUAL"
        ONLINE_FLAG=()
        [ "$RELABEL_ONLINE" = "1" ] && ONLINE_FLAG=(--online)
        CUDA_VISIBLE_DEVICES=$GPU python -u "$ROOT/relabel/relabel.py" \
            --syn-data-path   "$SYN_DATA" \
            --fkd-path        "$FKD_PATH" \
            --dataset-name    "$DATASET" \
            --model-choice    "${RELABEL_TEACHERS[@]}" \
            "${ONLINE_FLAG[@]}" \
            --eval-mode       F \
            --epochs          "$RELABEL_EPOCHS" \
            --min-scale-crops "$RELABEL_MIN_SCALE" \
            --max-scale-crops 1 \
            --use-fp16 \
            --fkd-seed        42 \
            --mix-type        cutmix \
            -b                "$BS" \
            -j                10 \
            2>&1 | tee "$LOG_DIR/${EXP}_relabel.log"
        touch "$FKD_ACTUAL/.done"
    fi
fi

# ---------------------------------------------------------------- validate
if has_stage validate; then
    SIMPLE_FLAG=()
    [ "$VAL_SIMPLE" = "1" ] && SIMPLE_FLAG=(--simple)
    WANDB_FLAG=()
    [ "${WANDB:-0}" = "1" ] && WANDB_FLAG=(--wandb --wandb-project SODA)
    for MODEL in $STUDENTS; do
        [ -n "${LR_ETA[$MODEL]}" ] || { echo "[ERROR] no lr/eta for student $MODEL"; exit 1; }
        read -r LR ETA <<< "${LR_ETA[$MODEL]}"
        for SEED in $SEEDS; do
            NAME="${EXP}_${MODEL}_lr${LR}_eta${ETA}_seed${SEED}"
            echo "--- validate $MODEL lr=$LR eta=$ETA seed=$SEED -> $LOG_DIR/${NAME}.log"
            CUDA_VISIBLE_DEVICES=$GPU python -u "$ROOT/validate/train_fkd.py" \
                --model              "$MODEL" \
                --ipc                "$IPC" \
                --seed               "$SEED" \
                --exp-name           "$NAME" \
                --original-data-path "$SYN_DATA" \
                --fkd-path           "$FKD_ACTUAL" \
                --output-dir         "$VAL_OUTPUT" \
                --dataset-name       "$DATASET" \
                --batch-size         "$BS" \
                --epochs             "$VAL_EPOCHS" \
                --gradient-accumulation-steps 1 \
                --mix-type           cutmix \
                --cos \
                -T                   20 \
                -j                   4 \
                --adamw-lr           "$LR" \
                --eta                "$ETA" \
                --val-dir            "$val_dir/$DATASET" \
                "${SIMPLE_FLAG[@]}" \
                "${WANDB_FLAG[@]}" \
                > "$LOG_DIR/${NAME}.log" 2>&1
            echo "    best top-1: $(grep 'TEST Iter' "$LOG_DIR/${NAME}.log" \
                | awk -F'Top-1 err = ' '{split($2, a, ","); acc = 100 - a[1]; if (acc > b) b = acc} END {printf "%.2f", b}')"
        done
    done
fi
echo "=== done: $DATASET ipc=$IPC ==="
