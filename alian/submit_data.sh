#!/bin/bash

#SBATCH --job-name=data
#SBATCH --partition=std
#SBATCH --output=/home/youqi/temp/%A_%a.out
#SBATCH --error=/home/youqi/temp/%A_%a.err
#SBATCH --array=0-122
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=2G
#SBATCH --time=05:00:00
set -euo pipefail

FILE_LIST=list/OO_fix.txt
CONFIG=config/data.yaml
ANALYSIS_CODE=analysis/test/data.py
OUTPUT_DIR=/rstorage/youqi/$SLURM_ARRAY_JOB_ID

if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then
    mkdir -p "$OUTPUT_DIR"
    cp submit_data.sh "$OUTPUT_DIR"
    cp "$CONFIG" "$OUTPUT_DIR"
    cp "$ANALYSIS_CODE" "$OUTPUT_DIR"
    cp analysis/base/eec_utils.py "$OUTPUT_DIR" # shared SD/EEC code (SubjetEECMixin)
fi

TEMP_DIR=/scratch/u/youqi/$SLURM_ARRAY_JOB_ID/$SLURM_ARRAY_TASK_ID
OUTPUT_DIR=/rstorage/youqi/$SLURM_ARRAY_JOB_ID/$SLURM_ARRAY_TASK_ID
mkdir -p "$TEMP_DIR"
mkdir -p "$OUTPUT_DIR"

FILE_ID=$(( SLURM_ARRAY_TASK_ID + 1 ))
FILE=$(sed -n "${FILE_ID}p" "$FILE_LIST")
# Reuse an input copy left on this node's scratch by an earlier job that used
# the same FILE_LIST (same task ID -> same file). Only a copy with the same size
# as the original counts, so a partial copy is ignored.
REUSE_JOB_IDS="2057389 2060437 2060549"
FILE_SIZE=$(stat -c %s "$FILE")
INPUT=""
for OLD_JOB_ID in $REUSE_JOB_IDS; do
    OLD_INPUT=/scratch/u/youqi/$OLD_JOB_ID/$SLURM_ARRAY_TASK_ID/$(basename "$FILE")
    if [ -f "$OLD_INPUT" ] && [ "$(stat -c %s "$OLD_INPUT")" -eq "$FILE_SIZE" ]; then
        INPUT=$OLD_INPUT
        echo "Reusing input from job $OLD_JOB_ID on $(hostname): $INPUT"
        break
    fi
done
if [ -z "$INPUT" ]; then
    echo "No reusable input on $(hostname), copying $FILE"
    cp "$FILE" "$TEMP_DIR/."
    INPUT=$TEMP_DIR/$(basename "$FILE")
fi
echo "srun python \"$ANALYSIS_CODE\" -c \"$CONFIG\" -i \"$INPUT\" -o \"$TEMP_DIR/out.root\" -t config/run3_tstruct.yaml"
srun python "$ANALYSIS_CODE" -c "$CONFIG" -i "$INPUT" -o "$TEMP_DIR/out.root" -t config/run3_tstruct.yaml
cp "$TEMP_DIR/out.root" "$OUTPUT_DIR/."