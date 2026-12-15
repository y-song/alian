#!/bin/bash

#SBATCH --job-name=embed
#SBATCH --partition=std
#SBATCH --output=/home/youqi/temp/%A_%a.out
#SBATCH --error=/home/youqi/temp/%A_%a.err
#SBATCH --array=0-32
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=5G
#SBATCH --time=08:00:00

FILE_LIST_PP=list/MC_pp_anchored_OO_HYL_split.txt
FILE_LIST_OO=list/OO_mb.txt
CONFIG=config/embed_cs.yaml
ANALYSIS_CODE=analysis/test/embed_cs.py
OUTPUT_DIR=/rstorage/youqi/$SLURM_ARRAY_JOB_ID
if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then
    mkdir -p "$OUTPUT_DIR"
    cp submit_embed.sh "$OUTPUT_DIR"
    cp "$CONFIG" "$OUTPUT_DIR"
    cp "$ANALYSIS_CODE" "$OUTPUT_DIR"
    cp analysis/base/eec_utils.py "$OUTPUT_DIR"
fi

TEMP_DIR=/scratch/u/youqi/$SLURM_ARRAY_JOB_ID/$SLURM_ARRAY_TASK_ID
OUTPUT_DIR=/rstorage/youqi/$SLURM_ARRAY_JOB_ID/$SLURM_ARRAY_TASK_ID
mkdir -p "$TEMP_DIR"
mkdir -p "$OUTPUT_DIR"

FILE_ID=$(( SLURM_ARRAY_TASK_ID + 1 ))
FILE_PP=$(sed -n "${FILE_ID}p" "$FILE_LIST_PP")
FILE_OO=$(sed -n "${FILE_ID}p" "$FILE_LIST_OO")
# Reuse input copies left on this node's scratch by earlier jobs that used the
# same FILE_LIST_PP and FILE_LIST_OO (same task ID -> same files). Only a copy with
# the same size as the original counts, so a partial copy is ignored. Basenames
# are not unique across lists (all OO files are BerkeleyTree.root), so list only
# jobs with the same lists here.
REUSE_JOB_IDS="2067336 2067180 2036369 2036234"
# Print the path of a reusable copy of $1, or copy it to TEMP_DIR and print that path.
find_input() {
    local file=$1
    local file_size
    file_size=$(stat -c %s "$file")
    local old_job_id old_input
    for old_job_id in $REUSE_JOB_IDS; do
        old_input=/scratch/u/youqi/$old_job_id/$SLURM_ARRAY_TASK_ID/$(basename "$file")
        if [ -f "$old_input" ] && [ "$(stat -c %s "$old_input")" -eq "$file_size" ]; then
            echo "Reusing input from job $old_job_id on $(hostname): $old_input" >&2
            echo "$old_input"
            return
        fi
    done
    echo "No reusable input on $(hostname), copying $file" >&2
    cp "$file" "$TEMP_DIR/."
    echo "$TEMP_DIR/$(basename "$file")"
}
INPUT_PP=$(find_input "$FILE_PP")
INPUT_OO=$(find_input "$FILE_OO")
echo "srun python \"$ANALYSIS_CODE\" -c \"$CONFIG\" -i1 \"$INPUT_PP\" -i2 \"$INPUT_OO\" -o \"$TEMP_DIR/out.root\""
srun python "$ANALYSIS_CODE" -c "$CONFIG" -i1 "$INPUT_PP" -i2 "$INPUT_OO" -o "$TEMP_DIR/out.root"
cp "$TEMP_DIR/out.root" "$OUTPUT_DIR/."