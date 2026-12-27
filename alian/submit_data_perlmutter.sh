#!/bin/bash
# For Perlmutter (NERSC). The Hiccup version is submit_data.sh.

#SBATCH --qos=shared
#SBATCH --constraint=cpu
#SBATCH --account=alice
#SBATCH --job-name=data
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=5
#SBATCH --time=08:00:00
#SBATCH --array=0-32
#SBATCH --output=/global/cfs/projectdirs/alice/alicepro/hiccup/rstorage/alice/AnalysisResults/youqi/slurm-%A_%a.out
#SBATCH --error=/global/cfs/projectdirs/alice/alicepro/hiccup/rstorage/alice/AnalysisResults/youqi/slurm-%A_%a.err
#SBATCH --mem=4G

source /global/cfs/cdirs/alice/youqi/setup.sh
set -euo pipefail

FILE_LIST=list/OO_mb.txt
CONFIG=config/data.yaml
ANALYSIS_CODE=analysis/test/data.py
JOB_DIR=/global/cfs/projectdirs/alice/alicepro/hiccup/rstorage/alice/AnalysisResults/youqi/$SLURM_ARRAY_JOB_ID
OUTPUT_DIR=$JOB_DIR/$SLURM_ARRAY_TASK_ID
mkdir -p "$JOB_DIR"
mkdir -p "$OUTPUT_DIR"

if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then
    cp submit_data_perlmutter.sh "$FILE_LIST" "$CONFIG" "$ANALYSIS_CODE" analysis/base/eec_utils.py "$JOB_DIR"
fi

FILE_ID=$(( SLURM_ARRAY_TASK_ID + 1 ))
INPUT=$(sed -n "${FILE_ID}p" "$FILE_LIST")
if [ ! -f "$INPUT" ]; then
    echo "Input file for task $SLURM_ARRAY_TASK_ID not found: '$INPUT'" >&2
    exit 1
fi

echo "srun python \"$ANALYSIS_CODE\" -c \"$CONFIG\" -i \"$INPUT\" -o \"$OUTPUT_DIR/out.root\" -t config/run3_tstruct.yaml"
srun python "$ANALYSIS_CODE" -c "$CONFIG" -i "$INPUT" -o "$OUTPUT_DIR/out.root" -t config/run3_tstruct.yaml
