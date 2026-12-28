#!/bin/bash
# For Perlmutter (NERSC). Thermal closure test; the OO embedding is submit_embed_perlmutter.sh.
#
# Embeds every file of FILE_LIST_PP into the toy thermal background (no OO files), all in
# parallel on one whole node, two processes per file: --half 0 (even pp events) and
# --half 1 (odd pp events), so that the response and the pseudo-data can come from
# different events of the same runs. Output: <job ID>/half<0 or 1>/<file index>/out.root
# Afterwards: bash merge_thermal_perlmutter.sh <job ID>
# Start it from alian/alian, in either of two ways:
#   interactive:  salloc -N 1 -C cpu -q interactive -A alice -t 4:00:00
#                 bash submit_thermal_perlmutter.sh
#   batch:        sbatch submit_thermal_perlmutter.sh
# To redo only the unfinished files of an earlier run, add its job ID:
#                 bash submit_thermal_perlmutter.sh <job ID>

#SBATCH --qos=regular
#SBATCH --constraint=cpu
#SBATCH --account=alice
#SBATCH --job-name=thermal
#SBATCH --nodes=1
#SBATCH --time=08:00:00
#SBATCH --output=/global/cfs/projectdirs/alice/alicepro/hiccup/rstorage/alice/AnalysisResults/youqi/slurm-%j.out
#SBATCH --error=/global/cfs/projectdirs/alice/alicepro/hiccup/rstorage/alice/AnalysisResults/youqi/slurm-%j.err

if [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "Not inside a SLURM job. Use salloc or sbatch, see the top of this script." >&2
    exit 1
fi

source /global/cfs/cdirs/alice/youqi/setup.sh
set -euo pipefail

FILE_LIST_PP=list/MC_pp_anchored_OO_HYL_split.txt
CONFIG=config/embed_thermal.yaml
ANALYSIS_CODE=analysis/test/embed_cs.py
JOB_DIR=/global/cfs/projectdirs/alice/alicepro/hiccup/rstorage/alice/AnalysisResults/youqi/${1:-$SLURM_JOB_ID}
if [ $# -gt 0 ] && [ ! -d "$JOB_DIR" ]; then
    echo "No earlier run found: $JOB_DIR" >&2
    exit 1
fi
mkdir -p "$JOB_DIR"
cp submit_thermal_perlmutter.sh "$FILE_LIST_PP" "$CONFIG" "$ANALYSIS_CODE" analysis/base/eec_utils.py analysis/base/thermal_generator.py "$JOB_DIR"

# one thread per process, since many run at once
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# Ctrl+C or the end of the job also stops the background processes
trap 'echo "Stopped"; for p in $(jobs -p); do pkill -P "$p" || true; done; exit 1' INT TERM

run_file() {
    local input_pp=$1 half=$2 output_dir=$3
    # out.root only appears once the analysis has succeeded; -u shows progress in log.txt live
    python -u "$ANALYSIS_CODE" -c "$CONFIG" -i1 "$input_pp" --half "$half" -o "$output_dir/partial.root" \
        > "$output_dir/log.txt" 2>&1 \
        && mv "$output_dir/partial.root" "$output_dir/out.root"
}

mapfile -t INPUTS_PP < "$FILE_LIST_PP"
echo "$(date): ${#INPUTS_PP[@]} files, 2 halves each, output in $JOB_DIR"

FAILED=()
declare -A PIDS
for i in "${!INPUTS_PP[@]}"; do
    if [ ! -f "${INPUTS_PP[$i]}" ]; then
        echo "$i: input file not found: '${INPUTS_PP[$i]}'" >&2
        FAILED+=("half0/$i" "half1/$i")
        continue
    fi
    for half in 0 1; do
        TASK=half$half/$i
        mkdir -p "$JOB_DIR/$TASK"
        if [ -f "$JOB_DIR/$TASK/out.root" ]; then
            echo "$TASK: already done, skipped"
        else
            run_file "${INPUTS_PP[$i]}" "$half" "$JOB_DIR/$TASK" &
            PIDS[$TASK]=$!
        fi
    done
done
echo "Started ${#PIDS[@]} processes. Progress of the first one: tail -f $JOB_DIR/half0/0/log.txt"

for TASK in "${!PIDS[@]}"; do
    if wait "${PIDS[$TASK]}"; then
        echo "$(date): $TASK done"
    else
        echo "$(date): $TASK FAILED, see $JOB_DIR/$TASK/log.txt" >&2
        FAILED+=("$TASK")
    fi
done

if [ ${#FAILED[@]} -gt 0 ]; then
    echo "${#FAILED[@]} of $((2 * ${#INPUTS_PP[@]})) tasks failed: ${FAILED[*]}" >&2
    exit 1
fi
echo "All $((2 * ${#INPUTS_PP[@]})) tasks done"
