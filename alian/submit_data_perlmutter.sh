#!/bin/bash
# For Perlmutter (NERSC). The Hiccup version is submit_data.sh.
#
# Runs all files in FILE_LIST in parallel on one whole node, one process per file.
# Start it from alian/alian, in either of two ways:
#   interactive:  salloc -N 1 -C cpu -q interactive -A alice -t 4:00:00
#                 bash submit_data_perlmutter.sh
#   batch:        sbatch submit_data_perlmutter.sh
# To redo only the unfinished files of an earlier run, add its job ID:
#                 bash submit_data_perlmutter.sh <job ID>

#SBATCH --qos=regular
#SBATCH --constraint=cpu
#SBATCH --account=alice
#SBATCH --job-name=data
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

FILE_LIST=list/OO_fix.txt
CONFIG=config/data.yaml
ANALYSIS_CODE=analysis/test/data.py
JOB_DIR=/global/cfs/projectdirs/alice/alicepro/hiccup/rstorage/alice/AnalysisResults/youqi/${1:-$SLURM_JOB_ID}
if [ $# -gt 0 ] && [ ! -d "$JOB_DIR" ]; then
    echo "No earlier run found: $JOB_DIR" >&2
    exit 1
fi
mkdir -p "$JOB_DIR"
cp submit_data_perlmutter.sh "$FILE_LIST" "$CONFIG" "$ANALYSIS_CODE" analysis/base/eec_utils.py "$JOB_DIR"

# one thread per process, since many run at once
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# Ctrl+C or the end of the job also stops the background processes
trap 'echo "Stopped"; for p in $(jobs -p); do pkill -P "$p" || true; done; exit 1' INT TERM

run_file() {
    local input=$1 output_dir=$2
    # out.root only appears once the analysis has succeeded
    python "$ANALYSIS_CODE" -c "$CONFIG" -i "$input" -o "$output_dir/partial.root" -t config/run3_tstruct.yaml \
        > "$output_dir/log.txt" 2>&1 \
        && mv "$output_dir/partial.root" "$output_dir/out.root"
}

mapfile -t INPUTS < "$FILE_LIST"
echo "$(date): ${#INPUTS[@]} files, output in $JOB_DIR"

FAILED=()
declare -A PIDS
for i in "${!INPUTS[@]}"; do
    OUTPUT_DIR=$JOB_DIR/$i
    mkdir -p "$OUTPUT_DIR"
    if [ -f "$OUTPUT_DIR/out.root" ]; then
        echo "$i: already done, skipped"
    elif [ ! -f "${INPUTS[$i]}" ]; then
        echo "$i: input file not found: '${INPUTS[$i]}'" >&2
        FAILED+=("$i")
    else
        run_file "${INPUTS[$i]}" "$OUTPUT_DIR" &
        PIDS[$i]=$!
    fi
done
echo "Started ${#PIDS[@]} processes. Progress of file 0: tail -f $JOB_DIR/0/log.txt"

for i in "${!INPUTS[@]}"; do
    [ -n "${PIDS[$i]:-}" ] || continue
    if wait "${PIDS[$i]}"; then
        echo "$(date): $i done"
    else
        echo "$(date): $i FAILED, see $JOB_DIR/$i/log.txt" >&2
        FAILED+=("$i")
    fi
done

if [ ${#FAILED[@]} -gt 0 ]; then
    echo "${#FAILED[@]} of ${#INPUTS[@]} files failed: ${FAILED[*]}" >&2
    exit 1
fi
echo "All ${#INPUTS[@]} files done"
