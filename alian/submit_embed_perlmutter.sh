#!/bin/bash
# For Perlmutter (NERSC). The Hiccup version is submit_embed.sh.
#
# Embeds file i of FILE_LIST_PP into file i of FILE_LIST_OO, all in parallel on one
# whole node, one process per pair of files.
# Start it from alian/alian, in either of two ways:
#   interactive:  salloc -N 1 -C cpu -q interactive -A alice -t 4:00:00
#                 bash submit_embed_perlmutter.sh
#   batch:        sbatch submit_embed_perlmutter.sh
# To redo only the unfinished files of an earlier run, add its job ID:
#                 bash submit_embed_perlmutter.sh <job ID>

#SBATCH --qos=regular
#SBATCH --constraint=cpu
#SBATCH --account=alice
#SBATCH --job-name=embed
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
FILE_LIST_OO=list/OO_mb.txt
CONFIG=config/embed_cs.yaml
ANALYSIS_CODE=analysis/test/embed_cs.py
JOB_DIR=/global/cfs/projectdirs/alice/alicepro/hiccup/rstorage/alice/AnalysisResults/youqi/${1:-$SLURM_JOB_ID}
if [ $# -gt 0 ] && [ ! -d "$JOB_DIR" ]; then
    echo "No earlier run found: $JOB_DIR" >&2
    exit 1
fi
mkdir -p "$JOB_DIR"
cp submit_embed_perlmutter.sh "$FILE_LIST_PP" "$FILE_LIST_OO" "$CONFIG" "$ANALYSIS_CODE" analysis/base/eec_utils.py "$JOB_DIR"

# one thread per process, since many run at once
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# Ctrl+C or the end of the job also stops the background processes
trap 'echo "Stopped"; for p in $(jobs -p); do pkill -P "$p" || true; done; exit 1' INT TERM

run_file() {
    local input_pp=$1 input_oo=$2 output_dir=$3
    # out.root only appears once the analysis has succeeded; -u shows progress in log.txt live
    python -u "$ANALYSIS_CODE" -c "$CONFIG" -i1 "$input_pp" -i2 "$input_oo" -o "$output_dir/partial.root" \
        > "$output_dir/log.txt" 2>&1 \
        && mv "$output_dir/partial.root" "$output_dir/out.root"
}

mapfile -t INPUTS_PP < "$FILE_LIST_PP"
mapfile -t INPUTS_OO < "$FILE_LIST_OO"
if [ ${#INPUTS_PP[@]} -ne ${#INPUTS_OO[@]} ]; then
    echo "Different number of files: ${#INPUTS_PP[@]} pp, ${#INPUTS_OO[@]} OO" >&2
    exit 1
fi
echo "$(date): ${#INPUTS_PP[@]} files, output in $JOB_DIR"

FAILED=()
declare -A PIDS
for i in "${!INPUTS_PP[@]}"; do
    OUTPUT_DIR=$JOB_DIR/$i
    mkdir -p "$OUTPUT_DIR"
    if [ -f "$OUTPUT_DIR/out.root" ]; then
        echo "$i: already done, skipped"
    elif [ ! -f "${INPUTS_PP[$i]}" ] || [ ! -f "${INPUTS_OO[$i]}" ]; then
        echo "$i: input file not found: '${INPUTS_PP[$i]}' or '${INPUTS_OO[$i]}'" >&2
        FAILED+=("$i")
    else
        run_file "${INPUTS_PP[$i]}" "${INPUTS_OO[$i]}" "$OUTPUT_DIR" &
        PIDS[$i]=$!
    fi
done
echo "Started ${#PIDS[@]} processes. Progress of file 0: tail -f $JOB_DIR/0/log.txt"

for i in "${!INPUTS_PP[@]}"; do
    [ -n "${PIDS[$i]:-}" ] || continue
    if wait "${PIDS[$i]}"; then
        echo "$(date): $i done"
    else
        echo "$(date): $i FAILED, see $JOB_DIR/$i/log.txt" >&2
        FAILED+=("$i")
    fi
done

if [ ${#FAILED[@]} -gt 0 ]; then
    echo "${#FAILED[@]} of ${#INPUTS_PP[@]} files failed: ${FAILED[*]}" >&2
    exit 1
fi
echo "All ${#INPUTS_PP[@]} files done"
