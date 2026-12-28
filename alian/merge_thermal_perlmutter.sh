#!/bin/bash
# For Perlmutter (NERSC). Merges the output of submit_thermal_perlmutter.sh. Run it on a login node:
#   bash merge_thermal_perlmutter.sh <job ID>
# Writes in the job folder:
#   AnalysisResultsHalf0.root, AnalysisResultsHalf1.root   closure test: response from one, pseudo-data from the other
#   AnalysisResultsFinal.root                              both halves, for the other plots

set -euo pipefail

if [ $# -ne 1 ]; then
    echo "Usage: bash merge_thermal_perlmutter.sh <job ID>" >&2
    exit 1
fi
JOB_DIR=/global/cfs/projectdirs/alice/alicepro/hiccup/rstorage/alice/AnalysisResults/youqi/$1
N_FILES=$(grep -c . "$JOB_DIR/MC_pp_anchored_OO_HYL_split.txt")

# a missing file would make the two halves different, so stop instead of merging the rest
MISSING=0
for half in 0 1; do
    for (( i=0; i<N_FILES; i++ )); do
        if [ ! -s "$JOB_DIR/half$half/$i/out.root" ]; then
            echo "Missing: half$half/$i/out.root" >&2
            MISSING=1
        fi
    done
done
if [ "$MISSING" -ne 0 ]; then
    echo "Nothing merged. Rerun the missing ones: bash submit_thermal_perlmutter.sh $1" >&2
    exit 1
fi

for half in 0 1; do
    FILES=()
    for (( i=0; i<N_FILES; i++ )); do
        FILES+=("$JOB_DIR/half$half/$i/out.root")
    done
    echo "Merging half $half: ${#FILES[@]} files"
    hadd -f "$JOB_DIR/AnalysisResultsHalf$half.root" "${FILES[@]}"
done
hadd -f "$JOB_DIR/AnalysisResultsFinal.root" "$JOB_DIR/AnalysisResultsHalf0.root" "$JOB_DIR/AnalysisResultsHalf1.root"
