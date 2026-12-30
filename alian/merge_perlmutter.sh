#! /bin/bash
# For Perlmutter (NERSC). The Hiccup version is merge.sh.

JOB_ID=64040828
N_TASKS=33   # array 0-32 in submit_embed.sh, array 0-122 in submit_data.sh


JOB_DIR=/global/cfs/projectdirs/alice/alicepro/hiccup/rstorage/alice/AnalysisResults/youqi/$JOB_ID

FILES=()
for (( i=0; i<N_TASKS; i++ )); do
    f=$JOB_DIR/$i/out.root
    if [ -f "$f" ] && [ "$(stat -c %s "$f")" -gt 500 ]; then
        FILES+=("$f")
    else
        echo "WARNING: missing or empty: $f" >&2
    fi
done
echo "Merging ${#FILES[@]} / $N_TASKS files"

hadd -f "$JOB_DIR/AnalysisResultsFinal.root" "${FILES[@]}"
