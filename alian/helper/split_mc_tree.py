#!/usr/bin/env python
"""
Split the trees produced by Tucker (fXxx branch names, C-style arrays, e.g. LHC26b6_HYL) into
smaller files in the format of the trees produced by Vassu (track_pt, truth_pt, ... as std::vector), so they
can be read with config/mc_tstruct.yaml.

Each input file is split into ceil(n_entries / max_events) equal contiguous entry ranges.
Outputs are OUTPUT_DIR/combined<k>.root, k = 1, 2, ... in input order, and their paths
are written to OUTPUT_LIST.

Example usage (from alian/alian, after `cd ~ && source setup.sh`):
python helper/split_mc_tree.py -i /rstorage/alice/run3/mc_central/LHC26b6_HYL/BerkeleyTrees/tree_list.txt -d /rstorage/youqi/MC_pp_anchored_OO_HYL_split -l list/MC_pp_anchored_OO_HYL_split.txt
python helper/split_mc_tree.py -i /global/cfs/projectdirs/alice/alicepro/hiccup/rstorage/alice/run3/mc_central/LHC26b6_HYL/BerkeleyTrees/tree_list.t
xt -d /global/cfs/projectdirs/alice/alicepro/hiccup/rstorage/alice/AnalysisResults/youqi/MC_pp_anchored_OO_HYL_split -l list/MC_pp_anchored_OO_HYL_split.txt
"""

import argparse
import math
import os

import ROOT

TREE = "eventTree"

# new name: old name
SCALARS = {
    "run_number": "fRunNumber",
    "vtx_z": "fVtxZ",
    "weight": "fWeight",
    "ptHat": "fPtHat",
    "multiplicity": "fMultiplicity",
    "event_sel": "fEventSel",
    "occupancy": "fOccupancy",
    "rct": "fRct",
}
ARRAYS = {
    "track_pt": "fDetPt",
    "track_eta": "fDetEta",
    "track_phi": "fDetPhi",
    "track_sel": "fDetTrackSel",
    "track_mcid": "fDetMcId",
    "truth_pt": "fGenPt",
    "truth_eta": "fGenEta",
    "truth_phi": "fGenPhi",
    "truth_e": "fGenE",
    "truth_charge": "fGenCharge",
    "truth_mcid": "fGenMcId",
    "pdg": "fPdgId",
}

ROOT.gInterpreter.Declare("""
template <typename T>
std::vector<T> split_mc_tree_to_vector(const ROOT::RVec<T> &v)
{
    return std::vector<T>(v.begin(), v.end());
}
""")


def read_list(path):
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def n_entries(path):
    f = ROOT.TFile.Open(path)
    n = f.Get(TREE).GetEntries()
    f.Close()
    return n


def split_range(in_file, start, stop, out_file):
    """Write entries [start, stop) of in_file to out_file with the old branch names."""
    df = ROOT.RDataFrame(TREE, in_file).Range(start, stop)
    for new, old in SCALARS.items():
        df = df.Define(new, old)
    for new, old in ARRAYS.items():
        df = df.Define(new, f"split_mc_tree_to_vector({old})")
    df.Snapshot(TREE, out_file, list(SCALARS) + list(ARRAYS))


def main():
    parser = argparse.ArgumentParser(description="Split converter MC trees into old-format alian MC files.")
    parser.add_argument('-i', '--input-list', required=True, help="List of converter MC files.")
    parser.add_argument('-d', '--output-dir', required=True, help="Directory for combined<k>.root.")
    parser.add_argument('-l', '--output-list', required=True, help="List file to write the output paths to.")
    parser.add_argument('--max-events', type=int, default=1_000_000, help="Max entries per output file.")
    args = parser.parse_args()

    in_files = read_list(args.input_list)
    os.makedirs(args.output_dir, exist_ok=True)

    jobs = []
    total_in = 0
    for in_file in in_files:
        n = n_entries(in_file)
        total_in += n
        n_chunks = math.ceil(n / args.max_events)
        edges = [round(i * n / n_chunks) for i in range(n_chunks + 1)]
        jobs += [(in_file, start, stop) for start, stop in zip(edges[:-1], edges[1:])]
        print(f"{in_file}: {n} entries -> {n_chunks} files")

    out_files = []
    total_out = 0
    for k, (in_file, start, stop) in enumerate(jobs, start=1):
        out_file = os.path.join(args.output_dir, f"combined{k}.root")
        print(f"[{k}/{len(jobs)}] {in_file} [{start}, {stop}) -> {out_file}", flush=True)
        split_range(in_file, start, stop, out_file)
        n_out = n_entries(out_file)
        if n_out != stop - start:
            raise RuntimeError(f"{out_file} has {n_out} entries, expected {stop - start}")
        total_out += n_out
        out_files.append(out_file)

    with open(args.output_list, 'w') as f:
        f.write("\n".join(out_files) + "\n")
    print(f"Wrote {len(out_files)} files ({total_out} of {total_in} entries) and {args.output_list}.")
    if total_out != total_in:
        raise RuntimeError("Entry counts differ between input and output.")


if __name__ == '__main__':
    main()
