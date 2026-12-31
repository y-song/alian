#!/usr/bin/env python3
"""Relative statistical uncertainties of the subjet EEC observables (full statistics).

Adapted from Beatrice's PlotStatUncertainties.py to read the merged alian
data.py output, /rstorage/youqi/<jobid>/AnalysisResultsFinal.root. Jets are
binned in the constituent-subtracted groomed jet pT (pT,g^sub):
  data_eec_aa, data_eec_bb, data_eec_ab   2D (pT,g^sub, R_L), projected onto R_L
                                          per pT,g^sub bin and rebinned to
                                          RL_EDGES (24 log bins, 0.01-1)
  sub_pTg                                 N_jets per pT,g^sub bin (same SD and
                                          pT,g > pt_min_jet selection as the EECs)
data_eec_ab is brought to her A x B convention (both orientations): scaled by 2 for
older files, which hold one orientation (told apart by the histogram title). Relative uncertainties don't change.
Jet R and z_cut in the titles come from the data.yaml copied into the job directory.

The stored per-bin errors are sqrt(sum w^2) (weighted-count errors). The 1/N_jets
normalization of the EEC adds a common, fully correlated term ~1/sqrt(N_jets); it
is reported separately in the summary (it shifts all bins together and does not
affect shape comparisons).

Purpose: check whether the limited pp statistics would give the dominant
uncertainty when comparing with OO. Pass several job IDs with --jobid (the first
one is plotted). With more than one, the script computes, for every pT bin and
component, f* = (relerr_A / relerr_B)^2: the fraction of dataset B's statistics
at which B's uncertainty would equal A's full-statistics uncertainty.

Example usage (from alian/alian, yasp venv; needs uproot, matplotlib and yaml, no PyROOT):
    python plot/PlotStatUncertainties.py --jobid 2060549
Outputs go to output/stat_uncertainties/<jobid>/ (change with --outdir).
"""

import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import uproot
import yaml

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

JOB_DIR_TEMPLATE = "/rstorage/youqi/{jobid}"
INPUT_FILE = "AnalysisResultsFinal.root"
CONFIG_FILE = "data.yaml"

COMPONENTS = ["AA", "BB", "AB"]
COMPONENT_HISTS = {"AA": "data_eec_aa", "BB": "data_eec_bb", "AB": "data_eec_ab"}
NJETS_HIST = "sub_pTg"
COMPONENT_LABELS = {"AA": "A$\\times$A", "BB": "B$\\times$B", "AB": "A$\\times$B"}
COMPONENT_LABELS_PLAIN = {"AA": "AxA", "BB": "BxB", "AB": "AxB"}
# Fixed component colors, matching the PlotDataHists.py conventions
COMPONENT_COLORS = {"AA": "#1f77b4", "BB": "#ff7f0e", "AB": "#2ca02c"}

# pT,g^sub bins; the edges must be edges of the jet_pT axis in data.yaml
JET_PT_BINS = [(20, 40), (40, 60), (60, 80), (80, 100), (100, 120), (120, 150), (150, 200)]

# R_L binning after rebinning; the edges must be edges of the RL axis in data.yaml
RL_EDGES = np.logspace(-2, 0, 25)

# R_L window used for the per-bin summary numbers
RL_SUMMARY_LO, RL_SUMMARY_HI = 0.05, 1.0
# R_L region greyed out in the rel-uncertainty plots
RL_SHADE_LO, RL_SHADE_HI = 0.4, None


# ---------------------------------------------------------------------------
# Histogram access
# ---------------------------------------------------------------------------

def ptrange_token(jetpt):
    return f"pTg{jetpt[0]}_{jetpt[1]}"


def edge_indices(src_edges, edges, what):
    """Indices of `edges` in `src_edges`. Warns when an edge is not a source edge
    (the nearest source edge is used instead)."""
    idx = []
    for x in edges:
        i = int(np.argmin(np.abs(src_edges - x)))
        if not np.isclose(src_edges[i], x, rtol=1e-6, atol=0):
            print(f"WARNING: {what} edge {x:g} is not a source bin edge; using {src_edges[i]:g}")
        idx.append(i)
    return idx


def component_scale(f, comp):
    """2 for AB in files from before 12/30/26 (one orientation), otherwise 1; same rule as eec_ab_scale.h."""
    name = COMPONENT_HISTS[comp]
    if comp != "AB" or name not in f:
        return 1.0
    return 1.0 if "both orders" in f[name].title else 2.0


def read_hist(f, name, jetpt, scale=1.0):
    """Project the 2D (pT,g, R_L) histogram onto R_L for pT,g in jetpt and rebin
    to RL_EDGES. Return (values, errors) or None if the hist is missing."""
    try:
        h = f[name]
    except KeyError:
        return None
    pt_edges = np.asarray(h.axis(0).edges(), dtype=float)
    rl_edges = np.asarray(h.axis(1).edges(), dtype=float)
    i0, i1 = edge_indices(pt_edges, jetpt, "pT,g")
    vals = np.asarray(h.values(), dtype=float)[i0:i1].sum(axis=0)
    var = np.asarray(h.variances(), dtype=float)[i0:i1].sum(axis=0)
    ridx = edge_indices(rl_edges, RL_EDGES, "R_L")
    vals = np.array([vals[a:b].sum() for a, b in zip(ridx[:-1], ridx[1:])])
    var = np.array([var[a:b].sum() for a, b in zip(ridx[:-1], ridx[1:])])
    return scale * vals, scale * np.sqrt(var)


def read_num_jets(f, jetpt):
    """N_jets in the pT,g^sub bin from sub_pTg. Returns None if unavailable."""
    try:
        h = f[NJETS_HIST]
    except KeyError:
        return None
    edges = np.asarray(h.axis().edges(), dtype=float)
    i0, i1 = edge_indices(edges, jetpt, "pT,g")
    n = float(np.asarray(h.values(), dtype=float)[i0:i1].sum())
    return n if n > 0 else None


def read_title(jobid, system):
    """'<system> jets R = .., z_cut = ..' from the config copied into the job directory."""
    path = os.path.join(JOB_DIR_TEMPLATE.format(jobid=jobid), CONFIG_FILE)
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    R = cfg["jet_finder"]["R"]
    zcut = cfg["analysis"]["z_cut"]
    return f"{system} jets $R$ = {R}, $z_{{\\rm cut}}$ = {zcut}"


def rel_uncertainty(vals, errs):
    """Relative uncertainty array; bins with content <= 0 are NaN."""
    rel = np.full_like(vals, np.nan)
    good = vals > 0
    rel[good] = errs[good] / vals[good]
    return rel


def collect_dataset(path):
    """-> results[component][jetpt] = dict(vals, errs, rel, num_jets)"""
    f = uproot.open(path)
    results = {}
    for comp in COMPONENTS:
        results[comp] = {}
        for jetpt in JET_PT_BINS:
            got = read_hist(f, COMPONENT_HISTS[comp], jetpt, component_scale(f, comp))
            if got is None:
                print(f"WARNING: {COMPONENT_HISTS[comp]} not found in {path}")
                continue
            vals, errs = got
            results[comp][jetpt] = dict(
                vals=vals,
                errs=errs,
                rel=rel_uncertainty(vals, errs),
                num_jets=read_num_jets(f, jetpt),
            )
    f.close()
    return results


RL_CENTERS = np.sqrt(RL_EDGES[:-1] * RL_EDGES[1:])  # log-binned R_L
RL_WIDTHS = np.diff(RL_EDGES)


def summarize(entry):
    """Median relative uncertainty in the summary R_L window."""
    inwin = (RL_CENTERS >= RL_SUMMARY_LO) & (RL_CENTERS <= RL_SUMMARY_HI)
    r = entry["rel"][np.isfinite(entry["rel"]) & inwin]
    return float(np.median(r)) if r.size else np.nan


# ---------------------------------------------------------------------------
# Cross-dataset assessment (only active with >= 2 datasets)
# ---------------------------------------------------------------------------

def cross_dataset_fractions(summaries):
    """For each ordered pair (A, B): the fraction f* of B's statistics at which
    B's uncertainty equals A's full-statistics uncertainty,
        f* = (relerr_A / relerr_B)^2   (median-based).
    f* > 1 means B is already more precise than A even with all its data;
    using less than f* of B would make B dominate the uncertainty."""
    names = list(summaries.keys())
    table = {}
    for comp in COMPONENTS:
        for jbin in JET_PT_BINS:
            for a in names:
                for b in names:
                    if a == b:
                        continue
                    ra = summaries[a][comp].get(jbin, np.nan)
                    rb = summaries[b][comp].get(jbin, np.nan)
                    if np.isfinite(ra) and np.isfinite(rb) and rb > 0:
                        table[(comp, jbin, a, b)] = (ra / rb) ** 2
    return table


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def pt_title(jetpt, title, nj):
    njtxt = f",  $N_{{jets}}$ = {nj:,.0f}" if nj else ""
    return f"{title}, $p_{{T,g}}^{{sub}}$ = {jetpt[0]}–{jetpt[1]} GeV/c{njtxt}"


def plot_eec_errorbars(results, outdir, title):
    """Subjet EEC curves with their statistical error bars, normalized as in
    PlotDataHists (width + 1/N_jets), with their relative statistical uncertainty
    in a second row. One figure per jet-pT bin."""
    for jetpt in JET_PT_BINS:
        entries = [results[c].get(jetpt) for c in COMPONENTS]
        if all(e is None for e in entries):
            continue
        nj = next((e["num_jets"] for e in entries if e and e["num_jets"]), None)
        if nj is None:
            print(f"WARNING: no N_jets for {jetpt}; skipping EEC error-bar plot")
            continue
        fig, axes = plt.subplots(2, len(COMPONENTS), figsize=(12, 6.4),
                                 sharex=True, sharey="row", constrained_layout=True,
                                 gridspec_kw=dict(height_ratios=[3, 2]))
        for ax, ax_rel, comp, entry in zip(axes[0], axes[1], COMPONENTS, entries):
            if entry is None:
                ax.set_visible(False)
                ax_rel.set_visible(False)
                continue
            # normalized EEC: (1/N_jets) dN/dR_L
            y = entry["vals"] / (RL_WIDTHS * nj)
            yerr = entry["errs"] / (RL_WIDTHS * nj)
            m = y > 0
            ax.errorbar(RL_CENTERS[m], y[m], yerr=yerr[m],
                        fmt="o", markersize=3, capsize=2, linewidth=1.0,
                        elinewidth=0.9, color=COMPONENT_COLORS[comp],
                        ecolor=COMPONENT_COLORS[comp])
            ax.set_xscale("log")
            ax.grid(True, which="both", alpha=0.25, linewidth=0.5)
            ax.set_title(COMPONENT_LABELS[comp], fontsize=10)
            # second row: relative statistical uncertainty of the same bins
            mr = np.isfinite(entry["rel"])
            ax_rel.plot(RL_CENTERS[mr], entry["rel"][mr], marker="o", markersize=3,
                        linewidth=1.0, color=COMPONENT_COLORS[comp])
            ax_rel.set_yscale("log")
            ax_rel.grid(True, which="both", alpha=0.25, linewidth=0.5)
            # mark the R_L region excluded from the summary numbers
            hi = RL_SHADE_HI if RL_SHADE_HI is not None else RL_EDGES[-1]
            ax_rel.axvspan(RL_SHADE_LO, hi, color="0.92", zorder=0)
            ax_rel.set_xlabel("$R_{L}$")
        axes[0][0].set_ylabel("$\\frac{1}{N_{jets}} \\frac{dN}{dR_{L}}$")
        axes[1][0].set_ylabel("Rel. stat. unc.")
        fig.suptitle(pt_title(jetpt, title, nj), fontsize=11)
        out = os.path.join(outdir, f"subjet_eec_errorbars_{ptrange_token(jetpt)}.pdf")
        fig.savefig(out)
        plt.close(fig)
        print("wrote", out)


def plot_rel_vs_rl(results, outdir, title):
    """Per jet-pT bin: rel. statistical uncertainty vs R_L, one curve per component."""
    for jetpt in JET_PT_BINS:
        entries = [results[c].get(jetpt) for c in COMPONENTS]
        if all(e is None for e in entries):
            continue
        fig, ax = plt.subplots(figsize=(6, 4.5), constrained_layout=True)
        for comp, entry in zip(COMPONENTS, entries):
            if entry is None:
                continue
            m = np.isfinite(entry["rel"])
            ax.plot(RL_CENTERS[m], entry["rel"][m], marker="o", markersize=4,
                    linewidth=1.2, color=COMPONENT_COLORS[comp],
                    label=COMPONENT_LABELS[comp])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("$R_{L}$")
        ax.set_ylabel("Relative statistical uncertainty")
        ax.grid(True, which="both", alpha=0.25, linewidth=0.5)
        # mark the R_L region excluded from the summary numbers
        hi = RL_SHADE_HI if RL_SHADE_HI is not None else ax.get_xlim()[1]
        ax.axvspan(RL_SHADE_LO, hi, color="0.92", zorder=0)
        ax.legend(frameon=False, fontsize=9)
        nj = next((e["num_jets"] for e in entries if e and e["num_jets"]), None)
        ax.set_title(pt_title(jetpt, title, nj), fontsize=10)
        out = os.path.join(outdir, f"relunc_vs_RL_{ptrange_token(jetpt)}.pdf")
        fig.savefig(out)
        plt.close(fig)
        print("wrote", out)


def plot_summary_vs_pt(summaries, outdir, title):
    """Median rel. uncertainty (in the summary R_L window) vs jet pT bin,
    one curve per component."""
    fig, ax = plt.subplots(figsize=(6, 4.5), constrained_layout=True)
    x = [0.5 * (lo + hi) for lo, hi in JET_PT_BINS]
    for comp in COMPONENTS:
        y = [summaries[comp].get(j, np.nan) for j in JET_PT_BINS]
        ax.plot(x, y, marker="o", markersize=6, linewidth=1.4,
                color=COMPONENT_COLORS[comp], label=COMPONENT_LABELS[comp])
    ax.set_xscale("log")
    ax.set_xticks(x, minor=False)
    ax.set_xticklabels([f"{lo}–{hi}" for lo, hi in JET_PT_BINS], rotation=45, fontsize=8)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("$p_{T,g}^{sub}$ (GeV/c)")
    ax.set_yscale("log")
    ax.set_ylabel("Median rel. stat. unc. in $R_{L}$\n"
                  f"({RL_SUMMARY_LO}–{RL_SUMMARY_HI})")
    ax.grid(True, which="both", alpha=0.25, linewidth=0.5)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(title, fontsize=11)
    out = os.path.join(outdir, "summary_relunc_vs_jetpt.pdf")
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


def write_summary_table(summaries, outdir, title, num_jets):
    """Summary table (per jet-pT bin: median rel. unc. in % per component, plus
    N_jets), rendered to PDF and CSV."""
    cell_text = []
    for jetpt in JET_PT_BINS:
        nj = num_jets.get(jetpt)
        row = [f"{jetpt[0]}–{jetpt[1]}",
               f"{nj:,.0f}" if nj else "—",
               f"{100 / np.sqrt(nj):.2f}" if nj else "—"]
        for comp in COMPONENTS:
            v = summaries[comp].get(jetpt, np.nan)
            row.append(f"{100 * v:.2f}" if np.isfinite(v) else "—")
        cell_text.append(row)

    header = (["$p_{T,g}^{sub}$\n(GeV/c)", "$N_{jets}$", "$1/\\sqrt{N_{jets}}$\n(%)"]
              + [COMPONENT_LABELS[c] for c in COMPONENTS])

    fig, ax = plt.subplots(figsize=(7, 0.42 * (len(cell_text) + 3)))
    ax.axis("off")
    tab = ax.table(cellText=cell_text, colLabels=header, loc="center",
                   cellLoc="center", colWidths=[0.2, 0.18, 0.18] + [0.14] * len(COMPONENTS))
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    tab.scale(1, 1.45)
    for (r, c), cell in tab.get_celld().items():
        cell.set_edgecolor("0.85")
        if r == 0:
            cell.set_facecolor("#deebf7")
            cell.set_text_props(fontweight="bold")
            cell.set_height(cell.get_height() * 1.6)
        elif c <= 2:
            cell.set_facecolor("0.96")
    ax.set_title("Median relative statistical uncertainty (%) in "
                 f"$R_L \\in$ [{RL_SUMMARY_LO}, {RL_SUMMARY_HI}]\n{title}", fontsize=11)
    out_pdf = os.path.join(outdir, "summary_table.pdf")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out_pdf)

    out_csv = os.path.join(outdir, "summary_table.csv")
    with open(out_csv, "w") as fh:
        fh.write(",".join(["pTg_lo", "pTg_hi", "num_jets", "one_over_sqrt_njets_percent"]
                          + COMPONENTS) + "\n")
        for jetpt, row in zip(JET_PT_BINS, cell_text):
            fh.write(",".join([f"{jetpt[0]}", f"{jetpt[1]}"] + row[1:]) + "\n")
    print("wrote", out_csv)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobid", nargs="+", default=["2060549"],
                    help="SLURM job ID(s) of merged data.py output; the first is plotted, "
                         "more enable the cross-dataset assessment (default: 2060549)")
    ap.add_argument("--system", default="OO",
                    help="collision system of the first job, for the plot titles (default: OO)")
    ap.add_argument("--outdir", default=None,
                    help="output directory (default: output/stat_uncertainties/<first jobid>)")
    args = ap.parse_args()

    main_job = args.jobid[0]
    title = read_title(main_job, args.system)
    outdir = args.outdir or os.path.join("output", "stat_uncertainties", main_job)
    os.makedirs(outdir, exist_ok=True)

    if len(args.jobid) > 1:
        print(f"NOTE: {len(args.jobid)} datasets configured; "
              "the cross-dataset fraction assessment will run.")

    results, summaries = {}, {}
    for job in args.jobid:
        path = os.path.join(JOB_DIR_TEMPLATE.format(jobid=job), INPUT_FILE)
        print(f"reading dataset '{job}': {path}")
        results[job] = collect_dataset(path)
        summaries[job] = {comp: {j: summarize(e) for j, e in results[job][comp].items()}
                          for comp in COMPONENTS}
    # N_jets of the plotted dataset (the same for every component)
    num_jets = {}
    for comp in COMPONENTS:
        for j, e in results[main_job][comp].items():
            if e["num_jets"] is not None:
                num_jets[j] = e["num_jets"]

    plot_rel_vs_rl(results[main_job], outdir, title)
    plot_eec_errorbars(results[main_job], outdir, title)
    plot_summary_vs_pt(summaries[main_job], outdir, title)
    write_summary_table(summaries[main_job], outdir, title, num_jets)

    # ---- console summary ----
    print(f"\nMedian relative statistical uncertainty (%) in "
          f"R_L in [{RL_SUMMARY_LO}, {RL_SUMMARY_HI}], job {main_job}")
    header = f"{'pT,g sub':>10} | {'N_jets':>9} | " + " | ".join(
        f"{COMPONENT_LABELS_PLAIN[c]:>7}" for c in COMPONENTS)
    print(header)
    print("-" * len(header))
    for jetpt in JET_PT_BINS:
        nj = num_jets.get(jetpt)
        cells = []
        for comp in COMPONENTS:
            v = summaries[main_job][comp].get(jetpt, np.nan)
            cells.append(f"{100 * v:7.2f}" if np.isfinite(v) else "      —")
        print(f"{jetpt[0]}-{jetpt[1]:>5} | {nj if nj else 0:9,.0f} | " + " | ".join(cells))

    # ---- cross-dataset assessment ----
    if len(summaries) > 1:
        fstar = cross_dataset_fractions(summaries)
        print("\nFraction f* at which dataset B's uncertainty equals "
              "dataset A's full-statistics uncertainty, f* = (dA/dB)^2:")
        for (comp, jbin, a, b), v in sorted(fstar.items()):
            print(f"  {comp} {jbin[0]}-{jbin[1]}: f*({a} full vs {b}) = {v:.3f}")


if __name__ == "__main__":
    main()
