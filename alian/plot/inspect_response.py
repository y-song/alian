import ROOT
ROOT.gSystem.Load("libRooUnfold")
f = ROOT.TFile.Open("/rstorage/youqi/2067369/AnalysisResultsFinal.root")
lab = "ab"
r = f.Get(f"response_roounfold_eec_{lab}")

for name, h in (("meas", r.Hmeasured()), ("truth", r.Htruth())):
    nx, ny, nz = h.GetNbinsX(), h.GetNbinsY(), h.GetNbinsZ()
    tot = h.Integral(0, nx+1, 0, ny+1, 0, nz+1)
    inr = h.Integral(1, nx, 1, ny, 1, nz)
    print(f"{name}: total {tot:.4g}  in-range {inr:.4g}  out {tot-inr:.4g} ({(tot-inr)/tot:.2%})")
    for ax, n, sl in (("x", nx, lambda b: (b, b, 0, ny+1, 0, nz+1)),
                      ("y", ny, lambda b: (0, nx+1, b, b, 0, nz+1)),
                      ("z", nz, lambda b: (0, nx+1, 0, ny+1, b, b))):
        title = getattr(h, f"Get{ax.upper()}axis")().GetTitle()
        print(f"  {ax} ({title}): under {h.Integral(*sl(0)):.4g}  over {h.Integral(*sl(n+1)):.4g}")

hr = r.Hresponse()
nx, ny = hr.GetNbinsX(), hr.GetNbinsY()
print("response TH2: det under/over (any truth):",
      hr.Integral(0, 0, 0, ny+1), hr.Integral(nx+1, nx+1, 0, ny+1))
print("response TH2: truth under/over (any det):",
      hr.Integral(0, nx+1, 0, 0), hr.Integral(0, nx+1, ny+1, ny+1))
# --- 1D pT,g response, built as in unfolding/3Dunfolding/unfold1D.C ---
# Source: sub_pTg_pp_gen_pTg_matched (x = gen, y = det, matched jets). unfold1D.C moves each
# source bin to the target bin holding its centre and unfolds with the in-range part only:
#   det in range, gen out -> feed-in: in the data but not in the matrix. The 1D chain has no
#                            jet purity, so nothing removes it (same issue as the 3D pairs).
#   det out, gen in       -> in the truth projection only, i.e. a miss (fine).
from bisect import bisect_right

DET_EDGES = [20, 40, 60, 80, 100, 120, 150]  # keep equal to unfold1D.C
GEN_EDGES = [5, 10, 20, 40, 60, 80, 100, 120, 150, 200]


def target_bin(x, edges):
    """-1 below the first edge, len(edges) - 1 at or above the last, else the bin index."""
    if x < edges[0]:
        return -1
    if x >= edges[-1]:
        return len(edges) - 1
    return bisect_right(edges, x) - 1


h2 = f.Get("sub_pTg_pp_gen_pTg_matched")
ax_gen, ax_det = h2.GetXaxis(), h2.GetYaxis()
n_det, n_gen = len(DET_EDGES) - 1, len(GEN_EDGES) - 1
# by_det[i] = [gen under, gen in range, gen over] for det bin i; by_gen[j] the same in det
by_det = [[0.0, 0.0, 0.0] for _ in range(n_det)]
by_gen = [[0.0, 0.0, 0.0] for _ in range(n_gen)]
for ig in range(ax_gen.GetNbins() + 2):
    tg = target_bin(ax_gen.GetBinCenter(ig), GEN_EDGES)
    for idet in range(ax_det.GetNbins() + 2):
        c = h2.GetBinContent(ig, idet)
        if c == 0:
            continue
        td = target_bin(ax_det.GetBinCenter(idet), DET_EDGES)
        if 0 <= td < n_det:
            by_det[td][0 if tg < 0 else 2 if tg == n_gen else 1] += c
        if 0 <= tg < n_gen:
            by_gen[tg][0 if td < 0 else 2 if td == n_det else 1] += c


def frac(part, total):
    return part / total if total > 0 else 0.0


print("\n1D pT,g response (as unfold1D.C)")
under, inr, over = (sum(b[k] for b in by_det) for k in range(3))
tot = under + inr + over
print(f"det in range [{DET_EDGES[0]}, {DET_EDGES[-1]}): matched {tot:.4g}  gen under {under:.4g}  "
      f"gen over {over:.4g}  feed-in {frac(under + over, tot):.3%}")
for i, (u, m, o) in enumerate(by_det):
    print(f"  det [{DET_EDGES[i]}, {DET_EDGES[i + 1]}): gen under {u:.4g}  in {m:.4g}  over {o:.4g}  "
          f"feed-in {frac(u + o, u + m + o):.3%}")
under, inr, over = (sum(b[k] for b in by_gen) for k in range(3))
tot = under + inr + over
print(f"gen in range [{GEN_EDGES[0]}, {GEN_EDGES[-1]}): matched {tot:.4g}  det under {under:.4g}  "
      f"det over {over:.4g}  -> misses {frac(under + over, tot):.3%}")
for j, (u, m, o) in enumerate(by_gen):
    print(f"  gen [{GEN_EDGES[j]}, {GEN_EDGES[j + 1]}): det under {u:.4g}  in {m:.4g}  over {o:.4g}  "
          f"misses {frac(u + o, u + m + o):.3%}")
