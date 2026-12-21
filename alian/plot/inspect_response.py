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