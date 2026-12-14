// Pair purity (reco_matched / reco_all) from the output of unfolding/3Dunfolding/unfold_test.C,
// drawn as 2D maps of log10(w) vs R_L for aa, ab and bb, one canvas per pT,g range.
// The purity axes are det level: pT,g of the combined CS jet, R_L and w of the det pair.
// Jobs before the reco_oo split (e.g. 2067180): reco_all includes pairs with an OO track,
// so the purity includes the OO background. Later jobs: reco_all is pp-pp only, so the
// purity is detector-only.
// The pT,g range must be exactly one bin of the purity histogram (the ratio is stored, not
// its numerator and denominator). Bins with zero purity (incl. empty reco_all) are not drawn.
//
// Example Usage:
// root -l 'plot/plot_purity.C("output/unfold3D_test.root", 40, 60)'
// root -l 'plot/plot_purity.C("output/unfold3D_test.root", 60, 80)'
// Writes output/purity_<ptmin>_<ptmax>.png

#include <iostream>
#include <cmath>
#include <vector>

#include <TStyle.h>
#include <TCanvas.h>
#include <TH2.h>
#include <TH3.h>
#include <TFile.h>
#include <TLatex.h>
#include <TString.h>

void SetStyle()
{
    gStyle->Reset("Plain");
    gStyle->SetOptTitle(0);
    gStyle->SetOptStat(0);
    gStyle->SetPalette(kBird);
    gStyle->SetNumberContours(50);
    gStyle->SetCanvasColor(10);
    gStyle->SetCanvasBorderMode(0);
    gStyle->SetFrameLineWidth(1);
    gStyle->SetPadColor(10);
    gStyle->SetPadTickX(1);
    gStyle->SetPadTickY(1);
    gStyle->SetPadBottomMargin(0.15);
    gStyle->SetPadLeftMargin(0.15);
    gStyle->SetPadRightMargin(0.16);
    gStyle->SetLabelSize(0.045, "xyz");
    gStyle->SetTitleSize(0.05, "xyz");
    gStyle->SetTitleOffset(1.2, "x");
    gStyle->SetTitleOffset(1.25, "y");
    gStyle->SetTextFont(42);
}

// 2D (R_L, log10 w) slice of the 3D purity (pT,g, R_L, w) at pT,g bin ix
TH2D* SlicePurity(TH3* h3, int ix, const char* name)
{
    TAxis* ax_rl = h3->GetYaxis();
    TAxis* ax_w = h3->GetZaxis();
    int n_rl = ax_rl->GetNbins();
    int n_w = ax_w->GetNbins();

    std::vector<double> rl_edges(n_rl + 1);
    for (int i = 0; i <= n_rl; ++i)
    {
        rl_edges[i] = ax_rl->GetBinUpEdge(i);
    }
    std::vector<double> logw_edges(n_w + 1);
    for (int i = 0; i <= n_w; ++i)
    {
        logw_edges[i] = std::log10(ax_w->GetBinUpEdge(i));
    }

    TH2D* h2 = new TH2D(name, name, n_rl, rl_edges.data(), n_w, logw_edges.data());
    for (int iy = 1; iy <= n_rl; ++iy)
    {
        for (int iz = 1; iz <= n_w; ++iz)
        {
            h2->SetBinContent(iy, iz, h3->GetBinContent(ix, iy, iz));
            h2->SetBinError(iy, iz, h3->GetBinError(ix, iy, iz));
        }
    }
    h2->GetXaxis()->SetTitle("#it{R}_{L}");
    h2->GetYaxis()->SetTitle("log_{10}(#it{w})");
    h2->GetZaxis()->SetTitle("pair purity");
    h2->GetXaxis()->SetMoreLogLabels();
    h2->SetMinimum(0.0);
    h2->SetMaximum(1.0);
    return h2;
}

void plot_purity(const char* infile = "output/unfold3D_test_det20_detOnly.root", double ptmin = 40, double ptmax = 60)
{
    SetStyle();

    TFile* f = TFile::Open(infile);
    if (!f || f->IsZombie())
    {
        std::cerr << "Error: cannot open " << infile << std::endl;
        return;
    }

    std::vector<std::string> objects = {"aa", "ab", "bb"};

    TCanvas* c = new TCanvas("c_purity", "c_purity", 1800, 600);
    c->Divide(3, 1);

    for (size_t i = 0; i < objects.size(); ++i)
    {
        const char* o = objects[i].c_str();
        TH3* h3 = (TH3*) f->Get(TString::Format("purity_%s", o));
        if (!h3)
        {
            std::cerr << "Error: purity_" << o << " not found in " << infile << std::endl;
            return;
        }

        // the pT,g range must be a single bin, since only the ratio is stored
        int ix = h3->GetXaxis()->FindBin(0.5 * (ptmin + ptmax));
        double lo = h3->GetXaxis()->GetBinLowEdge(ix);
        double hi = h3->GetXaxis()->GetBinUpEdge(ix);
        if (std::fabs(lo - ptmin) > 1e-6 || std::fabs(hi - ptmax) > 1e-6)
        {
            std::cerr << "Error: " << ptmin << "-" << ptmax << " is not one pT,g bin (bin found: " << lo << "-" << hi << ")" << std::endl;
            return;
        }

        TH2D* h2 = SlicePurity(h3, ix, TString::Format("purity_%s_%g_%g", o, ptmin, ptmax));

        c->cd(i + 1);
        gPad->SetLogx();
        h2->Draw("COLZ");

        TLatex lat;
        lat.SetNDC();
        lat.SetTextSize(0.045);
        lat.DrawLatex(0.18, 0.92, TString::Format("%s pairs, %g < #it{p}_{T,g}^{det} < %g GeV", o, ptmin, ptmax));
    }

    c->SaveAs(TString::Format("output/purity_%g_%g.png", ptmin, ptmax));
}
