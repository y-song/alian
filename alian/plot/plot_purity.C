// Pair purity (reco_matched / reco_all) from the output of unfolding/3Dunfolding/unfold.C,
// drawn as 2D maps of log10(w) vs R_L for aa, ab and bb, one canvas per pT,g range.
// With rm_job (the response job given to unfold.C; needs the reco_oo split), a second canvas shows
// the pair-count purity vs R_L, summed over the w bins of the purity histogram (resp_RL and resp_w
// in config/embed_cs.yaml), as Beatrice's pair_purity_*_new and the Pb-Pb AN Fig. 14:
//   matched / pp         = sum_w reco_matched / sum_w reco_all               (detector-only)
//   matched / (pp + OO)  = sum_w reco_matched / sum_w (reco_all + reco_oo)   (OO removed too)
// The gap between the two curves is the OO background. with_oo must match unfold.C's
// purity_with_oo; the macro checks the corresponding counts against the stored purity.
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
// root -l 'plot/plot_purity.C("output/unfold3D_det40_withOO_rm2067369.root", 40, 60, "2067369", true)'
// Writes output/purity_<ptmin>_<ptmax>.png and, with rm_job, output/purity_rl_<ptmin>_<ptmax>.png

#include <iostream>
#include <algorithm>
#include <cmath>
#include <vector>

#include <TStyle.h>
#include <TCanvas.h>
#include <TH1.h>
#include <TH2.h>
#include <TH3.h>
#include <TFile.h>
#include <TLatex.h>
#include <TLegend.h>
#include <TBox.h>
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

// sum over w bins (in range) of h3(ix, iy, iz), as a function of R_L
TH1D* RLProjection(TH3* h3, int ix, const char* name)
{
    TAxis* ax_rl = h3->GetYaxis();
    TAxis* ax_w = h3->GetZaxis();
    std::vector<double> rl_edges(ax_rl->GetNbins() + 1);
    for (int i = 0; i <= ax_rl->GetNbins(); ++i)
    {
        rl_edges[i] = ax_rl->GetBinUpEdge(i);
    }
    TH1D* h1 = new TH1D(name, name, ax_rl->GetNbins(), rl_edges.data());
    for (int iy = 1; iy <= ax_rl->GetNbins(); ++iy)
    {
        double sum = 0.0;
        double err2 = 0.0;
        for (int iz = 1; iz <= ax_w->GetNbins(); ++iz)
        {
            sum += h3->GetBinContent(ix, iy, iz);
            err2 += std::pow(h3->GetBinError(ix, iy, iz), 2);
        }
        h1->SetBinContent(iy, sum);
        h1->SetBinError(iy, std::sqrt(err2));
    }
    return h1;
}

// pair-count purity vs R_L at pT,g bin ix, from the pair counts of the response job:
// matched / pp, or matched / (pp + OO) with den_with_oo. With check, the counts must reproduce
// the stored purity h3_purity. Returns nullptr if the counts are missing or the check fails.
TH1D* PurityRL(TFile* f_rm, TH3* h3_purity, int ix, const char* o, bool den_with_oo, bool check, const char* name)
{
    TH3* h3_matched = (TH3*) f_rm->Get(TString::Format("h3_reco_matched_eec_%s", o));
    TH3* h3_all = (TH3*) f_rm->Get(TString::Format("h3_reco_all_eec_%s", o));
    TH3* h3_oo = (TH3*) f_rm->Get(TString::Format("h3_reco_oo_eec_%s", o));
    if (!h3_matched || !h3_all || !h3_oo)
    {
        std::cerr << "Error: h3_reco_matched/all/oo_eec_" << o << " not found in " << f_rm->GetName()
                  << " (jobs before the reco_oo split have no reco_oo)" << std::endl;
        return nullptr;
    }
    TH3* h3_den = (TH3*) h3_all->Clone(TString::Format("%s_den3", name));
    if (den_with_oo)
    {
        h3_den->Add(h3_oo);
    }

    TH1D* h_num = RLProjection(h3_matched, ix, TString::Format("%s_num", name));
    TH1D* h_den = RLProjection(h3_den, ix, TString::Format("%s_den", name));
    TH1D* h_pur = (TH1D*) h_num->Clone(name);
    h_pur->Divide(h_num, h_den, 1, 1, "B");
    h_pur->GetXaxis()->SetTitle("#it{R}_{L}");
    h_pur->GetYaxis()->SetTitle("pair purity");
    h_pur->GetXaxis()->SetMoreLogLabels();
    h_pur->SetMinimum(0.0);
    h_pur->SetMaximum(1.05);
    int color = den_with_oo ? kRed + 1 : kBlack;
    h_pur->SetMarkerStyle(den_with_oo ? 24 : 20);
    h_pur->SetMarkerColor(color);
    h_pur->SetLineColor(color);
    if (!check)
    {
        return h_pur;
    }

    // the counts must give the purity that was applied (same job, same with_oo)
    double max_diff = 0.0;
    for (int iy = 1; iy <= h3_den->GetNbinsY(); ++iy)
    {
        for (int iz = 1; iz <= h3_den->GetNbinsZ(); ++iz)
        {
            double den = h3_den->GetBinContent(ix, iy, iz);
            double p = den > 0 ? h3_matched->GetBinContent(ix, iy, iz) / den : 0.0;
            max_diff = std::max(max_diff, std::fabs(p - h3_purity->GetBinContent(ix, iy, iz)));
        }
    }
    if (max_diff > 1e-6)
    {
        std::cerr << "Error: " << o << " pair counts do not reproduce the stored purity (max diff " << max_diff
                  << "); check rm_job and with_oo" << std::endl;
        return nullptr;
    }
    return h_pur;
}

void plot_purity(const char* infile = "output/unfold3D_test_det20_detOnly.root", double ptmin = 40, double ptmax = 60, const char* rm_job = "", bool with_oo = true)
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

    // response job with the pair counts, for the purity vs R_L
    TFile* f_rm = nullptr;
    TCanvas* c_rl = nullptr;
    if (rm_job[0] != '\0')
    {
        f_rm = TFile::Open(TString::Format("/rstorage/youqi/%s/AnalysisResultsFinal.root", rm_job));
        if (!f_rm || f_rm->IsZombie())
        {
            std::cerr << "Error: cannot open the response file of job " << rm_job << std::endl;
            return;
        }
        c_rl = new TCanvas("c_purity_rl", "c_purity_rl", 1800, 600);
        c_rl->Divide(3, 1);
    }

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

        if (c_rl)
        {
            TH1D* h_rl = PurityRL(f_rm, h3, ix, o, false, !with_oo, TString::Format("purity_rl_pp_%s_%g_%g", o, ptmin, ptmax));
            TH1D* h_rl_oo = PurityRL(f_rm, h3, ix, o, true, with_oo, TString::Format("purity_rl_ppoo_%s_%g_%g", o, ptmin, ptmax));
            if (!h_rl || !h_rl_oo)
            {
                return;
            }
            c_rl->cd(i + 1);
            gPad->SetLogx();
            gPad->SetGridy();
            h_rl->Draw("E1");
            h_rl_oo->Draw("E1 SAME");
            // R_L > 0.4 (beyond the jet radius)
            TBox* box = new TBox(0.4, h_rl->GetMinimum(), h_rl->GetXaxis()->GetXmax(), h_rl->GetMaximum());
            box->SetFillColorAlpha(kGray, 0.4);
            box->SetLineWidth(0);
            box->Draw();
            gPad->RedrawAxis();
            TLegend* leg = new TLegend(0.18, 0.20, 0.68, 0.40);
            leg->SetTextSize(0.055);
            leg->SetBorderSize(0);
            leg->SetFillStyle(0);
            leg->AddEntry(h_rl, "matched / pp", "lp");
            leg->AddEntry(h_rl_oo, "matched / (pp + OO)", "lp");
            if (objects[i] == "ab")
            {
                leg->Draw();
            }
            lat.DrawLatex(0.18, 0.92, TString::Format("%s pairs, %g < #it{p}_{T,g}^{det} < %g GeV", o, ptmin, ptmax));
        }
    }

    c->SaveAs(TString::Format("output/purity_%g_%g.png", ptmin, ptmax));
    if (c_rl)
    {
        c_rl->SaveAs(TString::Format("output/purity_rl_%g_%g.png", ptmin, ptmax));
    }
}
