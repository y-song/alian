// Pair purity and pair efficiency of the 3D EEC response (analysis/test/embed_cs.py), for aa, ab
// and bb pairs in one pT,g range, as 2D maps of log10(w) vs R_L and as a function of R_L (pair
// counts summed over the w bins). Everything is read from the merged response job.
//
// Purity, det-level axes (pT,g of the CS jet, R_L and w of the det pair), groomed matched jets:
//   h3_reco_matched / h3_reco_all      nominal, unfold.C with purity_with_oo = true
//   h3_reco_matched / h3_reco_all_pp   detector-only, unfold.C with purity_with_oo = false
//   The gap between the two is the OO background.
// Efficiency, gen-level axes (pT,g of the pp gen jet, R_L and w of the gen pair):
//   h3_gen_matched / h3_gen_all       pair losses in matched jets only (2D map and R_L), unfold.C
//   h3_gen_matched / h3_gen_alljets   jet losses included (R_L only)
//   The gap between the two is the jet-level loss. h3_gen_all is the truth of the
//   response (matched + missed pairs). Matched pairs with the det pair outside the det binning
//   count as found here, but as lost in RooUnfold.
//
// The variables follow the planned histogram names, the files still have the current ones:
//   variable         meaning                  in the file
//   h3_reco_all      all det pairs            h3_reco_all_eec_* + h3_reco_oo_eec_*
//   h3_reco_all_pp   pp-pp det pairs only     h3_reco_all_eec_*
//   h3_gen_all       gen pairs, matched jets  response_roounfold_eec_* Htruth()
//   h3_gen_alljets   gen pairs, all gen jets  h3_gen_all_eec_*
// Needs h3_reco_oo_eec_*, i.e. job 2067336 or later. When the histograms are renamed, update GetPairCounts.
//
// ptmin-ptmax must be exactly one pT,g bin at both det and gen level. Empty bins are not drawn.
//
// Example Usage:
// root -l 'plot/plot_purity_and_efficiency.C("2067995", 40, 60)'
// Writes output/purity_<jobid>_<ptmin>_<ptmax>.png, output/purity_rl_<jobid>_<ptmin>_<ptmax>.png,
// output/efficiency_<jobid>_<ptmin>_<ptmax>.png, output/efficiency_rl_<jobid>_<ptmin>_<ptmax>.png (matched jets only)
// and output/efficiency_rl_both_<jobid>_<ptmin>_<ptmax>.png (matched jets and all gen jets)

#include <iostream>
#include <cmath>
#include <string>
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
#include <RooUnfoldResponse.h>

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

// 3D pair counts (pT,g, R_L, w) of one pair type
struct PairCounts
{
    TH3* h3_reco_matched = nullptr;
    TH3* h3_reco_all = nullptr;
    TH3* h3_reco_all_pp = nullptr;
    TH3* h3_gen_matched = nullptr;
    TH3* h3_gen_all = nullptr;
    TH3* h3_gen_alljets = nullptr;
};

TH3* GetH3(TFile* f, const char* name)
{
    TH3* h3 = (TH3*) f->Get(name);
    if (!h3)
    {
        std::cerr << "Error: " << name << " not found in " << f->GetName() << std::endl;
    }
    return h3;
}

// the only place that uses the histogram names in the file; returns false if one is missing
bool GetPairCounts(TFile* f, const char* o, PairCounts& p)
{
    p.h3_reco_matched = GetH3(f, TString::Format("h3_reco_matched_eec_%s", o));
    p.h3_reco_all_pp = GetH3(f, TString::Format("h3_reco_all_eec_%s", o));
    TH3* h3_reco_oo = GetH3(f, TString::Format("h3_reco_oo_eec_%s", o));
    p.h3_gen_matched = GetH3(f, TString::Format("h3_gen_matched_eec_%s", o));
    p.h3_gen_alljets = GetH3(f, TString::Format("h3_gen_all_eec_%s", o));
    RooUnfoldResponse* response = (RooUnfoldResponse*) f->Get(TString::Format("response_roounfold_eec_%s", o));
    if (!response)
    {
        std::cerr << "Error: response_roounfold_eec_" << o << " not found in " << f->GetName() << std::endl;
    }
    if (!p.h3_reco_matched || !p.h3_reco_all_pp || !h3_reco_oo || !p.h3_gen_matched || !p.h3_gen_alljets || !response)
    {
        return false;
    }

    p.h3_reco_all = (TH3*) p.h3_reco_all_pp->Clone(TString::Format("reco_all_pp_plus_oo_%s", o));
    p.h3_reco_all->Add(h3_reco_oo);
    p.h3_gen_all = (TH3*) response->Htruth();
    return true;
}

// pT,g bin with edges ptmin and ptmax, or -1 if there is none
int PtBin(TH3* h3, double ptmin, double ptmax)
{
    TAxis* ax = h3->GetXaxis();
    int ix = ax->FindBin(0.5 * (ptmin + ptmax));
    if (std::fabs(ax->GetBinLowEdge(ix) - ptmin) > 1e-6 || std::fabs(ax->GetBinUpEdge(ix) - ptmax) > 1e-6)
    {
        std::cerr << "Error: " << ptmin << "-" << ptmax << " is not one pT,g bin of " << h3->GetName() << std::endl;
        return -1;
    }
    return ix;
}

std::vector<double> BinEdges(TAxis* ax, bool take_log10)
{
    std::vector<double> edges(ax->GetNbins() + 1);
    for (int i = 0; i <= ax->GetNbins(); ++i)
    {
        double edge = ax->GetBinUpEdge(i);
        edges[i] = take_log10 ? std::log10(edge) : edge;
    }
    return edges;
}

// pair counts vs (R_L, log10 w) in the pT,g bin ptmin-ptmax (checked with PtBin in the main function)
TH2D* Counts2D(TH3* h3, double ptmin, double ptmax, const char* name)
{
    int ix = PtBin(h3, ptmin, ptmax);
    std::vector<double> rl_edges = BinEdges(h3->GetYaxis(), false);
    std::vector<double> logw_edges = BinEdges(h3->GetZaxis(), true);
    TH2D* h2 = new TH2D(name, name, rl_edges.size() - 1, rl_edges.data(), logw_edges.size() - 1, logw_edges.data());
    for (int iy = 1; iy <= h2->GetNbinsX(); ++iy)
    {
        for (int iz = 1; iz <= h2->GetNbinsY(); ++iz)
        {
            h2->SetBinContent(iy, iz, h3->GetBinContent(ix, iy, iz));
            h2->SetBinError(iy, iz, h3->GetBinError(ix, iy, iz));
        }
    }
    return h2;
}

// num / den vs (R_L, log10 w), binomial errors; num must be a subset of den
TH2D* Ratio2D(TH3* h3_num, TH3* h3_den, double ptmin, double ptmax, const char* title, const char* name)
{
    TH2D* h_ratio = Counts2D(h3_num, ptmin, ptmax, name);
    TH2D* h_den = Counts2D(h3_den, ptmin, ptmax, TString::Format("%s_den", name));
    h_ratio->Divide(h_ratio, h_den, 1, 1, "B");
    h_ratio->GetXaxis()->SetTitle("#it{R}_{L}");
    h_ratio->GetYaxis()->SetTitle("log_{10}(#it{w})");
    h_ratio->GetZaxis()->SetTitle(title);
    h_ratio->GetXaxis()->SetMoreLogLabels();
    h_ratio->SetMinimum(0.0);
    h_ratio->SetMaximum(1.0);
    return h_ratio;
}

// num / den vs R_L, pair counts summed over the w bins (in range) before dividing, binomial errors
TH1D* RatioRL(TH3* h3_num, TH3* h3_den, double ptmin, double ptmax, const char* title, const char* name, int color, int marker)
{
    TH2D* h2_num = Counts2D(h3_num, ptmin, ptmax, TString::Format("%s_num2", name));
    TH2D* h2_den = Counts2D(h3_den, ptmin, ptmax, TString::Format("%s_den2", name));
    TH1D* h_ratio = h2_num->ProjectionX(name, 1, h2_num->GetNbinsY(), "e");
    TH1D* h_den = h2_den->ProjectionX(TString::Format("%s_den", name), 1, h2_den->GetNbinsY(), "e");
    h_ratio->Divide(h_ratio, h_den, 1, 1, "B");
    h_ratio->GetXaxis()->SetTitle("#it{R}_{L}");
    h_ratio->GetYaxis()->SetTitle(title);
    h_ratio->GetXaxis()->SetMoreLogLabels();
    h_ratio->SetMinimum(0.0);
    h_ratio->SetMaximum(1.05);
    h_ratio->SetMarkerStyle(marker);
    h_ratio->SetMarkerColor(color);
    h_ratio->SetLineColor(color);
    return h_ratio;
}

void DrawLabel(const char* text)
{
    TLatex lat;
    lat.SetNDC();
    lat.SetTextSize(0.045);
    lat.DrawLatex(0.15, 0.92, text);
}

void Draw2D(TVirtualPad* pad, TH2D* h2, const char* label)
{
    pad->cd();
    pad->SetLogx();
    h2->Draw("COLZ");
    DrawLabel(label);
}

// one curve without a legend, or two curves with one if h2 is given
void DrawRL(TVirtualPad* pad, const char* label, TH1D* h1, const char* leg1 = "", TH1D* h2 = nullptr, const char* leg2 = "")
{
    pad->cd();
    pad->SetLogx();
    pad->SetGridy();
    h1->Draw("E1");
    if (h2)
    {
        h2->Draw("E1 SAME");
    }
    // R_L > 0.4 (beyond the jet radius)
    TBox* box = new TBox(0.4, h1->GetMinimum(), h1->GetXaxis()->GetXmax(), h1->GetMaximum());
    box->SetFillColorAlpha(kGray, 0.4);
    box->SetLineWidth(0);
    box->Draw();
    pad->RedrawAxis();
    if (h2)
    {
        TLegend* leg = new TLegend(0.18, 0.20, 0.68, 0.36);
        leg->SetTextSize(0.045);
        leg->SetBorderSize(0);
        leg->SetFillStyle(0);
        leg->AddEntry(h1, leg1, "lp");
        leg->AddEntry(h2, leg2, "lp");
        leg->Draw();
    }
    DrawLabel(label);
}

void plot_purity_and_efficiency(const char* rm_job = "2067995", double ptmin = 40, double ptmax = 60)
{
    SetStyle();

    TFile* f_rm = TFile::Open(TString::Format("/rstorage/youqi/%s/AnalysisResultsFinal.root", rm_job));
    if (!f_rm || f_rm->IsZombie())
    {
        std::cerr << "Error: cannot open the response file of job " << rm_job << std::endl;
        return;
    }

    std::vector<std::string> objects = {"aa", "ab", "bb"};

    // purity maps: nominal in the top row, detector-only in the bottom row
    TCanvas* c_pur = new TCanvas("c_purity", "c_purity", 1800, 1200);
    c_pur->Divide(3, 2);
    TCanvas* c_pur_rl = new TCanvas("c_purity_rl", "c_purity_rl", 1800, 600);
    c_pur_rl->Divide(3, 1);
    TCanvas* c_eff = new TCanvas("c_efficiency", "c_efficiency", 1800, 600);
    c_eff->Divide(3, 1);
    TCanvas* c_eff_rl = new TCanvas("c_efficiency_rl", "c_efficiency_rl", 1800, 600);
    c_eff_rl->Divide(3, 1);
    TCanvas* c_eff_rl_both = new TCanvas("c_efficiency_rl_both", "c_efficiency_rl_both", 1800, 600);
    c_eff_rl_both->Divide(3, 1);

    for (size_t i = 0; i < objects.size(); ++i)
    {
        const char* o = objects[i].c_str();
        PairCounts p;
        if (!GetPairCounts(f_rm, o, p))
        {
            return;
        }

        if (PtBin(p.h3_reco_matched, ptmin, ptmax) < 0 || PtBin(p.h3_gen_matched, ptmin, ptmax) < 0)
        {
            return;
        }

        TString det_label = TString::Format("%s, %g < #it{p}_{T,g}^{det} < %g GeV", o, ptmin, ptmax);
        TString gen_label = TString::Format("%s, %g < #it{p}_{T,g}^{gen} < %g GeV", o, ptmin, ptmax);

        // --- purity ---
        TH2D* h2_pur = Ratio2D(p.h3_reco_matched, p.h3_reco_all, ptmin, ptmax,
            "pair purity", TString::Format("h2_purity_%s", o));
        TH2D* h2_pur_pp = Ratio2D(p.h3_reco_matched, p.h3_reco_all_pp, ptmin, ptmax,
            "pair purity", TString::Format("h2_purity_pp_%s", o));
        Draw2D(c_pur->cd(i + 1), h2_pur, det_label + ", matched / all");
        Draw2D(c_pur->cd(i + 4), h2_pur_pp, det_label + ", matched / all pp");

        TH1D* h_pur = RatioRL(p.h3_reco_matched, p.h3_reco_all, ptmin, ptmax,
            "pair purity", TString::Format("h_purity_rl_%s", o), kRed + 1, 24);
        TH1D* h_pur_pp = RatioRL(p.h3_reco_matched, p.h3_reco_all_pp, ptmin, ptmax,
            "pair purity", TString::Format("h_purity_rl_pp_%s", o), kBlack, 20);
        DrawRL(c_pur_rl->cd(i + 1), det_label, h_pur_pp, "matched / all pp", h_pur, "matched / all (pp + OO)");

        // --- efficiency ---
        TH2D* h2_eff = Ratio2D(p.h3_gen_matched, p.h3_gen_all, ptmin, ptmax,
            "pair efficiency", TString::Format("h2_efficiency_%s", o));
        Draw2D(c_eff->cd(i + 1), h2_eff, gen_label + ", matched jets");

        TH1D* h_eff = RatioRL(p.h3_gen_matched, p.h3_gen_all, ptmin, ptmax,
            "pair efficiency", TString::Format("h_efficiency_rl_%s", o), kBlack, 20);
        TH1D* h_eff_alljets = RatioRL(p.h3_gen_matched, p.h3_gen_alljets, ptmin, ptmax,
            "pair efficiency", TString::Format("h_efficiency_rl_alljets_%s", o), kRed + 1, 24);
        DrawRL(c_eff_rl->cd(i + 1), gen_label, h_eff);
        DrawRL(c_eff_rl_both->cd(i + 1), gen_label, h_eff, "matched / matched jets", h_eff_alljets, "matched / all gen jets");
    }

    c_pur->SaveAs(TString::Format("output/purity_%s_%g_%g.png", rm_job, ptmin, ptmax));
    c_pur_rl->SaveAs(TString::Format("output/purity_rl_%s_%g_%g.png", rm_job, ptmin, ptmax));
    c_eff->SaveAs(TString::Format("output/efficiency_%s_%g_%g.png", rm_job, ptmin, ptmax));
    c_eff_rl->SaveAs(TString::Format("output/efficiency_rl_%s_%g_%g.png", rm_job, ptmin, ptmax));
    c_eff_rl_both->SaveAs(TString::Format("output/efficiency_rl_both_%s_%g_%g.png", rm_job, ptmin, ptmax));
}
