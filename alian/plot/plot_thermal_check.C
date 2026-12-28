// Thermal background against OO embedding (both from embed_cs.py): event rho (cent_rho, unweighted)
// and delta-pT of the matched jets (residual_pp_pT_matched) for 40 < pp pT < 100 GeV.
// Prints mean, standard deviation, core width (Gaussian fit within 3 GeV of the peak) and the tails.
// Example Usage: root -l -b -q 'plot/plot_thermal_check.C("output/thermal_test.root", "64001287")'
// Each argument is a job ID (its AnalysisResultsFinal.root is read) or a path ending in .root.

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include <TCanvas.h>
#include <TF1.h>
#include <TFile.h>
#include <TH1.h>
#include <TH2.h>
#include <TLegend.h>
#include <TStyle.h>
#include <TSystem.h>

const std::string BASE = "/global/cfs/projectdirs/alice/alicepro/hiccup/rstorage/alice/AnalysisResults/youqi/";

TH2 *GetH2(const std::string &file, const char *name)
{
    bool is_path = file.size() > 5 && file.substr(file.size() - 5) == ".root";
    std::string path = is_path ? file : BASE + file + "/AnalysisResultsFinal.root";
    TFile *f = TFile::Open(path.c_str(), "READ");
    if (!f || f->IsZombie())
    {
        std::cerr << "Cannot open " << path << std::endl;
        return nullptr;
    }
    TH2 *h = (TH2 *)f->Get(name);
    if (!h)
    {
        std::cerr << "No " << name << " in " << path << std::endl;
        return nullptr;
    }
    h->SetDirectory(nullptr);
    delete f;
    return h;
}

// Delta-pT in [pt_min, pt_max), pp pT
TH1D *GetDpt(TH2 *h2, double pt_min, double pt_max, const char *name)
{
    TH1D *h = h2->ProjectionY(name, h2->GetXaxis()->FindBin(pt_min + 1e-3), h2->GetXaxis()->FindBin(pt_max - 1e-3), "e");
    h->SetDirectory(nullptr);
    return h;
}

void PrintDpt(TH1D *h, const char *label)
{
    double total = h->Integral();
    if (total <= 0)
    {
        std::cout << "  " << label << ": empty" << std::endl;
        return;
    }
    double peak = h->GetBinCenter(h->GetMaximumBin());
    TF1 gaus("core", "gaus", peak - 3, peak + 3);
    gaus.SetParameters(h->GetMaximum(), peak, 2);
    int status = h->Fit(&gaus, "QNR");
    double above = h->Integral(h->FindBin(5 + 1e-3), h->GetNbinsX()) / total;
    double below = h->Integral(1, h->FindBin(-5 - 1e-3)) / total;
    std::cout << Form("  %-9s mean %6.2f +- %.2f, sigma %5.2f +- %.2f, core sigma %5.2f +- %.2f%s, above +5 GeV %.2f%%, below -5 GeV %.2f%%, effective jets %.0f",
                      label, h->GetMean(), h->GetMeanError(), h->GetStdDev(), h->GetStdDevError(), std::abs(gaus.GetParameter(2)), gaus.GetParError(2),
                      status == 0 ? "" : " (fit failed)", 100 * above, 100 * below, h->GetEffectiveEntries()) << std::endl;
}

void Style(TH1D *h, int color)
{
    h->SetLineColor(color);
    h->SetMarkerColor(color);
    h->SetMarkerStyle(20);
    h->SetMarkerSize(0.7);
    h->SetLineWidth(2);
}

void DrawPair(TH1D *h_thermal, TH1D *h_oo, double xmin, double xmax, const char *title)
{
    double ymax = 0;
    for (TH1D *h : {h_thermal, h_oo})
    {
        if (h->Integral() > 0)
        {
            h->Scale(1. / h->Integral("width"));
        }
        ymax = std::max(ymax, h->GetMaximum());
    }
    Style(h_oo, kBlue + 1);
    Style(h_thermal, kRed + 1);
    h_oo->SetTitle(title);
    h_oo->GetXaxis()->SetRangeUser(xmin, xmax);
    h_oo->GetYaxis()->SetRangeUser(1e-5, 10 * ymax);
    gPad->SetLogy();
    gPad->SetLeftMargin(0.13);
    h_oo->DrawCopy("e");
    h_thermal->DrawCopy("e same");
}

void plot_thermal_check(std::string thermal, std::string embedding)
{
    gStyle->SetOptStat(0);

    TH2 *h_rho_thermal = GetH2(thermal, "cent_rho");
    TH2 *h_rho_oo = GetH2(embedding, "cent_rho");
    TH2 *h_dpt_thermal = GetH2(thermal, "residual_pp_pT_matched");
    TH2 *h_dpt_oo = GetH2(embedding, "residual_pp_pT_matched");
    if (!h_rho_thermal || !h_rho_oo || !h_dpt_thermal || !h_dpt_oo)
    {
        return;
    }

    TH1D *rho_thermal = h_rho_thermal->ProjectionX("rho_thermal", 1, -1, "e");
    TH1D *rho_oo = h_rho_oo->ProjectionX("rho_oo", 1, -1, "e");
    std::cout << Form("rho: thermal mean %.2f, sigma %.2f (%.0f events); OO mean %.2f, sigma %.2f GeV",
                      rho_thermal->GetMean(), rho_thermal->GetStdDev(), rho_thermal->GetEntries(), rho_oo->GetMean(), rho_oo->GetStdDev()) << std::endl;

    const std::vector<std::pair<int, int>> pt_bins = {{40, 60}, {60, 80}, {80, 100}, {40, 100}};
    for (const auto &[lo, hi] : pt_bins)
    {
        std::cout << Form("delta-pT, %d < pp pT < %d GeV", lo, hi) << std::endl;
        PrintDpt(GetDpt(h_dpt_thermal, lo, hi, Form("dpt_thermal_%d_%d", lo, hi)), "thermal");
        PrintDpt(GetDpt(h_dpt_oo, lo, hi, Form("dpt_oo_%d_%d", lo, hi)), "OO");
    }

    TCanvas *c = new TCanvas("c", "c", 1200, 500);
    c->Divide(2, 1);
    c->cd(1);
    DrawPair(rho_thermal, rho_oo, 0, 30, "Event #rho;#rho (GeV);Probability density");
    TLegend *l = new TLegend(0.55, 0.75, 0.88, 0.88);
    l->SetBorderSize(0);
    l->AddEntry(rho_thermal, "thermal background", "lp");
    l->AddEntry(rho_oo, ("OO embedding, " + embedding).c_str(), "lp");
    l->Draw();
    c->cd(2);
    TH1D *dpt_thermal = GetDpt(h_dpt_thermal, 40, 100, "dpt_thermal");
    TH1D *dpt_oo = GetDpt(h_dpt_oo, 40, 100, "dpt_oo");
    DrawPair(dpt_thermal, dpt_oo, -20, 20, "Matched jets, 40 < #it{p}_{T}^{pp} < 100 GeV;#it{p}_{T}^{sub} #minus #it{p}_{T}^{pp} (GeV);Probability density");

    std::string tag = gSystem->BaseName(thermal.c_str());
    if (tag.size() > 5 && tag.substr(tag.size() - 5) == ".root")
    {
        tag = tag.substr(0, tag.size() - 5);
    }
    c->SaveAs(("output/thermal_check_" + tag + ".png").c_str());
}
