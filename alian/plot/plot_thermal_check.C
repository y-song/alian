// Thermal background against OO embedding (both from embed_cs.py): event rho (cent_rho, unweighted)
// and delta-pT of the matched jets (residual_pp_pT_matched) for 40 < pp pT < 100 GeV.
// Prints mean, standard deviation, core width (Gaussian fit within 3 GeV of the peak) and the tails.
// Saves output/thermal_check_rho_<tag>.pdf and output/thermal_check_dpT_<tag>.pdf (tag: job ID or file name).
// Example Usage: root -l -b -q 'plot/plot_thermal_check.C("output/thermal_test.root", "64001287")'
// Each argument is a job ID (its AnalysisResultsFinal.root is read) or a path ending in .root.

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
#include <TLine.h>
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

// Style, legend and axis settings as in plot_dpt.C
void SetStyle()
{
    gStyle->Reset("Plain");
    gStyle->SetOptTitle(1);
    gStyle->SetOptStat(0);
    gStyle->SetCanvasColor(10);
    gStyle->SetCanvasBorderMode(0);
    gStyle->SetFrameLineWidth(1);
    gStyle->SetFrameFillColor(kWhite);
    gStyle->SetPadColor(10);
    gStyle->SetPadTickX(1);
    gStyle->SetPadTickY(1);
    gStyle->SetPadBottomMargin(0.15);
    gStyle->SetPadLeftMargin(0.15);
    gStyle->SetHistLineWidth(1);
    gStyle->SetLineWidth(1);
    gStyle->SetTitleFillColor(kWhite);
    gStyle->SetTextFont(42);
    gStyle->SetLegendBorderSize(0);
    gStyle->SetLegendFillColor(kWhite);
    gStyle->SetLegendFont(42);
}

void FormatHist(TLegend *l, TH1 *hist, const char *text, int color)
{
    hist->SetMarkerSize(0.8);
    hist->SetMarkerStyle(8);
    hist->SetMarkerColor(color);
    hist->SetLineColor(color);
    for (TAxis *axis : {hist->GetXaxis(), hist->GetYaxis()})
    {
        axis->SetTitleFont(42);
        axis->SetLabelFont(42);
        axis->SetTitleSize(0.035);
        axis->SetLabelSize(0.035);
    }
    hist->GetXaxis()->SetTitleOffset(1.1);
    hist->GetYaxis()->SetTitleOffset(1.5);
    l->AddEntry(hist, text, "pl");
}

// Thin dotted vertical lines at +/- xcut on the current (log y) pad
void DrawCutLines(double xcut)
{
    gPad->Update(); // pad range is not computed until the pad is painted
    for (double x : {-xcut, xcut})
    {
        TLine *line = new TLine(x, std::pow(10, gPad->GetUymin()), x, std::pow(10, gPad->GetUymax()));
        line->SetLineStyle(3);
        line->SetLineWidth(1);
        line->SetLineColor(kBlack);
        line->Draw("same");
    }
}

// Both distributions, normalized to unit area. symbol: quantity in the mean / sigma legend rows;
// xcut > 0 draws dotted lines at +/- xcut.
void DrawPair(TH1D *h_thermal, TH1D *h_oo, double xmin, double xmax, const char *title, const char *symbol,
              const std::vector<std::string> &info, double legend_x, double xcut, const std::string &outfile)
{
    TCanvas *c = new TCanvas(outfile.c_str(), "", 700, 500);
    c->cd();
    gPad->SetLogy();

    TLegend *l = new TLegend(legend_x, 0.56, legend_x + 0.31, 0.88, "");
    l->SetTextSize(0.028);
    l->SetFillStyle(0);
    for (const std::string &line : info)
    {
        l->AddEntry("NULL", line.c_str(), "h");
    }
    l->AddEntry("NULL", "", "h");

    h_oo->SetTitle(title);
    const std::vector<TH1D *> hists = {h_oo, h_thermal};
    const std::vector<const char *> labels = {"OO embedding", "Thermal background"};
    const std::vector<int> colors = {kBlue + 2, kRed + 2};
    for (size_t i = 0; i < hists.size(); i++)
    {
        TH1D *h = hists[i];
        // full-range values: SetRangeUser below would change them
        double mean = h->GetMean();
        double sigma = h->GetStdDev();
        if (h->Integral() > 0)
        {
            h->Scale(1. / h->Integral("width"));
        }
        FormatHist(l, h, labels[i], colors[i]);
        l->AddEntry("NULL", Form("#LT%s#GT = %.2f GeV, #sigma(%s) = %.2f", symbol, mean, symbol, sigma), "h");
    }
    h_oo->GetXaxis()->SetRangeUser(xmin, xmax);
    h_oo->GetYaxis()->SetRangeUser(1e-4, 1.);
    h_oo->Draw();
    h_thermal->Draw("same");
    l->Draw("same");
    if (xcut > 0)
    {
        DrawCutLines(xcut);
    }
    c->SaveAs(outfile.c_str());
}

void plot_thermal_check(std::string thermal, std::string embedding)
{
    SetStyle();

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

    std::string tag = gSystem->BaseName(thermal.c_str());
    if (tag.size() > 5 && tag.substr(tag.size() - 5) == ".root")
    {
        tag = tag.substr(0, tag.size() - 5);
    }
    const std::string info_bkg = "pp jets + background 0#minus10%";
    DrawPair(rho_thermal, rho_oo, 0, 30, "Event #rho;#rho [GeV];Probability density", "#rho",
             {info_bkg}, 0.57, 0, "output/thermal_check_rho_" + tag + ".pdf");
    DrawPair(GetDpt(h_dpt_thermal, 40, 100, "dpt_thermal"), GetDpt(h_dpt_oo, 40, 100, "dpt_oo"), -40, 40,
             "Residual (matched);#deltap_{T} = p_{T}^{combined sub} #minus p_{T}^{pp} [GeV];Probability density", "#deltap_{T}",
             {info_bkg, "charged jets, anti-#it{k}_{T}, #it{R} = 0.4", "40 < #it{p}_{T}^{pp} < 100 GeV"}, 0.16, 5,
             "output/thermal_check_dpT_" + tag + ".pdf");
}
