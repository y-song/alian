// Truth (PYTHIA particle-level) jet efficiency from embed_cs.py output, for pT and pT,g.
// For each version, two canvases:
//   spectra:    all gen jets, gen jets matched to a pp det jet, gen jets matched through to a combined jet
//   efficiency: gen -> pp det  (pp_gen_pT[g] / pp_gen_all_pT[g])
//               gen -> pp det -> combined  (pp_gen_pT[g]_matched / pp_gen_all_pT[g]), the unfolding efficiency
// Binomial errors (the histograms are nested).
//
// Example Usage:
// root -l 'plot/plot_gen_jet_eff.C("<jobid>")'
// Reads /rstorage/youqi/<jobid>/AnalysisResultsFinal.root, writes output/gen_jet_eff_{pT,pTg}[_spectra]_<jobid>.png

#include <iostream>
#include <string>

#include <TStyle.h>
#include <TCanvas.h>
#include <TH1.h>
#include <TLegend.h>
#include <TLine.h>
#include <TFile.h>

void SetStyle()
{
    gStyle->Reset("Plain");
    gStyle->SetOptTitle(0);
    gStyle->SetOptStat(0);
    gStyle->SetPalette(1);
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
    gStyle->SetHistLineColor(kRed);
    gStyle->SetFuncWidth(2);
    gStyle->SetFuncColor(kGreen);
    gStyle->SetLineWidth(2);
    gStyle->SetLabelSize(0.045, "xyz");
    gStyle->SetLabelOffset(0.01, "y");
    gStyle->SetLabelOffset(0.01, "x");
    gStyle->SetLabelColor(kBlack, "xyz");
    gStyle->SetTitleSize(0.05, "xyz");
    gStyle->SetTitleOffset(1.25, "y");
    gStyle->SetTitleOffset(1.2, "x");
    gStyle->SetTitleFillColor(kWhite);
    gStyle->SetTextSizePixels(26);
    gStyle->SetTextFont(42);
    gStyle->SetLegendBorderSize(0);
    gStyle->SetLegendFillColor(kWhite);
    gStyle->SetLegendFont(42);
}

void FormatHist(TH1 *hist, int markercolor = 1, int markerstyle = 8)
{
    hist->SetLineColor(markercolor);
    hist->SetMarkerColor(markercolor);
    hist->SetMarkerStyle(markerstyle);
    hist->SetMarkerSize(0.5);

    hist->GetYaxis()->SetTitleOffset(1.05);
    hist->GetYaxis()->SetTitleSize(0.042);
    hist->GetYaxis()->SetLabelSize(0.042);
    hist->GetYaxis()->SetLabelFont(42);
    hist->GetXaxis()->SetLabelFont(42);
    hist->GetYaxis()->SetTitleFont(42);
    hist->GetXaxis()->SetTitleFont(42);
    hist->GetXaxis()->SetTitleOffset(1.0);
    hist->GetXaxis()->SetTitleSize(0.042);
    hist->GetXaxis()->SetLabelSize(0.042);
}

void ProcessCanvas(TCanvas *Canvas)
{
    gStyle->SetOptStat(0);
    Canvas->SetHighLightColor(1);
    Canvas->SetFillColor(0);
    Canvas->SetBorderMode(0);
    Canvas->SetBorderSize(2);
    Canvas->SetTickx(1);
    Canvas->SetTicky(1);
    Canvas->SetFrameBorderMode(0);
    Canvas->SetFrameLineWidth(1);
    Canvas->SetFrameBorderMode(1);
}

// version: "pT" or "pTg"
void PlotVersion(TFile *f, std::string version, std::string file_name)
{
    std::string xtitle = (version == "pT") ? "p_{T}^{gen} (GeV/c)" : "p_{T,g}^{gen} (GeV/c)";

    TH1 *h_all = (TH1 *)f->Get(("pp_gen_all_" + version).c_str());
    TH1 *h_det = (TH1 *)f->Get(("pp_gen_" + version).c_str());
    TH1 *h_comb = (TH1 *)f->Get(("pp_gen_" + version + "_matched").c_str());
    if (!h_all || !h_det || !h_comb)
    {
        std::cerr << "Error: pp_gen histograms for " << version << " not found" << std::endl;
        return;
    }
    h_all->GetXaxis()->SetRangeUser(0, 200);
    h_det->GetXaxis()->SetRangeUser(0, 200);
    h_comb->GetXaxis()->SetRangeUser(0, 200);

    // --- spectra ---
    TCanvas *c = new TCanvas(("c_" + version).c_str(), ("c_" + version).c_str(), 700, 500);
    ProcessCanvas(c);
    c->cd();
    gPad->SetLogy();

    FormatHist(h_all, kBlue, kFullSquare);
    FormatHist(h_det, kRed, kFullCircle);
    FormatHist(h_comb, kGreen+2, kFullCircle);
    h_all->SetTitle((";" + xtitle + ";jet count").c_str());
    h_all->Draw();
    h_det->Draw("same");
    h_comb->Draw("same");

    TLegend *leg = new TLegend(0.45, 0.68, 0.88, 0.88);
    leg->AddEntry(h_all, "all gen jets", "p");
    leg->AddEntry(h_det, "matched to pp det", "p");
    leg->AddEntry(h_comb, "matched to pp det and combined", "p");
    leg->Draw();

    c->SaveAs(("output/gen_jet_eff_" + version + "_spectra_" + file_name + ".png").c_str());

    // --- efficiencies ---
    TH1 *h_eff_det = (TH1 *)h_det->Clone(("h_eff_det_" + version).c_str());
    h_eff_det->Divide(h_det, h_all, 1., 1., "B");
    TH1 *h_eff_comb = (TH1 *)h_comb->Clone(("h_eff_comb_" + version).c_str());
    h_eff_comb->Divide(h_comb, h_all, 1., 1., "B");

    TCanvas *c_eff = new TCanvas(("c_eff_" + version).c_str(), ("c_eff_" + version).c_str(), 700, 500);
    ProcessCanvas(c_eff);
    c_eff->cd();

    FormatHist(h_eff_det, kRed, kFullCircle);
    FormatHist(h_eff_comb, kGreen+2, kFullCircle);
    h_eff_det->SetTitle((";" + xtitle + ";efficiency").c_str());
    h_eff_det->SetMinimum(0.);
    h_eff_det->SetMaximum(1.2);
    h_eff_det->Draw("E");
    h_eff_comb->Draw("E same");

    TLine *line = new TLine(0, 1, 200, 1);
    line->SetLineStyle(2);
    line->Draw();

    TLegend *leg_eff = new TLegend(0.45, 0.20, 0.88, 0.35);
    leg_eff->AddEntry(h_eff_det, "gen #rightarrow pp det", "p");
    leg_eff->AddEntry(h_eff_comb, "gen #rightarrow pp det #rightarrow combined", "p");
    leg_eff->Draw();

    c_eff->SaveAs(("output/gen_jet_eff_" + version + "_" + file_name + ".png").c_str());
}

void plot_gen_jet_eff(std::string file_name)
{
    SetStyle();

    std::string infile = "/rstorage/youqi/" + file_name + "/AnalysisResultsFinal.root";
    TFile *f = new TFile(infile.c_str(), "READ");
    if (!f || f->IsZombie())
    {
        std::cerr << "Error: cannot open " << infile << std::endl;
        return;
    }

    PlotVersion(f, "pT", file_name);
    PlotVersion(f, "pTg", file_name);
}
