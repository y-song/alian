// Overlay the rho distributions of two jobs, in centrality bins.
// Solid lines: file_name1, dashed lines: file_name2.
// Example Usage: root -l 'plot/plot_rho.C("<jobid1>", "<jobid2>")'

#include <typeinfo>
#include <iostream>
#include <string>
#include <stdio.h>
#include <stdlib.h>

#include <TStyle.h>
#include <TCanvas.h>
#include <TH1.h>
#include <TH2.h>
#include <TLegend.h>
#include <TLine.h>
#include <TFile.h>

void SetStyle()
{
    gStyle->Reset("Plain");
    gStyle->SetOptTitle(0);
    gStyle->SetOptStat(0);
    gStyle->SetPalette(kBird);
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

// Project the cent_rho TH2 (x = rho, y = centrality) onto the rho axis for a
// centrality range, then normalize to a probability density (unit area).
TH1D *GetRhoPDF(TH2 *h2, double cent_lo, double cent_hi, int color, int style, const char *name)
{
    TH2 *h2_cut = (TH2 *)h2->Clone(Form("%s_cut", name));
    h2_cut->GetYaxis()->SetRangeUser(cent_lo, cent_hi);
    h2_cut->GetXaxis()->SetRangeUser(0, 50);
    TH1D *h = h2_cut->ProjectionX(name);
    h->Scale(1.0 / h->Integral("width"));
    h->GetXaxis()->ResetAttAxis("X"); // use gStyle, not the attributes saved in the file
    h->SetLineColor(color);
    h->SetLineStyle(style);
    h->SetLineWidth(2);
    return h;
}

TH2 *GetCentRho(std::string file_name)
{
    // std::string infile  = "/rstorage/youqi/" + file_name + "/AnalysisResultsFinal.root";
    std::string infile = "/global/cfs/projectdirs/alice/alicepro/hiccup/rstorage/alice/AnalysisResults/youqi/" + file_name + "/AnalysisResultsFinal.root";
    TFile *f = new TFile(infile.c_str(), "READ");
    return (TH2 *)f->Get("cent_rho");
}

// Legend entry with the mean rho (over the plotted range, 0-50 GeV). Empty histograms are skipped.
void AddRhoEntry(TLegend *l, TH1D *h, std::string file_name, const char *cent)
{
    if (h->GetEntries() == 0)
    {
        return;
    }
    l->AddEntry(h, Form("%s, %s%%, #LT#rho#GT = %.2f GeV", file_name.c_str(), cent, h->GetMean()), "l");
}

void plot_rho(std::string file_name1, std::string file_name2)
{
    SetStyle();

    TH2 *h_cent_rho1 = GetCentRho(file_name1);
    TH2 *h_cent_rho2 = GetCentRho(file_name2);

    TH1D *h1_0_10 = GetRhoPDF(h_cent_rho1, 0, 10, kBlue, kSolid, "rho1_cent_0_10");
    TH1D *h1_10_30 = GetRhoPDF(h_cent_rho1, 10, 30, kRed, kSolid, "rho1_cent_10_30");
    TH1D *h1_30_100 = GetRhoPDF(h_cent_rho1, 30, 100, kBlack, kSolid, "rho1_cent_30_100");

    TH1D *h2_0_10 = GetRhoPDF(h_cent_rho2, 0, 10, kBlue, kDashed, "rho2_cent_0_10");
    TH1D *h2_10_30 = GetRhoPDF(h_cent_rho2, 10, 30, kRed, kDashed, "rho2_cent_10_30");
    TH1D *h2_30_100 = GetRhoPDF(h_cent_rho2, 30, 100, kBlack, kDashed, "rho2_cent_30_100");

    TCanvas *c = new TCanvas();
    c->cd();

    gPad->SetLogy();
    h1_0_10->GetXaxis()->SetTitle("#rho (GeV)");
    h1_0_10->GetYaxis()->SetTitle("Probability density");
    h1_0_10->GetXaxis()->SetRangeUser(0, 50);
    h1_0_10->GetYaxis()->SetRangeUser(1e-5, 1);
    h1_0_10->Draw("hist");
    h1_10_30->Draw("hist same");
    h1_30_100->Draw("hist same");
    h2_0_10->Draw("hist same");
    h2_10_30->Draw("hist same");
    h2_30_100->Draw("hist same");

    TLegend *l = new TLegend(0.42, 0.62, 0.88, 0.88);
    AddRhoEntry(l, h1_0_10, file_name1, "0#minus10");
    AddRhoEntry(l, h1_10_30, file_name1, "10#minus30");
    AddRhoEntry(l, h1_30_100, file_name1, "30#minus100");
    AddRhoEntry(l, h2_0_10, file_name2, "0#minus10");
    AddRhoEntry(l, h2_10_30, file_name2, "10#minus30");
    AddRhoEntry(l, h2_30_100, file_name2, "30#minus100");
    l->Draw("same");

    std::string outname = "output/rho_" + file_name1 + "_vs_" + file_name2 + ".png";
    c->SaveAs(outname.c_str());

    // TH2 *h_sigma_rho = (TH2 *)h_cent_rho1->GetDirectory()->Get("sigma_rho");
    // h_sigma_rho->GetXaxis()->SetRangeUser(0, 30);
    // h_sigma_rho->GetXaxis()->SetTitle("#rho (GeV)");
    // h_sigma_rho->GetYaxis()->SetRangeUser(0, 10);
    // h_sigma_rho->GetYaxis()->SetTitle("#sigma (GeV)");
    // h_sigma_rho->GetZaxis()->SetRangeUser(1, 1e5);
    // h_sigma_rho->GetZaxis()->SetTitle("Event counts");

    // TCanvas *c2 = new TCanvas();
    // c2->cd();
    // gPad->SetLogz();
    // gPad->SetRightMargin(0.15);
    // h_sigma_rho->Draw("colz");
    // c2->SaveAs("output/sigma_rho.png");
}
