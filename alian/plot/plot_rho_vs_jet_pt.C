// Event rho vs CS-subtracted jet pT, triggered data against embedding.
// Data: sub_pT_rho_cent (all CS jets). Embedding: sub_pT_rho_cent_matched (matched, weighted).
// Default: embedding as is (solid lines, full markers). As a check, also shown reweighted to the
// centrality distribution of the data jets in the same pT bin, in 1% bins (dashed, open markers).
// Errors: statistical, sqrt(sum of w^2), treating all jets as independent (default).
// Optional check: jackknife = true takes the errors from the spread between the job's output
// files instead, which allows for correlations between jets (e.g. OO events used several times).
// Example Usage: root -l -b -q 'plot/plot_rho_vs_jet_pt.C("<data jobid>", "<embedding jobid>")'
// With jackknife errors:  root -l -b -q 'plot/plot_rho_vs_jet_pt.C("<data jobid>", "<embedding jobid>", true)'

#include <iostream>
#include <string>
#include <vector>

#include <TCanvas.h>
#include <TFile.h>
#include <TGraphErrors.h>
#include <TH2.h>
#include <TH3.h>
#include <TLegend.h>
#include <TLatex.h>
#include <TLine.h>
#include <TStyle.h>
#include <TSystem.h>

const std::string BASE = "/global/cfs/projectdirs/alice/alicepro/hiccup/rstorage/alice/AnalysisResults/youqi/";
const std::vector<double> PT_BINS = {20, 30, 40, 60, 80, 100};
const int N_MERGE_LOW = 2; // the first bins of the rho shape plot are drawn as one (few entries)
const int NC = 10; // 1% centrality bins, 0-10%

TH3 *GetH3(const std::string &path, const char *name)
{
    TFile *f = TFile::Open(path.c_str(), "READ");
    if (!f || f->IsZombie())
    {
        std::cerr << "Cannot open " << path << std::endl;
        return nullptr;
    }
    TH3 *h = (TH3 *)f->Get(name);
    if (!h)
    {
        std::cerr << "No " << name << " in " << path << std::endl;
        delete f;
        return nullptr;
    }
    h->SetDirectory(nullptr);
    delete f;
    return h;
}

// h[ipt][ic][irho]: rho distribution per jet pT and centrality bin
typedef std::vector<std::vector<std::vector<double>>> Cube;

// Bin contents, or squared bin errors (sum of w^2) if squared_errors is true
Cube Reduce(TH3 *h, bool squared_errors = false)
{
    int nr = h->GetNbinsY();
    Cube c(PT_BINS.size() - 1, std::vector<std::vector<double>>(NC, std::vector<double>(nr, 0.)));
    for (int ix = 1; ix <= h->GetNbinsX(); ix++)
    {
        double pt = h->GetXaxis()->GetBinCenter(ix);
        int ipt = -1;
        for (size_t i = 0; i + 1 < PT_BINS.size(); i++) if (pt > PT_BINS[i] && pt < PT_BINS[i + 1]) ipt = i;
        if (ipt < 0) continue;
        for (int iz = 1; iz <= h->GetNbinsZ(); iz++)
        {
            int ic = (int)h->GetZaxis()->GetBinCenter(iz);
            if (ic < 0 || ic >= NC) continue;
            for (int iy = 1; iy <= nr; iy++)
            {
                double e = h->GetBinError(ix, iy, iz);
                c[ipt][ic][iy - 1] += squared_errors ? e * e : h->GetBinContent(ix, iy, iz);
            }
        }
    }
    return c;
}

void Add(Cube &a, const Cube &b, double s)
{
    for (size_t i = 0; i < a.size(); i++) for (size_t j = 0; j < a[i].size(); j++)
        for (size_t k = 0; k < a[i][j].size(); k++) a[i][j][k] += s * b[i][j][k];
}

double Sum(const std::vector<double> &v)
{
    double s = 0;
    for (double x : v) s += x;
    return s;
}

// Unit-sum rho distribution in one pT bin; w = target centrality fractions (empty: as is)
std::vector<double> RhoDist(const Cube &c, int ipt, const std::vector<double> &w)
{
    std::vector<double> out(c[ipt][0].size(), 0.);
    for (int ic = 0; ic < NC; ic++)
    {
        double n = Sum(c[ipt][ic]);
        double s = w.empty() ? 1. : (n > 0 ? w[ic] / n : 0.);
        for (size_t k = 0; k < out.size(); k++) out[k] += s * c[ipt][ic][k];
    }
    double t = Sum(out);
    if (t > 0) for (double &x : out) x /= t;
    return out;
}

std::vector<double> CentFractions(const Cube &c, int ipt)
{
    std::vector<double> w(NC);
    double t = 0;
    for (int ic = 0; ic < NC; ic++)
    {
        w[ic] = Sum(c[ipt][ic]);
        t += w[ic];
    }
    if (t > 0) for (double &x : w) x /= t;
    return w;
}

void MeanWidth(const std::vector<double> &d, const TAxis &ax, double &mean, double &width)
{
    double m = 0, m2 = 0;
    for (size_t k = 0; k < d.size(); k++)
    {
        double r = ax.GetBinCenter(k + 1);
        m += d[k] * r;
        m2 += d[k] * r * r;
    }
    mean = m; width = std::sqrt(std::max(0., m2 - m * m));
}

// Delete-one jackknife error of a set of leave-one-out values
double Jack(const std::vector<double> &v)
{
    double m = 0, s = 0; int n = v.size();
    if (n < 2) return 0;
    for (double x : v) m += x / n;
    for (double x : v) s += (x - m) * (x - m);
    return std::sqrt(s * (n - 1) / n);
}

// Per-bin jackknife errors of the unit-sum rho distribution in one pT bin
std::vector<double> RhoDistErr(const std::vector<Cube> &leave_one_out, int ipt, const std::vector<double> &w)
{
    std::vector<std::vector<double>> dists;
    for (auto &c : leave_one_out)
    {
        dists.push_back(RhoDist(c, ipt, w));
    }
    std::vector<double> err(dists[0].size());
    for (size_t k = 0; k < err.size(); k++)
    {
        std::vector<double> v;
        for (auto &x : dists)
        {
            v.push_back(x[k]);
        }
        err[k] = Jack(v);
    }
    return err;
}

// Independent errors of RhoDist (err) and of its mean (err_mean), for all jets independent.
// c = contents, c2 = sum of w^2, w = target centrality fractions (empty: as is)
void IndependentErr(const Cube &c, const Cube &c2, int ipt, const std::vector<double> &w, const TAxis &ax,
                    std::vector<double> &err, double &err_mean)
{
    size_t nr = c[ipt][0].size();
    // groups that are normalized separately: each centrality bin if reweighted, else all together
    std::vector<std::vector<double>> n = c[ipt], n2 = c2[ipt];
    std::vector<double> f = w;
    if (w.empty())
    {
        for (int ic = 1; ic < NC; ic++)
        {
            for (size_t k = 0; k < nr; k++)
            {
                n[0][k] += n[ic][k];
                n2[0][k] += n2[ic][k];
            }
        }
        n.resize(1);
        n2.resize(1);
        f = {1.};
    }
    std::vector<double> var(nr, 0.);
    double var_mean = 0;
    for (size_t g = 0; g < n.size(); g++)
    {
        double tot = Sum(n[g]), tot2 = Sum(n2[g]);
        if (tot <= 0)
        {
            continue;
        }
        double mean = 0;
        for (size_t k = 0; k < nr; k++)
        {
            mean += n[g][k] / tot * ax.GetBinCenter(k + 1);
        }
        double scale = f[g] * f[g] / (tot * tot);
        for (size_t k = 0; k < nr; k++)
        {
            double p = n[g][k] / tot, dr = ax.GetBinCenter(k + 1) - mean;
            var[k] += scale * (n2[g][k] * (1 - 2 * p) + p * p * tot2); // weighted binomial
            var_mean += scale * n2[g][k] * dr * dr;
        }
    }
    err.assign(nr, 0.);
    for (size_t k = 0; k < nr; k++)
    {
        err[k] = std::sqrt(std::max(0., var[k]));
    }
    err_mean = std::sqrt(var_mean);
}

// Jackknife version of IndependentErr
void JackknifeErr(const std::vector<Cube> &leave_one_out, int ipt, const std::vector<double> &w, const TAxis &ax,
                  std::vector<double> &err, double &err_mean)
{
    err = RhoDistErr(leave_one_out, ipt, w);
    std::vector<double> means;
    for (auto &c : leave_one_out)
    {
        double m, width;
        MeanWidth(RhoDist(c, ipt, w), ax, m, width);
        means.push_back(m);
    }
    err_mean = Jack(means);
}

// One job: contents, sum of w^2 and the pT-rho map from the merged file
struct Sample
{
    Cube c, c2;
    std::vector<Cube> leave_one_out; // only filled for the jackknife
    TAxis *ax = nullptr;
    TH2 *h2 = nullptr;
};

bool Load(Sample &s, const std::string &job, const char *name, bool jackknife)
{
    TH3 *h = GetH3(BASE + job + "/AnalysisResultsFinal.root", name);
    if (!h)
    {
        return false;
    }
    s.c = Reduce(h);
    s.c2 = Reduce(h, true);
    s.ax = (TAxis *)h->GetYaxis()->Clone();
    s.h2 = (TH2 *)h->Project3D("yx")->Clone(Form("h2_%s", job.c_str()));
    s.h2->SetDirectory(nullptr);
    delete h;
    if (!jackknife)
    {
        return true;
    }
    for (int i = 0;; i++)
    {
        std::string p = BASE + job + "/" + std::to_string(i) + "/out.root";
        if (gSystem->AccessPathName(p.c_str()))
        {
            break;
        }
        TH3 *hi = GetH3(p, name);
        if (!hi)
        {
            return false;
        }
        Cube c = s.c;
        Add(c, Reduce(hi), -1.);
        s.leave_one_out.push_back(c);
        delete hi;
    }
    std::cout << job << ": jackknife over " << s.leave_one_out.size() << " files" << std::endl;
    if (s.leave_one_out.size() < 2)
    {
        std::cerr << "The jackknife needs the per-file outputs of job " << job << std::endl;
        return false;
    }
    return true;
}

void GetErr(const Sample &s, int ipt, const std::vector<double> &w, bool jackknife, std::vector<double> &err, double &err_mean)
{
    if (jackknife)
    {
        JackknifeErr(s.leave_one_out, ipt, w, *s.ax, err, err_mean);
    }
    else
    {
        IndependentErr(s.c, s.c2, ipt, w, *s.ax, err, err_mean);
    }
}

// Probability density from bin probabilities p and errors err, with the first N_MERGE_LOW bins combined
TH1D *DrawnRhoHist(const char *name, const std::vector<double> &p, const std::vector<double> &err, const TAxis &ax)
{
    std::vector<double> edges = {ax.GetBinLowEdge(1)};
    for (int k = N_MERGE_LOW; k <= ax.GetNbins(); k++)
    {
        edges.push_back(ax.GetBinUpEdge(k));
    }
    TH1D *h = new TH1D(name, ";#rho (GeV);Probability density", edges.size() - 1, edges.data());
    for (int b = 1; b <= h->GetNbinsX(); b++)
    {
        int first = b == 1 ? 0 : b + N_MERGE_LOW - 2;
        int last = b + N_MERGE_LOW - 2;
        double sum = 0, err2 = 0;
        for (int k = first; k <= last; k++)
        {
            sum += p[k];
            err2 += err[k] * err[k];
        }
        // set the error explicitly: without this ROOT uses sqrt(content), meaningless for a density
        h->SetBinContent(b, sum / h->GetBinWidth(b));
        h->SetBinError(b, std::sqrt(err2) / h->GetBinWidth(b));
    }
    return h;
}

void plot_rho_vs_jet_pt(std::string data_job, std::string emb_job, bool jackknife = false)
{
    gStyle->SetOptStat(0); gStyle->SetOptTitle(0); gStyle->SetPalette(kBird);
    gStyle->SetPadTickX(1); gStyle->SetPadTickY(1); gStyle->SetLegendBorderSize(0);

    Sample data, emb;
    if (!Load(data, data_job, "sub_pT_rho_cent", jackknife) || !Load(emb, emb_job, "sub_pT_rho_cent_matched", jackknife))
    {
        return;
    }
    const Cube &D = data.c, &E = emb.c;
    TAxis *ax = data.ax, *axE = emb.ax;
    TH2 *h2D = data.h2, *h2E = emb.h2;
    std::cout << "Errors: " << (jackknife ? "jackknife" : "independent, sqrt(sum w^2)") << std::endl;
    std::cout << "rho axis: " << ax->GetNbins() << " bins, " << ax->GetXmin() << "-" << ax->GetXmax() << " GeV" << std::endl;

    int np = PT_BINS.size() - 1;
    TGraphErrors *gD = new TGraphErrors(), *gR = new TGraphErrors(), *gE = new TGraphErrors(), *gDiff = new TGraphErrors();
    TCanvas *cs = new TCanvas("cs", "", 1300, 800); cs->Divide(3, 2, 0.001, 0.001);
    printf("%-9s %9s | %-13s %-13s %-13s | %-13s | %6s %6s\n", "pT (GeV)", "N data", "data", "emb", "emb rewt", "data-emb", "RMS d", "RMS e");
    for (int i = 0; i < np; i++)
    {
        double md, wd, me, we, mr, wr;
        std::vector<double> frac = CentFractions(D, i);
        std::vector<double> pd = RhoDist(D, i, {}), pr = RhoDist(E, i, frac), pe = RhoDist(E, i, {});
        MeanWidth(pd, *ax, md, wd); MeanWidth(RhoDist(E, i, {}), *axE, me, we); MeanWidth(pr, *axE, mr, wr);
        std::vector<double> err_d, err_e, err_r;
        double ed, ee, er, n = 0;
        GetErr(data, i, {}, jackknife, err_d, ed);
        GetErr(emb, i, {}, jackknife, err_e, ee);
        GetErr(emb, i, frac, jackknife, err_r, er);
        for (int ic = 0; ic < NC; ic++) n += Sum(D[i][ic]);
        printf("%3.0f-%-5.0f %9.0f | %5.2f +- %4.2f %5.2f +- %4.2f %5.2f +- %4.2f | %5.2f +- %4.2f | %6.2f %6.2f\n", PT_BINS[i], PT_BINS[i + 1], n,
               md, ed, me, ee, mr, er, md - me, std::sqrt(ed * ed + ee * ee), wd, we);
        double x = 0.5 * (PT_BINS[i] + PT_BINS[i + 1]), dx = 0.5 * (PT_BINS[i + 1] - PT_BINS[i]);
        gD->SetPoint(i, x, md); gD->SetPointError(i, dx, ed);
        gE->SetPoint(i, x, me); gE->SetPointError(i, dx, ee);
        gR->SetPoint(i, x, mr); gR->SetPointError(i, dx, er);
        gDiff->SetPoint(i, x, md - me); gDiff->SetPointError(i, dx, std::sqrt(ed * ed + ee * ee));

        // rho shape in this pT bin
        TH1D *hd = DrawnRhoHist(Form("hd%d", i), pd, err_d, *ax);
        TH1D *hr = DrawnRhoHist(Form("hr%d", i), pr, err_r, *axE);
        TH1D *he = DrawnRhoHist(Form("he%d", i), pe, err_e, *axE); // embedding, default (no centrality reweighting)
        cs->cd(i + 1);
        // gPad->SetLogy();
        gPad->SetLeftMargin(0.12);
        gPad->SetRightMargin(0.02);
        gPad->SetTopMargin(0.02);
        gPad->SetBottomMargin(0.11);
        hd->SetLineColor(kBlack); hr->SetLineColor(kRed + 1); hd->SetLineWidth(2); hr->SetLineWidth(2);
        hd->GetXaxis()->SetRangeUser(0, 20);
        hd->SetMaximum(0.2);
        hd->SetMinimum(0);
        he->SetLineColor(kRed + 1);
        he->SetLineWidth(2);
        hr->SetLineStyle(kDashed);
        hd->Draw("hist e");
        hr->Draw("hist same"); // no error bars, to keep the plot readable
        he->Draw("hist e same");
        TLatex t; t.SetNDC(); t.SetTextSize(0.05); t.DrawLatex(0.16, 0.90, Form("%g < #it{p}_{T}^{sub} < %g GeV", PT_BINS[i], PT_BINS[i + 1]));
    }
    cs->cd(6);
    TLegend *ls = new TLegend(0.05, 0.5, 0.95, 0.8);
    ls->SetTextSize(0.06);
    ls->AddEntry(gPad->GetCanvas()->GetPad(1)->GetPrimitive("hd0"), "OO derived data, 0#minus10%", "l");
    ls->AddEntry(gPad->GetCanvas()->GetPad(1)->GetPrimitive("he0"), "pp + OO MB, 0#minus10%", "l");
    ls->AddEntry(gPad->GetCanvas()->GetPad(1)->GetPrimitive("hr0"), "pp + OO MB, reweighted", "l");
    ls->Draw();
    std::string tag = data_job + "_vs_" + emb_job + (jackknife ? "_jackknife" : "") + ".png";
    cs->SaveAs(("output/rho_shape_jet_pt_" + tag).c_str());

    TCanvas *cm = new TCanvas("cm", "", 800, 800);
    TPad *p1 = new TPad("p1", "", 0, 0.35, 1, 1), *p2 = new TPad("p2", "", 0, 0, 1, 0.35);
    p1->SetBottomMargin(0.02); p2->SetTopMargin(0.03); p2->SetBottomMargin(0.28);
    p1->SetLeftMargin(0.13); p2->SetLeftMargin(0.13); p1->Draw(); p2->Draw();
    p1->cd();
    TH1 *fr = p1->DrawFrame(PT_BINS.front(), 7, PT_BINS.back(), 13, ";;#LT#rho#GT (GeV)");
    fr->GetYaxis()->SetTitleSize(0.055); fr->GetXaxis()->SetLabelSize(0);
    gD->SetMarkerStyle(20); gE->SetMarkerStyle(20); gR->SetMarkerStyle(24);
    gE->SetMarkerColor(kRed + 1); gE->SetLineColor(kRed + 1); gR->SetMarkerColor(kRed + 1); gR->SetLineColor(kRed + 1);
    gD->Draw("P same"); gE->Draw("P same"); gR->Draw("P same");
    TLegend *l = new TLegend(0.16, 0.68, 0.7, 0.88);
    l->AddEntry(gD, "triggered data, 0#minus10%", "pl"); l->AddEntry(gE, "embedding", "pl"); l->AddEntry(gR, "embedding, centrality reweighted", "pl");
    l->Draw();
    p2->cd();
    TH1 *fr2 = p2->DrawFrame(PT_BINS.front(), -1.5, PT_BINS.back(), 1.5, ";#it{p}_{T}^{sub} (GeV);data #minus embedding");
    fr2->GetXaxis()->SetTitleSize(0.1); fr2->GetXaxis()->SetLabelSize(0.08); fr2->GetYaxis()->SetTitleSize(0.08); fr2->GetYaxis()->SetTitleOffset(0.7); fr2->GetYaxis()->SetLabelSize(0.08);
    TLine z; z.SetLineStyle(2); z.DrawLine(PT_BINS.front(), 0, PT_BINS.back(), 0);
    gDiff->SetMarkerStyle(20); gDiff->Draw("P same");
    cm->SaveAs(("output/rho_mean_jet_pt_" + tag).c_str());

    // 2D: each pT column normalized to 1
    TCanvas *c2 = new TCanvas("c2", "", 1400, 600); c2->Divide(2, 1);
    TH2 *hh[2] = {h2D, h2E}; const char *lab[2] = {"triggered data, 0#minus10%", "embedding, matched, 0#minus10%"};
    for (int j = 0; j < 2; j++)
    {
        TH2 *h = hh[j];
        for (int ix = 1; ix <= h->GetNbinsX(); ix++)
        {
            double s = h->Integral(ix, ix, 1, h->GetNbinsY());
            for (int iy = 1; iy <= h->GetNbinsY(); iy++) h->SetBinContent(ix, iy, s > 0 ? h->GetBinContent(ix, iy) / s : 0);
        }
        c2->cd(j + 1); gPad->SetRightMargin(0.15); gPad->SetLeftMargin(0.12); gPad->SetBottomMargin(0.12);
        h->GetXaxis()->SetRangeUser(PT_BINS.front(), PT_BINS.back()); h->GetYaxis()->SetRangeUser(0, 20);
        h->SetTitle(";#it{p}_{T}^{sub} (GeV);#rho (GeV);per-column probability");
        h->SetMinimum(0); h->SetMaximum(0.2); // same scale; single high-weight pairs exceed it
        h->Draw("colz");
        TLatex t; t.SetNDC(); t.SetTextSize(0.045); t.DrawLatex(0.15, 0.84, lab[j]);
    }
    c2->SaveAs(("output/rho_2d_jet_pt_" + tag).c_str());
}
