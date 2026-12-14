#include <iostream>
#include <cmath>
#include <vector>
#include <TFile.h>
#include <TH1.h>
#include <TH2.h>
#include <TH3.h>
#include <TSystem.h>
#include <TString.h>
#include <RooUnfoldBayes.h>
#include <RooUnfoldResponse.h>
// location: /home/youqi/yasp/software/bundle/hepbase/roounfold/default/include/RooUnfoldBayes.h

// Number of det pT,g bins (x axis) below det_min. det_min must be a bin edge; returns -1 if not.
static int n_det_bins_below(const TAxis* ax, double det_min)
{
    for (int ix = 1; ix <= ax->GetNbins() + 1; ++ix)
    {
        if (std::fabs(ax->GetBinLowEdge(ix) - det_min) < 1e-6)
        {
            return ix - 1;
        }
    }
    return -1;
}

// Set all (R_L, w) bins of the first n_cut x (pT,g) bins of h3 to zero, under/overflow in R_L and w included.
static void zero_det_bins(TH3* h3, int n_cut)
{
    for (int ix = 1; ix <= n_cut; ++ix)
    {
        for (int iy = 0; iy <= h3->GetNbinsY() + 1; ++iy)
        {
            for (int iz = 0; iz <= h3->GetNbinsZ() + 1; ++iz)
            {
                h3->SetBinContent(ix, iy, iz, 0.0);
                h3->SetBinError(ix, iy, iz, 0.0);
            }
        }
    }
}

// Copy of a 3D response without the det pT,g bins below det_min. Their matched pairs are
// removed from the matrix and the measured distribution but kept in the truth distribution,
// so RooUnfold counts them as misses.
static RooUnfoldResponse* truncate_det_pt(RooUnfoldResponse* response, int n_cut, const char* name)
{
    TH3* h3_meas = (TH3*) response->Hmeasured()->Clone(TString::Format("%s_measured", name));
    TH1* h3_truth = (TH1*) response->Htruth()->Clone(TString::Format("%s_truth", name));
    TH2* h2_resp = (TH2*) response->Hresponse()->Clone(TString::Format("%s_matrix", name));

    const int nx = h3_meas->GetNbinsX();
    const double matched_before = h2_resp->Integral(1, h2_resp->GetNbinsX(), 1, h2_resp->GetNbinsY());
    for (int im = 0; im < h2_resp->GetNbinsX(); ++im)
    {
        if (im % nx >= n_cut)
        {
            continue;
        }
        for (int it = 0; it <= h2_resp->GetNbinsY() + 1; ++it)
        {
            h2_resp->SetBinContent(im + 1, it, 0.0);
            h2_resp->SetBinError(im + 1, it, 0.0);
        }
    }
    zero_det_bins(h3_meas, n_cut);
    const double matched_after = h2_resp->Integral(1, h2_resp->GetNbinsX(), 1, h2_resp->GetNbinsY());

    std::cout << name << ": matched pairs kept in the matrix " << matched_after << " / " << matched_before
              << " (" << (matched_before > 0 ? matched_after / matched_before : 0.0) << "), truth total "
              << h3_truth->Integral() << " unchanged" << std::endl;

    return new RooUnfoldResponse(h3_meas, h3_truth, h2_resp, name, name);
}

// det_min: lower det pT,g edge (a bin edge); matched pairs below it become misses. Match unfold1D.C.
// purity_with_oo: true = matched / (all + oo), removes OO pairs; false = matched / all.
void unfold_test(int iter = 3, double det_min = 40, bool purity_with_oo = true)
{
    TH1::SetDefaultSumw2(true);

    // Error treatment for unfolding
    RooUnfold::ErrorTreatment errorTreatment = RooUnfold::kCovariance;

    // --- response matrix ---
    TFile* f = new TFile("/rstorage/youqi/2067336/AnalysisResultsFinal.root");

    // --- data ---
    TFile* f_data = new TFile("/rstorage/youqi/2067213/AnalysisResultsFinal.root");

    // --- output ---
    TFile* fout = new TFile(TString::Format("/home/youqi/alian/alian/output/unfold3D_test_det%g_%s.root", det_min, purity_with_oo ? "withOO" : "detOnly"), "RECREATE");

    std::vector<std::string> objects = {"aa", "ab", "bb"};

    for (const auto& obj : objects)
    {

        const char* o = obj.c_str();
        std::cout << "=== processing " << obj << " ===" << std::endl;
        fout->cd();

        TH3D* h3_data = (TH3D*) f_data->Get(TString::Format("h3_data_eec_%s", o));
        if (!h3_data)
        {
            std::cerr << "Error: h3_data_eec_" << o << " not found in " << f_data->GetName() << std::endl;
            return;
        }
        h3_data = (TH3D*) h3_data->Clone(TString::Format("h3_data_eec_corrected_%s", o));

        // det pT,g truncation: data below det_min are not unfolded
        const int n_cut = n_det_bins_below(h3_data->GetXaxis(), det_min);
        if (n_cut < 0)
        {
            std::cerr << "Error: det_min = " << det_min << " is not a det pT,g bin edge of h3_data_eec_" << o << std::endl;
            return;
        }
        zero_det_bins(h3_data, n_cut);

        // pair purity correction
        TH3D* purity = nullptr;
        TH3D* h3_reco_matched = (TH3D*) f->Get(TString::Format("h3_reco_matched_eec_%s", o));
        TH3D* h3_reco_all = (TH3D*) f->Get(TString::Format("h3_reco_all_eec_%s", o));
        if (!h3_reco_matched || !h3_reco_all)
        {
            std::cerr << "Error: h3_reco_matched_eec_" << o << " or h3_reco_all_eec_" << o << " not found in " << f->GetName() << std::endl;
            return;
        }
        // denominator: all det pairs incl. OO (old definition) or pp-pp pairs only (detector-only)
        TH3D* h3_purity_den = (TH3D*) h3_reco_all->Clone(TString::Format("purity_den_%s", o));
        TH3D* h3_reco_oo = (TH3D*) f->Get(TString::Format("h3_reco_oo_eec_%s", o));
        if (purity_with_oo && h3_reco_oo)
        {
            h3_purity_den->Add(h3_reco_oo);
        }
        else if (!purity_with_oo && !h3_reco_oo)
        {
            std::cerr << "Error: purity_with_oo = false needs h3_reco_oo_eec_" << o << " (jobs before the reco_oo split have OO pairs in reco_all)" << std::endl;
            return;
        }
        purity = (TH3D*) h3_reco_matched->Clone(TString::Format("purity_%s", o));
        purity->Divide(h3_reco_matched, h3_purity_den, 1, 1, "B"); // (reco_matched / denominator)
        h3_data->Multiply(purity);

        // unfolding
        RooUnfoldResponse* response_full = (RooUnfoldResponse*) f->Get(TString::Format("response_roounfold_eec_%s", o));
        if (!response_full)
        {
            std::cerr << "Error: response_roounfold_eec_" << o << " not found in " << f->GetName() << std::endl;
            return;
        }
        if (n_det_bins_below(response_full->Hmeasured()->GetXaxis(), det_min) != n_cut)
        {
            std::cerr << "Error: det pT,g binning of response_roounfold_eec_" << o << " differs from h3_data_eec_" << o << std::endl;
            return;
        }
        RooUnfoldResponse* response = truncate_det_pt(response_full, n_cut, TString::Format("response_eec_%s_det%g", o, det_min));
        for (int i = 1; i <= iter; ++i)
        {
            // Unfold the 3D histogram
            RooUnfoldBayes unfold(response, h3_data, i);
            TH3* hunf = (TH3*)unfold.Hunfold(errorTreatment);

            std::cout << "unfolded" << std::endl;

            // Clone and name histograms
            TH3* htempUnf = (TH3*) hunf->Clone(TString::Format("Bayesian_Unfolded_%s_iter%d", o, i));            

            // Write histograms to output file
            htempUnf->Write();

            std::cout << "written" << std::endl;
        }

        purity->Write();
        h3_data->Write();
    }

    fout->Close();

}