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
// example usage (no truncation): root -l 'unfold.C("2067369","2067402",3)'
// with det pT,g > 40 truncation: root -l 'unfold.C("2067369","2067402",3,false,false,40,true)'
// trivial closure (same MC for response and pseudo-data): root -l 'unfold.C("2067995","2067995",3,true)'
// thermal closure (response from half 0, pseudo-data from half 1): root -l 'unfold.C("64058288","64058288",3,true,true)'

// Perlmutter paths (Hiccup: /rstorage/youqi and /home/youqi/alian/alian/output)
static const char* IN_DIR = "/global/cfs/projectdirs/alice/alicepro/hiccup/rstorage/alice/AnalysisResults/youqi";
static const char* OUT_DIR = "/global/cfs/cdirs/alice/youqi/alian/alian/output";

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

// det pT,g truncation of the data and the response together. Zeroes the first n_cut det pT,g bins
// of h3_data in place and returns a copy of the response without them. Their matched pairs are
// removed from the matrix and the measured distribution but kept in the truth distribution,
// so RooUnfold counts them as misses.
static RooUnfoldResponse* truncate_det_pt(RooUnfoldResponse* response, TH3* h3_data, int n_cut, const char* name)
{
    zero_det_bins(h3_data, n_cut);

    TH3* h3_meas = (TH3*) response->Hmeasured()->Clone(TString::Format("%s_measured", name));
    TH3* h3_truth = (TH3*) response->Htruth()->Clone(TString::Format("%s_truth", name));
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

// Pair purity = reco_matched / (reco_all + reco_oo): it also removes the pairs with an OO track.
// closure_test: true = data_file_name is an embedding job. Its det pairs (reco_all + reco_oo) replace the data,
// and two truths are saved to compare with:
//   h3_pseudodata_eec_matched_truth_<obj>    all gen pairs in matched jets: compare with Bayesian_Unfolded_<obj>_iter<i>
//   h3_pseudodata_eec_all_truth_<obj>  all gen pairs in all gen jets: compare after also dividing the unfolded pairs
//                                    by Htruth / h3_gen_all of the response job (done in the notebook, as for data)
// thermal_closure_test: true = the pseudo-data are the det pairs of ALL combined jets, matched or not (h3_data_eec), from half 1,
// and the response and purity come from half 0. Needs closure_test = true.
// det_min: lower det pT,g edge (a bin edge); matched pairs below it become misses. Match unfold1D.C.
// truncate: true = drop the det pT,g bins below det_min from both the data and the response (their
// matched pairs become misses); false = no det pT,g truncation, det_min is ignored.
void unfold(std::string rm_file_name, std::string data_file_name, int iter = 3, bool closure_test = false, bool thermal_closure_test = false, double det_min = 20, bool truncate = false)
{
    if (thermal_closure_test && !closure_test)
    {
        std::cerr << "incompatible flags: thermal_closure_test needs closure_test = true" << std::endl;
        return;
    }
    
    const char* rm_part = thermal_closure_test ? "Half0" : "Final";
    const char* data_part = thermal_closure_test ? "Half1" : "Final";

    TH1::SetDefaultSumw2(true);

    // Error treatment for unfolding
    RooUnfold::ErrorTreatment errorTreatment = RooUnfold::kCovariance;

    // --- response matrix ---
    TFile* f = new TFile(TString::Format("%s/%s/AnalysisResults%s.root", IN_DIR, rm_file_name.c_str(), rm_part));

    // --- data ---
    TFile* f_data = new TFile(TString::Format("%s/%s/AnalysisResults%s.root", IN_DIR, data_file_name.c_str(), data_part));

    // --- output ---
    TString trunc_tag = truncate ? TString::Format("_det%g", det_min) : TString("");
    TString out_name;
    if (thermal_closure_test)
    {
        out_name = TString::Format("unfold3D_thermal_closure_test%s_rm%s_pseudo%s.root", trunc_tag.Data(), rm_file_name.c_str(), data_file_name.c_str());
    }
    else if (closure_test)
    {
        out_name = TString::Format("unfold3D_trivial_closure_test%s_rm%s_pseudo%s.root", trunc_tag.Data(), rm_file_name.c_str(), data_file_name.c_str());
    }
    else
    {
        out_name = TString::Format("unfold3D%s_rm%s.root", trunc_tag.Data(), rm_file_name.c_str());
    }
    TFile* fout = new TFile(TString::Format("%s/%s", OUT_DIR, out_name.Data()), "RECREATE");

    std::vector<std::string> objects = {"aa", "ab", "bb"};

    for (const auto& obj : objects)
    {

        const char* o = obj.c_str();
        std::cout << "=== processing " << obj << " ===" << std::endl;
        fout->cd();

        TString h3_data_name;
        if (thermal_closure_test)
        {
            h3_data_name = "h3_data_eec_%s";
        }
        else if (closure_test)
        {
            h3_data_name = "h3_reco_all_eec_%s";
        }
        else
        {
            h3_data_name = "h3_data_eec_%s";
        }
        h3_data_name = TString::Format(h3_data_name.Data(), o);
        TH3D* h3_data = (TH3D*) f_data->Get(h3_data_name);
        if (!h3_data)
        {
            std::cerr << "Error: " << h3_data_name << " not found in " << f_data->GetName() << std::endl;
            return;
        }
        h3_data = (TH3D*) h3_data->Clone(TString::Format(closure_test ? "h3_pseudodata_eec_%s_corrected" : "h3_data_eec_%s_corrected", o));
        
        TH3D* h3_pseudo_oo = nullptr;
        TH3* h3_data_matched_truth = nullptr;
        TH3* h3_data_all_truth = nullptr;
        if (closure_test)
        {
            h3_pseudo_oo = (TH3D*) f_data->Get(TString::Format("h3_reco_oo_eec_%s", o)); // all reco pairs with at least one OO track
            h3_data_all_truth = (TH3D*) f_data->Get(TString::Format("h3_gen_all_eec_%s", o));
            RooUnfoldResponse* response_pseudo = (RooUnfoldResponse*) f_data->Get(TString::Format("response_roounfold_eec_%s", o));
            if (!h3_pseudo_oo || !response_pseudo || !h3_data_all_truth)
            {
                std::cerr << "Error: h3_reco_oo_eec_" << o << ", response_roounfold_eec_" << o << " or h3_gen_all_eec_" << o << " not found in " << f_data->GetName() << std::endl;
                return;
            }
            if (!thermal_closure_test)
            {
                h3_data->Add(h3_pseudo_oo); // all reco pairs in matched jets
            }
            h3_data_matched_truth = (TH3*) response_pseudo->Htruth()->Clone(TString::Format("h3_pseudodata_eec_matched_truth_%s", o)); // all gen pairs in matched jets
            h3_data_all_truth = (TH3*) h3_data_all_truth->Clone(TString::Format("h3_pseudodata_eec_all_truth_%s", o)); // all gen pairs in all gen jets
        }

        // pair purity correction
        TH3D* purity = nullptr;
        TH3D* h3_reco_matched = (TH3D*) f->Get(TString::Format("h3_reco_matched_eec_%s", o));
        TH3D* h3_reco_all = (TH3D*) f->Get(TString::Format("h3_reco_all_eec_%s", o)); // all reco pairs from pp-pp only
        if (!h3_reco_matched || !h3_reco_all)
        {
            std::cerr << "Error: h3_reco_matched_eec_" << o << " or h3_reco_all_eec_" << o << " not found in " << f->GetName() << std::endl;
            return;
        }
        TH3D* h3_purity_den = (TH3D*) h3_reco_all->Clone(TString::Format("purity_den_%s", o));
        TH3D* h3_reco_oo = (TH3D*) f->Get(TString::Format("h3_reco_oo_eec_%s", o));
        if (!h3_reco_oo)
        {
            std::cerr << "Error: h3_reco_oo_eec_" << o << " not found in " << f->GetName() << std::endl;
            return;
        }
        h3_purity_den->Add(h3_reco_oo); // all reco pairs in matched jets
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
        RooUnfoldResponse* response = response_full;
        if (truncate)
        {
            // det pT,g truncation: data and response below det_min are not unfolded
            const int n_cut = n_det_bins_below(h3_data->GetXaxis(), det_min);
            if (n_cut < 0)
            {
                std::cerr << "Error: det_min = " << det_min << " is not a det pT,g bin edge of h3_data_eec_" << o << std::endl;
                return;
            }
            if (n_det_bins_below(response_full->Hmeasured()->GetXaxis(), det_min) != n_cut)
            {
                std::cerr << "Error: det pT,g binning of response_roounfold_eec_" << o << " differs from h3_data_eec_" << o << std::endl;
                return;
            }
            response = truncate_det_pt(response_full, h3_data, n_cut, TString::Format("response_eec_%s_det%g", o, det_min));
        }
        for (int i = 1; i <= iter; ++i)
        {
            // Unfold the 3D histogram
            RooUnfoldBayes unfold(response, h3_data, i);
            unfold.SetVerbose(0);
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
        if (closure_test)
        {
            h3_data_matched_truth->Write();
            h3_data_all_truth->Write();
        }
    }

    fout->Close();

}