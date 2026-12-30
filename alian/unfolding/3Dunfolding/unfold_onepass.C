#include <iostream>
#include <cmath>
#include <vector>
#include <TFile.h>
#include <TH1.h>
#include <TH2.h>
#include <TH3.h>
#include <TSystem.h>
#include <TString.h>
#include <TMatrixD.h>
#include <TVectorD.h>
#include <RooUnfoldBayes.h>
#include <RooUnfoldResponse.h>
// location: /home/youqi/yasp/software/bundle/hepbase/roounfold/default/include/RooUnfoldBayes.h
// example usage (no truncation): root -l 'unfold_onepass.C("2067369","2067402",3)'
// with det pT,g > 40 truncation: root -l 'unfold_onepass.C("2067369","2067402",3,false,false,40,true)'
// trivial closure (same MC for response and pseudo-data): root -l 'unfold_onepass.C("2067995","2067995",3,true)'
// thermal closure (response from half 0, pseudo-data from half 1): root -l 'unfold_onepass.C("64058288","64058288",3,true,true)'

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
// so RooUnfold counts them as misses (the 3-argument constructor keeps the truth histogram
// as given, RooUnfoldResponse.cxx Setup). Flattened measured index (0-based):
// ix + nx*(iy + ny*iz), x fastest (RooUnfoldResponse::FindBin), so det bin = index % nx.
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

// Bayesian unfolding, iterations 1..n_iter in one pass. Same steps as RooUnfoldBayes::unfold()
// (RooUnfoldBayes.cxx, default build, no fakes bin, no smoothing): iteration k uses iteration k-1
// as prior, so the result after k steps here equals RooUnfoldBayes(response, h_meas, k).
// Errors: sqrt(diag(D V D^T)) as in Hunfold(kCovariance), with D = d(result)/d(measured) carried
// through all iterations and V = diag(data errors^2). Returns one histogram per iteration.
static std::vector<TH1*> bayes_all_iterations(RooUnfoldResponse* response, const TH1* h_meas, int n_iter)
{
    // measured vector and errors in RooUnfold's bin ordering
    RooUnfoldBayes flatten(response, h_meas, 1);
    const TVectorD nEstj = flatten.Vmeasured();
    TVectorD varEj = flatten.Emeasured();
    varEj.Sqr();

    const TMatrixD& Nji = response->Mresponse(false); // (measured, truth), matched counts
    const TVectorD& nCi = response->Vtruth();          // truth incl. misses
    const int ne = Nji.GetNrows();
    const int nc = Nji.GetNcols();

    // P(E_j | C_i) and the same divided by the efficiency of C_i
    TMatrixD PEjCi(ne, nc);
    TMatrixD PEjCiEff(ne, nc);
    TVectorD efficiencyCi(nc);
    for (int i = 0; i < nc; ++i)
    {
        if (nCi[i] <= 0.0)
        {
            continue;
        }
        double eff = 0.0;
        for (int j = 0; j < ne; ++j)
        {
            PEjCi(j, i) = Nji(j, i) / nCi[i];
            eff += PEjCi(j, i);
        }
        efficiencyCi[i] = eff;
        const double effinv = eff > 0.0 ? 1.0 / eff : 0.0;
        for (int j = 0; j < ne; ++j)
        {
            PEjCiEff(j, i) = PEjCi(j, i) * effinv;
        }
    }

    // prior of iteration 1: truth of the response
    TVectorD P0C = nCi;
    double N0C = nCi.Sum();
    if (N0C != 0.0)
    {
        P0C *= 1.0 / N0C;
    }

    TVectorD UjInv(ne);
    TVectorD nbarCi(nc);
    TMatrixD Mij(nc, ne);
    TMatrixD dnCidnEj(nc, ne);
    double nbartrue = 0.0;
    std::vector<TH1*> results;

    for (int k = 1; k <= n_iter; ++k)
    {
        // prior = previous result
        if (k > 1)
        {
            P0C = nbarCi;
            P0C *= 1.0 / nbartrue;
            N0C = nbartrue;
        }

        for (int j = 0; j < ne; ++j)
        {
            double Uj = 0.0;
            for (int i = 0; i < nc; ++i)
            {
                Uj += PEjCi(j, i) * P0C[i];
            }
            UjInv[j] = Uj > 0.0 ? 1.0 / Uj : 0.0;
        }

        // unfolding matrix and new estimate
        nbartrue = 0.0;
        for (int i = 0; i < nc; ++i)
        {
            double nbarC = 0.0;
            for (int j = 0; j < ne; ++j)
            {
                Mij(i, j) = UjInv[j] * PEjCiEff(j, i) * P0C[i];
                nbarC += Mij(i, j) * nEstj[j];
            }
            nbarCi[i] = nbarC;
            nbartrue += nbarC;
        }

        // error propagation matrix, copied from RooUnfoldBayes::unfold() (not OLDMULT branch):
        // the prior of this iteration depends on the data through the previous iterations
        if (k == 1)
        {
            dnCidnEj = Mij;
        }
        else
        {
            TVectorD en(nc);
            TVectorD nr(nc);
            for (int i = 0; i < nc; ++i)
            {
                if (P0C[i] <= 0.0)
                {
                    continue;
                }
                const double ni = 1.0 / (N0C * P0C[i]);
                en[i] = -ni * efficiencyCi[i];
                nr[i] = ni * nbarCi[i];
            }
            TMatrixD M1 = dnCidnEj;
            M1.NormByColumn(nr, "M");
            TMatrixD M2(TMatrixD::kTransposed, Mij);
            M2.NormByColumn(nEstj, "M");
            M2.NormByRow(en, "M");
            TMatrixD M3(M2, TMatrixD::kMult, dnCidnEj);
            dnCidnEj.Mult(Mij, M3);
            dnCidnEj += Mij;
            dnCidnEj += M1;
        }

        // errors: only the diagonal of D V D^T is needed
        TVectorD errCi(nc);
        for (int i = 0; i < nc; ++i)
        {
            double var = 0.0;
            for (int j = 0; j < ne; ++j)
            {
                var += dnCidnEj(i, j) * dnCidnEj(i, j) * varEj[j];
            }
            errCi[i] = std::sqrt(var);
        }

        results.push_back(RooUnfolding::createHist<TH1>(nbarCi, errCi, "", "", response->Htruth(), response->UseOverflowStatus()));
        std::cout << "iteration " << k << " done" << std::endl;
    }
    return results;
}

// Same as unfold.C, but all iterations are done in one pass (bayes_all_iterations).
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
void unfold_onepass(std::string rm_file_name, std::string data_file_name, int iter = 3, bool closure_test = false, bool thermal_closure_test = false, double det_min = 20, bool truncate = false)
{
    if (thermal_closure_test && !closure_test)
    {
        std::cerr << "incompatible flags: thermal_closure_test needs closure_test = true" << std::endl;
        return;
    }
    
    const char* rm_part = thermal_closure_test ? "Half0" : "Final";
    const char* data_part = thermal_closure_test ? "Half1" : "Final";

    TH1::SetDefaultSumw2(true);

    // errors: kCovariance equivalent, see bayes_all_iterations

    // --- response matrix ---
    TFile* f = new TFile(TString::Format("%s/%s/AnalysisResults%s.root", IN_DIR, rm_file_name.c_str(), rm_part));

    // --- data ---
    TFile* f_data = new TFile(TString::Format("%s/%s/AnalysisResults%s.root", IN_DIR, data_file_name.c_str(), data_part));

    // --- output ---
    TString trunc_tag = truncate ? TString::Format("_det%g", det_min) : TString("");
    TString out_name;
    if (thermal_closure_test)
    {
        out_name = TString::Format("unfold3D_onepass_thermal_closure_test%s_rm%s_pseudo%s.root", trunc_tag.Data(), rm_file_name.c_str(), data_file_name.c_str());
    }
    else if (closure_test)
    {
        out_name = TString::Format("unfold3D_onepass_trivial_closure_test%s_rm%s_pseudo%s.root", trunc_tag.Data(), rm_file_name.c_str(), data_file_name.c_str());
    }
    else
    {
        out_name = TString::Format("unfold3D_onepass%s_rm%s.root", trunc_tag.Data(), rm_file_name.c_str());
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
        // all iterations in one pass
        std::vector<TH1*> hunf = bayes_all_iterations(response, h3_data, iter);
        for (int i = 1; i <= iter; ++i)
        {
            fout->cd();
            hunf[i - 1]->SetName(TString::Format("Bayesian_Unfolded_%s_iter%d", o, i));
            hunf[i - 1]->Write();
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