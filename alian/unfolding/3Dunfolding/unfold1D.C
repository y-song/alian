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
// example usage: root -l 'unfold1D.C("2067369","2067402")' // drop tracks completely removed by CS
// trivial closure (same MC for response and pseudo-data): root -l 'unfold1D.C("2067995","2067995",5,true)'
// thermal closure (response from half 0, pseudo-data from half 1): root -l 'unfold1D.C("64058288","64058288",5,true,true)'

// Perlmutter paths (Hiccup: /rstorage/youqi and /home/youqi/alian/alian/output)
static const char* IN_DIR = "/global/cfs/projectdirs/alice/alicepro/hiccup/rstorage/alice/AnalysisResults/youqi";
static const char* OUT_DIR = "/global/cfs/cdirs/alice/youqi/alian/alian/output";

// Warn about target edges that are not edges of the source axis: the source bin
// straddling such an edge goes entirely to the target bin containing its centre.
static void check_edges(const TAxis* src, const std::vector<double>& edges, const char* tag)
{
    for (double x : edges)
    {
        const int b = src->FindBin(x);
        if (std::fabs(src->GetBinLowEdge(b) - x) > 1e-6)
        {
            std::cerr << "Warning: " << tag << " edge " << x << " is not a source bin edge (source bin ["
                      << src->GetBinLowEdge(b) << ", " << src->GetBinUpEdge(b) << "))" << std::endl;
        }
    }
}

// Rebin a 1D histogram onto variable edges: each source bin (under/overflow included) goes to the target bin holding its centre.
static TH1D* rebin_1d(const TH1* src, const std::vector<double>& edges, const char* name)
{
    TH1D* h = new TH1D(name, src->GetTitle(), edges.size() - 1, edges.data());
    h->GetXaxis()->SetTitle(src->GetXaxis()->GetTitle());
    const TAxis* ax = src->GetXaxis();
    for (int i = 0; i <= ax->GetNbins() + 1; ++i)
    {
        const double c = src->GetBinContent(i);
        const double e = src->GetBinError(i);
        if (c == 0 && e == 0)
        {
            continue;
        }
        const int t = h->GetXaxis()->FindBin(ax->GetBinCenter(i));
        const double old_e = h->GetBinError(t);
        h->SetBinContent(t, h->GetBinContent(t) + c);
        h->SetBinError(t, std::sqrt(old_e * old_e + e * e));
    }
    return h;
}

// closure_test: true = data_file_name is an embedding job. Its matched combined jets replace the data
// thermal_closure_test: true = the pseudo-data are ALL combined jets, matched or not, from half 1, and the response and efficiency come from half 0.
void unfold1D(std::string rm_file_name, std::string data_file_name, int iter = 5, bool closure_test = false, bool thermal_closure_test = false)
{
    if (thermal_closure_test && !closure_test)
    {
        std::cerr << "incompatible flags: thermal_closure_test needs closure_test = true" << std::endl;
        return;
    }
    
    const char* rm_part = thermal_closure_test ? "Half0" : "Final";
    const char* data_part = thermal_closure_test ? "Half1" : "Final";

    TH1::SetDefaultSumw2(true); // covers both 1D and 3D histogram since TH2 inherits from TH1
    const std::vector<double> det_edges = {20, 40, 60, 80, 100, 120, 150};
    const std::vector<double> gen_edges = {5, 10, 20, 40, 60, 80, 100, 120, 150, 200, 500}; // gen pT,g >= pt_min_pp_jet = 5 GeV in embed_cs.py, so the source bin [4, 6) only holds 5-6 GeV entries and the "gen edge 5" warning below is harmless.

    // Error treatment for unfolding
    RooUnfold::ErrorTreatment errorTreatment = RooUnfold::kCovariance;

    // --- input response matrix ---
    TFile* f = new TFile(TString::Format("%s/%s/AnalysisResults%s.root", IN_DIR, rm_file_name.c_str(), rm_part));
    TH2* h2_gen_det_src = (TH2*) f->Get("sub_pTg_pp_gen_pTg_matched");
    if (!h2_gen_det_src)
    {
        std::cerr << "sub_pTg_pp_gen_pTg_matched not found in " << f->GetName() << std::endl;
        return;
    }
    const TAxis* ax_gen = h2_gen_det_src->GetXaxis();
    const TAxis* ax_det = h2_gen_det_src->GetYaxis();
    check_edges(ax_det, det_edges, "det");
    check_edges(ax_gen, gen_edges, "gen");
    
    TH2D* h2_resp = new TH2D("h2_resp_pTg", "response;det #it{p}_{T,g};gen #it{p}_{T,g}",
        det_edges.size() - 1, det_edges.data(), gen_edges.size() - 1, gen_edges.data());
    // flip x and y axes and rebin: x = det, y = gen
    // Each source bin goes to the target bin holding its center. Source under/overflow
    // and pT outside the new ranges land in the target under/overflow, so matched jets
    // with det pT,g outside 20-150 count as misses in the truth projection below.
    for (int ig = 0; ig <= ax_gen->GetNbins() + 1; ++ig)
    {
        for (int id = 0; id <= ax_det->GetNbins() + 1; ++id)
        {
            const double c = h2_gen_det_src->GetBinContent(ig, id);
            const double e = h2_gen_det_src->GetBinError(ig, id);
            if (c == 0 && e == 0)
            {
                continue;
            }
            const int tx = h2_resp->GetXaxis()->FindBin(ax_det->GetBinCenter(id));
            const int ty = h2_resp->GetYaxis()->FindBin(ax_gen->GetBinCenter(ig));
            const double old_e = h2_resp->GetBinError(tx, ty);
            h2_resp->SetBinContent(tx, ty, h2_resp->GetBinContent(tx, ty) + c);
            h2_resp->SetBinError(tx, ty, std::sqrt(old_e * old_e + e * e));
        }
    }

    TH1D* h1_det = h2_resp->ProjectionX("h1_det_pTg");
    TH1D* h1_gen = h2_resp->ProjectionY("h1_gen_pTg");
    RooUnfoldResponse* response1D = new RooUnfoldResponse(h1_det, h1_gen, h2_resp, "response1D_pTg", "1D pTg response");

    // --- input data ---
    TFile* f_data = new TFile(TString::Format("%s/%s/AnalysisResults%s.root", IN_DIR, data_file_name.c_str(), data_part));
    TString data_name = "sub_pTg";
    if (closure_test && !thermal_closure_test)
    {
        data_name = "sub_pTg_matched";
    }
    TH1* h1_data_src = (TH1*) f_data->Get(data_name);
    if (!h1_data_src)
    {
        std::cerr << data_name << " not found in " << f_data->GetName() << std::endl;
        return;
    }
    check_edges(h1_data_src->GetXaxis(), det_edges, "data");
    TH1D* h1_data = rebin_1d(h1_data_src, det_edges, closure_test ? "h1_pseudodata_pTg" : "h1_data_pTg");
    TH1D* h1_data_matched_truth = nullptr;
    TH1D* h1_data_all_truth = nullptr;
    if (closure_test)
    {
        TH1* h1_truth_src = (TH1*) f_data->Get("pp_gen_pTg_matched");
        TH1* h1_truth_all_src = (TH1*) f_data->Get("pp_gen_all_pTg");
        if (!h1_truth_src || !h1_truth_all_src)
        {
            std::cerr << "pp_gen_pTg_matched or pp_gen_all_pTg not found in " << f_data->GetName() << std::endl;
            return;
        }
        h1_data_matched_truth = rebin_1d(h1_truth_src, gen_edges, "h1_pseudodata_matched_truth_pTg");
        h1_data_all_truth = rebin_1d(h1_truth_all_src, gen_edges, "h1_pseudodata_all_truth_pTg");
    }

    // --- efficiency ---
    TH1* h1_gen_all_src = (TH1*) f->Get("pp_gen_all_pTg");
    if (!h1_gen_all_src)
    {
        std::cerr << "pp_gen_all_pTg not found in " << f->GetName() << std::endl;
        return;
    }
    check_edges(h1_gen_all_src->GetXaxis(), gen_edges, "gen_all");
    TH1D* h1_gen_all = rebin_1d(h1_gen_all_src, gen_edges, "h1_gen_all_pTg");
    TH1D* efficiency = (TH1D*) h1_gen->Clone("efficiency");
    efficiency->Divide(h1_gen, h1_gen_all, 1, 1, "B");

    // --- output ---
    TString out_name;
    if (thermal_closure_test)
    {
        out_name = "unfold1D_thermal_closure_test_rm%s_pseudo%s.root";
    }
    else if (closure_test)
    {
        out_name = "unfold1D_trivial_closure_test_rm%s_pseudo%s.root";
    }
    else
    {
        out_name = "unfold1D_det20_w_eff_corr_%s_%s.root";
    }
    out_name = TString::Format(out_name.Data(), rm_file_name.c_str(), data_file_name.c_str());
    TFile* fout = new TFile(TString::Format("%s/%s", OUT_DIR, out_name.Data()), "RECREATE");

    for (int i = 1; i <= iter; ++i)
    {
        // Unfold the 1D histogram
        RooUnfoldBayes unfold1D(response1D, h1_data, i);
        TH1* hunf1D = (TH1*)unfold1D.Hunfold(errorTreatment);

        // Clone and name histograms
        TH1* htempUnf1D = (TH1*)hunf1D->Clone(TString::Format("Baysian_Unfolded1Diter%d", i));
        TH1* htempUnf1DNoEffCorr = (TH1*)hunf1D->Clone(TString::Format("Baysian_Unfolded1Diter%d_no_eff_corr", i));

        // efficiency correction done here
        htempUnf1D->Divide(efficiency);   // final, efficiency-corrected

        // Write histograms to output file
        htempUnf1D->Write();
        htempUnf1DNoEffCorr->Write();
    }

    // Make TH2Ds out of response matricies, add to output file
    TH2D* matrix1D = (TH2D*) response1D->Hresponse();
    matrix1D->SetName("matrix1D");
    matrix1D->Write();
    h1_det->Write();
    h1_data->Write();
    h1_gen->Write();
    h1_gen_all->Write();
    efficiency->Write();
    if (closure_test)
    {
        h1_data_matched_truth->Write();
        h1_data_all_truth->Write();
    }

    fout->Close();
}