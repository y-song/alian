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

void unfold_test(int iter = 3)
{
    TH1::SetDefaultSumw2(true);
    
    // Error treatment for unfolding
    RooUnfold::ErrorTreatment errorTreatment = RooUnfold::kCovariance;

    // --- response matrix ---
    TFile* f = new TFile("/rstorage/youqi/2067180/AnalysisResultsFinal.root");

    // --- data ---
    TFile* f_data = new TFile("/rstorage/youqi/2067213/AnalysisResultsFinal.root");

    // --- output ---
    TFile* fout = new TFile("/home/youqi/alian/alian/output/unfold3D_test.root", "RECREATE");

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

        // pair purity correction
        TH3D* purity = nullptr;
        TH3D* h3_reco_matched = (TH3D*) f->Get(TString::Format("h3_reco_matched_eec_%s", o));
        TH3D* h3_reco_all = (TH3D*) f->Get(TString::Format("h3_reco_all_eec_%s", o));
        if (!h3_reco_matched || !h3_reco_all)
        {
            std::cerr << "Error: h3_reco_matched_eec_" << o << " or h3_reco_all_eec_" << o << " not found in " << f->GetName() << std::endl;
            return;
        }
        purity = (TH3D*) h3_reco_matched->Clone(TString::Format("purity_%s", o));
        purity->Divide(h3_reco_matched, h3_reco_all, 1, 1, "B"); // (reco_matched / reco_all)
        h3_data->Multiply(purity);

        // unfolding
        RooUnfoldResponse* response = (RooUnfoldResponse*) f->Get(TString::Format("response_roounfold_eec_%s", o));
        if (!response)
        {
            std::cerr << "Error: response_roounfold_eec_" << o << " not found in " << f->GetName() << std::endl;
            return;
        }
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