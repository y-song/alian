#include <iostream>
#include <cmath>
#include <string>
#include <vector>
#include <TFile.h>
#include <TH2.h>
#include <TH3.h>
#include <TString.h>
#include <RooUnfoldResponse.h>
// Example Usage: root -l -b -q 'check_gen_out_fraction.C("2067369", 40)'
//
// Feed-in check for the 3D EEC unfolding (unfold.C). A matched pair with det in range but
// gen outside the truth binning (pT,g, R_L or w) is kept by the purity (h3_reco_matched counts
// it), but the in-range response matrix has no column for it, so Bayes puts it into in-range
// truth bins. RooUnfoldResponse::Fill stores such pairs in the truth under/overflow
// (y bins 0 and Ny+1) of Hresponse, at the flattened det index of the pair.
//
// For every det cell with det pT,g >= det_min and all three det coordinates in range:
//   in  = sum of Hresponse over in-range truth bins (matched, gen in range)
//   out = Hresponse truth underflow + overflow (matched, gen out of range)
// Printed: out / (in + out) = relative excess of the purity-corrected data, as pair counts
// and weighted by the det w bin centre (closer to what the EEC sees). Hresponse cannot tell
// which gen axis was out of range.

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

struct InOut
{
    double in = 0;
    double out = 0;
    double in_w = 0;
    double out_w = 0;
};

static void print_row(const char* label, const InOut& s)
{
    const double n = s.in + s.out;
    const double nw = s.in_w + s.out_w;
    std::cout << label
              << "  in " << s.in << "  out " << s.out
              << "  out/(in+out) " << (n > 0 ? 100.0 * s.out / n : 0.0) << "%"
              << "  w-weighted " << (nw > 0 ? 100.0 * s.out_w / nw : 0.0) << "%" << std::endl;
}

void check_gen_out_fraction(std::string rm_file_name, double det_min = 40)
{
    TFile* f = TFile::Open(TString::Format("/rstorage/youqi/%s/AnalysisResultsFinal.root", rm_file_name.c_str()));
    if (!f || f->IsZombie())
    {
        std::cerr << "Error: cannot open response file for job " << rm_file_name << std::endl;
        return;
    }

    std::vector<std::string> objects = {"aa", "ab", "bb"};
    for (const auto& obj : objects)
    {
        const char* o = obj.c_str();
        std::cout << "=== " << obj << " (det pT,g >= " << det_min << ") ===" << std::endl;

        RooUnfoldResponse* response = (RooUnfoldResponse*) f->Get(TString::Format("response_roounfold_eec_%s", o));
        if (!response)
        {
            std::cerr << "Error: response_roounfold_eec_" << o << " not found" << std::endl;
            continue;
        }
        const TH3* h3_meas = dynamic_cast<const TH3*>(response->Hmeasured());
        const TH2* h2_resp = response->Hresponse();
        if (!h3_meas || !h2_resp)
        {
            std::cerr << "Error: response_roounfold_eec_" << o << " is not a 3D response" << std::endl;
            continue;
        }

        const int nx = h3_meas->GetNbinsX();
        const int ny = h3_meas->GetNbinsY();
        const int nz = h3_meas->GetNbinsZ();
        const int n_truth = h2_resp->GetNbinsY();
        if (h2_resp->GetNbinsX() != nx * ny * nz)
        {
            std::cerr << "Error: Hresponse x bins " << h2_resp->GetNbinsX() << " != " << nx * ny * nz << std::endl;
            continue;
        }
        const int n_cut = n_det_bins_below(h3_meas->GetXaxis(), det_min);
        if (n_cut < 0)
        {
            std::cerr << "Error: det_min = " << det_min << " is not a det pT,g bin edge" << std::endl;
            return;
        }

        InOut total;
        std::vector<InOut> by_pt(nx + 1);
        std::vector<InOut> by_rl(ny + 1);
        std::vector<InOut> by_w(nz + 1);
        for (int k = 0; k < nx * ny * nz; ++k)
        {
            // flattened det index k = (ix-1) + nx*((iy-1) + ny*(iz-1)), RooUnfoldResponse::FindBin
            const int ix = k % nx + 1;
            const int iy = (k / nx) % ny + 1;
            const int iz = k / (nx * ny) + 1;
            if (ix <= n_cut)
            {
                continue;
            }
            const int ib = k + 1;
            double in = 0;
            for (int j = 1; j <= n_truth; ++j)
            {
                in += h2_resp->GetBinContent(ib, j);
            }
            const double out = h2_resp->GetBinContent(ib, 0) + h2_resp->GetBinContent(ib, n_truth + 1);
            const double w = h3_meas->GetZaxis()->GetBinCenterLog(iz);

            for (InOut* s : {&total, &by_pt[ix], &by_rl[iy], &by_w[iz]})
            {
                s->in += in;
                s->out += out;
                s->in_w += w * in;
                s->out_w += w * out;
            }
        }

        print_row("total", total);

        // cross-check: matched pairs in these det cells, from h3_reco_matched (same fills as Hmeasured)
        TH3* h3_reco_matched = (TH3*) f->Get(TString::Format("h3_reco_matched_eec_%s", o));
        if (h3_reco_matched)
        {
            const double matched = h3_reco_matched->Integral(n_cut + 1, nx, 1, ny, 1, nz);
            std::cout << "  cross-check: h3_reco_matched " << matched << " vs in+out " << total.in + total.out << std::endl;
        }

        std::cout << "-- by det pT,g bin --" << std::endl;
        for (int ix = n_cut + 1; ix <= nx; ++ix)
        {
            const TAxis* ax = h3_meas->GetXaxis();
            print_row(TString::Format("  pT,g [%g, %g]", ax->GetBinLowEdge(ix), ax->GetBinUpEdge(ix)), by_pt[ix]);
        }
        std::cout << "-- by det R_L bin --" << std::endl;
        for (int iy = 1; iy <= ny; ++iy)
        {
            const TAxis* ax = h3_meas->GetYaxis();
            print_row(TString::Format("  R_L [%.3g, %.3g]", ax->GetBinLowEdge(iy), ax->GetBinUpEdge(iy)), by_rl[iy]);
        }
        std::cout << "-- by det w bin --" << std::endl;
        for (int iz = 1; iz <= nz; ++iz)
        {
            const TAxis* ax = h3_meas->GetZaxis();
            print_row(TString::Format("  w [%.3g, %.3g]", ax->GetBinLowEdge(iz), ax->GetBinUpEdge(iz)), by_w[iz]);
        }
    }
    f->Close();
}
