#ifndef EEC_AB_SCALE_H
#define EEC_AB_SCALE_H

#include <iostream>
#include <string>

#include <TFile.h>
#include <TH2.h>
#include <TString.h>

// Factor that brings a 2D ab EEC to the aa / bb convention (both orders of each pair).
// Since 12/30/26 ab is filled with both orders like aa and bb, and its title says
// "both orders": factor 1. Older files have one order ("one orientation"): factor 2.
double AbScale(TFile *f, const std::string &name)
{
    TH2 *h = (TH2 *)f->Get(name.c_str());
    if (!h)
    {
        return 1.0; // the caller reports the missing histogram
    }
    double scale = TString(h->GetTitle()).Contains("both orders") ? 1.0 : 2.0;
    std::cout << name << ": ab scale factor " << scale << std::endl;
    return scale;
}

#endif
