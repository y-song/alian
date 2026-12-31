#!/usr/bin/env python3
"""
Jet EECs in OO data with constituent subtraction (CS), defined as in embed_cs.py without matching.
CS gives the jet pT and SD subjets; the EECs use the raw tracks of the CS jet.

Histogram prefixes: presub_ = unsubtracted jet, sub_ = CS jet, data_ = CS jet passing SD (vs pT,g).
sub_pT* include combinatorial jets.

Example (-n caps the number of events):
python analysis/test/data.py -i oo.root -c config/data.yaml -o output/data_test.root -n 100
"""

import argparse

import heppyy
fj = heppyy.load_cppyy('fastjet') # not used here, but must be loaded before the alian imports (else no fj.contrib)

from alian.analysis.base import AnalysisBase, JetFinder, add_default_args, delta_R
from alian.analysis.base.eec_utils import SubjetEECMixin


class DataAnalysis(SubjetEECMixin, AnalysisBase):

    def init_analysis(self, analysis_cfg: dict):
        for k, v in analysis_cfg.items():
            setattr(self, k, v)
        if self.constituent_subtractor is None:
            raise KeyError("data.py needs a 'constituent_subtractor' block in the YAML configuration!")

        # --- separate finder for the CS jets ---
        self.sub_jet_finder = JetFinder.load(self.cfg)
        # --- substructure tools ---
        self.init_eec_tools()

    def analyze_event(self):
        # Analyzes this event that has passed the selection criteria
        # self.event contains the selected event
        # self.tracks contains selected tracks (i.e. after selection cuts)
        # self.jets contains jets from the unsubtracted tracks
        # self.subtracted_tracks contains the CS event (user_index as in self.tracks)

        self.hists['cent_mult'].Fill(self.event.multiplicity, self.event.centrality)
        self.hists['cent_ntrack'].Fill(len(self.tracks), self.event.centrality)
        self.hists['cent_rho'].Fill(self.rho, self.event.centrality)
        self.hists['sigma_rho'].Fill(self.rho, self.sigma)
        [self.hists['track_pT'].Fill(t.pt()) for t in self.tracks]
        [self.hists['presub_pT'].Fill(j.pt()) for j in self.jets]
        [self.hists['presub_eta'].Fill(j.eta()) for j in self.jets]
        [self.hists['presub_phi'].Fill(j.phi()) for j in self.jets]

        sub_jets_preselect = self.sub_jet_finder.find_jets(self.subtracted_tracks, use_area=True)
        sub_jets = self.reject_high_track_pt_jets(sub_jets_preselect)

        for j in sub_jets:

            # --- ungroomed: no SD requirement ---
            self.hists['sub_pT'].Fill(j.pt())
            self.hists['sub_area_sub_pT'].Fill(j.pt(), j.area())
            self.hists['sub_pT_rho_cent'].Fill(j.pt(), self.rho, self.event.centrality)

            # Raw counterpart of the CS jet; jet pT stays that of the CS jet
            j_raw = self.raw_jet(j, self.tracks)
            self.do_eec(j_raw, "eec", ew_denom=j.pt(), jet_pt_bin=j.pt())

            # --- groomed: SD must pass ---
            subjets = self.get_subjets(j, self.pt_min_jet, rho=0.0)
            if subjets is None:
                continue
            gj, gj_pt, subjet_a, subjet_b = subjets

            self.hists['sub_pTg'].Fill(gj_pt)
            self.hists['sub_area_a_sub_pTg'].Fill(gj_pt, subjet_a.area())
            self.hists['sub_area_b_sub_pTg'].Fill(gj_pt, subjet_b.area())

            # Raw counterparts of the CS subjets; pT,g and Rg stay those of the CS subjets
            subjet_a_raw = self.raw_jet(subjet_a, self.tracks)
            subjet_b_raw = self.raw_jet(subjet_b, self.tracks)
            self.do_subjet_eec(j_raw, subjet_a_raw, subjet_b_raw, "data", ew_denom=gj_pt, jet_pt_bin=gj_pt, rg=delta_R(subjet_a, subjet_b))
            self.do_subjet_eec_3d(subjet_a_raw, subjet_b_raw, "data", ew_denom=gj_pt, jet_pt_bin=gj_pt)
            if self.do_perpcone:
                cones = self.perp_cones(j, self.tracks)
                self.do_subjet_eec_perpcone(cones, subjet_a, subjet_b, j_raw, subjet_a_raw, subjet_b_raw, "data", ew_denom=gj_pt, jet_pt_bin=gj_pt)
                self.do_subjet_eec_perpcone_3d(cones, subjet_a_raw, subjet_b_raw, "data", ew_denom=gj_pt, jet_pt_bin=gj_pt)

    def finalize(self):
        self.hists['track_pT'].Scale(1, "width")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run analysis on ROOT file using YAML configuration.")
    parser = add_default_args(parser)

    args = parser.parse_args()

    ana = DataAnalysis(args.input_file, args.output_file, args.config_file, args.tree_struct, args.nev, args.lhc_run)
    ana.run()