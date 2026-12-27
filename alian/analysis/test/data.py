#!/usr/bin/env python3
"""
Jet EECs in OO data with constituent subtraction (CS), defined as in embed_cs.py
without matching. CS gives the jet pT, selection and SD subjets; the EECs use the raw
tracks of the CS jet (_raw_jet), normalized by the subtracted pT (pT,g). Tracks fully
removed by CS are not in the EECs.

Histograms ("presub_" = unsubtracted jet, "sub_" = CS jet):
  cent_*, sigma_rho, track_pT   event and track QA
  presub_{pT,eta,phi}, sub_pT, sub_pTg, sub_area_*   jet pT, pT,g and areas
  sub_pT_rho_cent               (pT, event rho, centrality), one entry per CS jet; compare with
                                sub_pT_rho_cent_matched in embed_cs.py. sub_pT_* include combinatorial jets
  eec                           all CS jets, vs pT
  data_{sdjet_eec,eec_aa,eec_bb,eec_ab,rg}           SD jets, vs pT,g
  data_*_{jetperp,perpperp,perp1perp2}               perp-cone terms (_assign_to_subjets)
  data_perp_assign[_rg]         perp particle A/B/neither assignment
signal_xy ~ data_xy - (jetperp - perp1perp2) - perpperp. The perp-cone terms and
data_perp_assign[_rg] are filled only if analysis.do_perpcone is true.
  h3_data_eec_{aa,ab,bb}        SD jets, (pT,g, R_L, w), each unordered pair once.

Example usage (-n caps the number of events):
python analysis/test/data.py -i /rstorage/alice/run3/data/LHC25ae/BerkeleyTrees/69/BerkeleyTree.root -c config/data.yaml -o output/data_test.root -n 100
"""

import argparse

import heppyy
fj = heppyy.load_cppyy('fastjet')

from alian.analysis.base import AnalysisBase, JetFinder, add_default_args, delta_R
from alian.analysis.base.selector import TrackSelector
from alian.analysis.base.eec_utils import SubjetEECMixin


class DataAnalysis(SubjetEECMixin, AnalysisBase):

    def init_analysis(self, analysis_cfg: dict):
        config = self._defaults | analysis_cfg
        for setting, value in config.items():
            setattr(self, setting, value)
        if self.constituent_subtractor is None:
            raise KeyError("data.py needs a 'constituent_subtractor' block in the YAML configuration!")
        if self.constituent_subtractor.remove_zero_pt_particles:
            self.logger.warning("constituent_subtractor.remove_zero_pt_particles is true: raw particles fully removed by CS "
                                "have no counterpart in the CS jet and are put in neither subjet A nor B.")
        # --- separate finder for the CS jets ---
        self.sub_jet_finder = JetFinder.load(self.cfg)
        # --- substructure tools ---
        self.eec_trk_selector = TrackSelector(pt_min=self.pt_min_eec)
        self.lund_gen = fj.contrib.LundGenerator()
        # C/A with R large enough to merge all inputs into one jet (_assign_to_subjets)
        self.recluster_jet_def = fj.JetDefinition(fj.cambridge_algorithm, fj.JetDefinition.max_allowable_R)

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
            j_raw = self._raw_jet(j, self.tracks)
            self.do_eec(j_raw, "eec", ew_denom=j.pt(), jet_pt_bin=j.pt())

            # --- groomed: SD must pass ---
            subjets = self.get_subjets(j, self.pt_min_jet, rho=0.0)
            if subjets is None:
                continue
            gj, _, subjet_a, subjet_b = subjets

            self.hists['sub_pTg'].Fill(gj.pt())
            self.hists['sub_area_a_sub_pTg'].Fill(gj.pt(), subjet_a.area())
            self.hists['sub_area_b_sub_pTg'].Fill(gj.pt(), subjet_b.area())

            # Raw counterparts of the CS subjets; pT,g and Rg stay those of the CS subjets
            subjet_a_raw = self._raw_jet(subjet_a, self.tracks)
            subjet_b_raw = self._raw_jet(subjet_b, self.tracks)
            self.do_subjet_eec(j_raw, subjet_a_raw, subjet_b_raw, "data", ew_denom=gj.pt(), jet_pt_bin=gj.pt(), rg=delta_R(subjet_a, subjet_b))
            self.do_subjet_eec_3d(subjet_a_raw, subjet_b_raw, "data", ew_denom=gj.pt(), jet_pt_bin=gj.pt())
            if self.do_perpcone:
                self.do_subjet_eec_perpcone(j, subjet_a, subjet_b, j_raw, subjet_a_raw, subjet_b_raw, self.tracks, "data", ew_denom=gj.pt(), jet_pt_bin=gj.pt())

    # -----------------------------------------------------------------------
    # output / timing
    # -----------------------------------------------------------------------

    def finalize(self):
        self.hists['track_pT'].Scale(1, "width")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run analysis on ROOT file using YAML configuration.")
    parser = add_default_args(parser)

    args = parser.parse_args()

    ana = DataAnalysis(args.input_file, args.output_file, args.config_file, args.tree_struct, args.nev, args.lhc_run)
    ana.run()