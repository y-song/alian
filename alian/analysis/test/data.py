#!/usr/bin/env python3
"""
Jet EECs in OO data with constituent subtraction (CS), defined as in embed_cs.py
without matching. CS gives the jet pT, selection and SD subjets; the EECs use the raw
tracks of the CS jet (_raw_jet), normalized by the subtracted pT (pT,g).

Histograms ("presub_" = unsubtracted jet, "sub_" = CS jet):
  cent_*, sigma_rho, track_pT   event and track QA
  presub_{pT,eta,phi}, sub_pT, sub_pTg, sub_area_*   jet pT, pT,g and areas
  eec                           all CS jets, vs pT
  data_{sdjet_eec,eec_aa,eec_bb,eec_ab,rg}           SD jets, vs pT,g
  data_*_{jetperp,perpperp,perp1perp2}               perp-cone terms (_assign_to_subjets)
  data_perp_assign[_rg]         perp particle A/B/neither assignment
signal_xy ~ data_xy - (jetperp - perp1perp2) - perpperp. The perp-cone terms and
data_perp_assign[_rg] are filled only if analysis.do_perpcone is true (default true).
  h3_data_eec_{aa,ab,bb}        SD jets, (pT,g, R_L, w), each unordered pair once: the raw
                                input of the 3D unfolding, same pairs and binning as
                                h3_reco_all_eec_* in embed_cs.py (analysis/base/eec_utils.py).
                                2D equivalent: data_eec_{aa,ab,bb}, with w as the fill weight
                                instead of an axis, aa/bb in both orders (2x), finer binning

Example usage (-n caps the number of events):
python analysis/test/data.py -i /rstorage/alice/run3/data/LHC25ae/BerkeleyTrees/69/BerkeleyTree.root -c config/data.yaml -o output/data_test.root -n 100
"""

import argparse
import itertools
import numpy as np

import heppyy
fj = heppyy.load_cppyy('fastjet')
from cppyy.gbl import std

from alian.analysis.base import AnalysisBase, JetFinder, add_default_args, delta_R
from alian.analysis.base.selector import TrackSelector
from alian.analysis.base.eec_utils import subjet_pairs, fill_pairs_3d

# perp-cone assignment categories (values filled on the "assign" axis)
ASSIGN_A, ASSIGN_B, ASSIGN_NONE = 0, 1, 2
# perp-cone particles are reclustered as scaled copies with negligible pT, tagged by
# user_index = offset - its index
RECLUSTER_SCALE = 1e-50
PERP_INDEX_OFFSET = -10_000_000

class DataAnalysis(AnalysisBase):

    def init_analysis(self, analysis_cfg: dict):
        config = self._defaults | analysis_cfg
        for setting, value in config.items():
            setattr(self, setting, value)
        self.do_perpcone = getattr(self, 'do_perpcone', True)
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
            pairs = subjet_pairs(subjet_a_raw, subjet_b_raw, self.eec_trk_selector)
            for lab, lab_pairs in pairs.items():
                fill_pairs_3d(self.hists[f'h3_data_eec_{lab}'], lab_pairs, gj.pt())
            if self.do_perpcone:
                self.do_subjet_eec_perpcone(j, subjet_a, subjet_b, j_raw, subjet_a_raw, subjet_b_raw, self.tracks, "data", ew_denom=gj.pt(), jet_pt_bin=gj.pt())
    # -----------------------------------------------------------------------
    # jet selection
    # -----------------------------------------------------------------------
    def reject_high_track_pt_jets(self, jets_preselect):
        jets = []
        for j in jets_preselect:
            highpttrack = False
            if (j.pt() < 100):
                jets.append(j)
                continue
            for c in j.constituents(): # only check jets with jet pT >= 100 GeV
                if c.pt() > 100:
                    highpttrack = True
                    break
            if not highpttrack:
                jets.append(j)
        return jets
    
    # -----------------------------------------------------------------------
    # grooming
    # -----------------------------------------------------------------------

    def select_soft_drop(self, lund_seq, z_cut=0.1, rho=0.0):
        """
        Return (l, swapped) for the first primary Lund splitting l satisfying
        z > z_cut (soft-drop condition with beta=0), or None if no splitting passes.

        If rho > 0, z is computed from the area-subtracted branch pTs
        (pt - rho*area); a branch with subtracted pT <= 0 fails. swapped is True
        if the subtracted pT of l.softer() exceeds that of l.harder().
        If rho = 0 (jets clustered without area), the raw pTs are used.

        Note: the primary sequence still follows the branch that is harder by
        raw pT (LundGenerator), which can differ from the harder by subtracted
        pT when the raw pTs are close and the areas very different.
        """
        for l in lund_seq:
            h, s = l.harder(), l.softer()
            pt_h = h.pt() - rho*h.area() if rho else h.pt()
            pt_s = s.pt() - rho*s.area() if rho else s.pt()
            pt_hi, pt_lo = max(pt_h, pt_s), min(pt_h, pt_s)
            if pt_lo <= 0:
                continue
            if pt_lo / (pt_hi + pt_lo) > z_cut:
                return l, pt_s > pt_h
        return None

    def get_subjets(self, jet, pt_min, rho=0.0):
        """
        Groom jet with soft drop (z_cut) on its Lund declustering, with the SD
        condition evaluated on area-subtracted branch pTs if rho > 0.

        Return (groomed jet, groomed pT - rho*area, harder subjet, softer subjet),
        or None if no splitting passes SD or the (subtracted) groomed pT < pt_min.
        Harder/softer are ordered by subtracted pT. rho = 0 for jets clustered
        without area.
        """
        sd = self.select_soft_drop(self.lund_gen.result(jet), z_cut=self.z_cut, rho=rho)
        if sd is None:
            return None
        l, swapped = sd # l is a LundDeclustering
        gj = l.pair()
        gj_pt = gj.pt() - rho*gj.area() if rho else gj.pt()
        if gj_pt < pt_min:
            return None
        if swapped:
            return gj, gj_pt, l.softer(), l.harder()
        return gj, gj_pt, l.harder(), l.softer()

    # -----------------------------------------------------------------------
    # EECs
    # -----------------------------------------------------------------------

    def do_eec(self, jet, hist_name, *, ew_denom, jet_pt_bin, event_weight=1.0):
        tracks = self.eec_trk_selector.select_from(jet.constituents())
        self._fill_eec_pairs(itertools.permutations(tracks, 2), hist_name, ew_denom=ew_denom, jet_pt_bin=jet_pt_bin, event_weight=event_weight)

    def do_eec_cross(self, subjet_a, subjet_b, hist_name, *, ew_denom, jet_pt_bin, event_weight=1.0):
        tracks_a = self.eec_trk_selector.select_from(subjet_a.constituents())
        tracks_b = self.eec_trk_selector.select_from(subjet_b.constituents())
        self._fill_eec_pairs(itertools.product(tracks_a, tracks_b), hist_name, ew_denom=ew_denom, jet_pt_bin=jet_pt_bin, event_weight=event_weight)

    def do_subjet_eec(self, jet, subjet_a, subjet_b, prefix, *, ew_denom, jet_pt_bin, event_weight=1.0, rg=None):
        """Fill {prefix}_sdjet_eec, _eec_aa, _eec_bb, _eec_ab and _rg, binned by groomed pT.
        rg is the value filled in _rg; default delta_R(subjet_a, subjet_b). Pass it when jet and
        subjets are raw-particle jets whose axes are not the groomed subjets'."""
        self.do_eec(jet, f"{prefix}_sdjet_eec", ew_denom=ew_denom, jet_pt_bin=jet_pt_bin, event_weight=event_weight) # jet passes SD, but this includes stuff removed by SD
        self.do_eec(subjet_a, f"{prefix}_eec_aa", ew_denom=ew_denom, jet_pt_bin=jet_pt_bin, event_weight=event_weight)
        self.do_eec(subjet_b, f"{prefix}_eec_bb", ew_denom=ew_denom, jet_pt_bin=jet_pt_bin, event_weight=event_weight)
        self.do_eec_cross(subjet_a, subjet_b, f"{prefix}_eec_ab", ew_denom=ew_denom, jet_pt_bin=jet_pt_bin, event_weight=event_weight)
        self.hists[f'{prefix}_rg'].Fill(jet_pt_bin, delta_R(subjet_a, subjet_b) if rg is None else rg, event_weight)

    def do_subjet_eec_perpcone(self, jet, subjet_a, subjet_b, jet_raw, subjet_a_raw, subjet_b_raw, combined, prefix, *, ew_denom, jet_pt_bin, event_weight=1.0):
        """
        Fill perp-cone EEC terms for the SD jet and for subjets A and B of jet.

        jet, subjet_a, subjet_b: the CS jet and subjets.
        jet_raw, subjet_a_raw, subjet_b_raw: the raw counterparts of the CS jet 
        and subjets (see _raw_jet), which give the jet-side tracks.
        combined: the raw combined event, from which the perp cones are taken.
        """
        perp1 = self.eec_trk_selector.select_from(self._perpcone_parts(jet, combined, +np.pi/2)) # a list of PseudoJets
        perp2 = self.eec_trk_selector.select_from(self._perpcone_parts(jet, combined, -np.pi/2))
        perp1_a, perp1_b, perp1_categories = self._assign_to_subjets(jet, perp1) # lists of PseudoJets, list of ASSIGN_*
        perp2_a, perp2_b, perp2_categories = self._assign_to_subjets(jet, perp2)
        self._fill_assign_diagnostics(perp1_categories + perp2_categories, delta_R(subjet_a, subjet_b), prefix, jet_pt_bin=jet_pt_bin, event_weight=event_weight)

        tracks = self.eec_trk_selector.select_from(jet_raw.constituents())
        tracks_a = self.eec_trk_selector.select_from(subjet_a_raw.constituents())
        tracks_b = self.eec_trk_selector.select_from(subjet_b_raw.constituents())

        terms = [] # (region, jet-P1 pairs, P1-P1 pairs, P1-P2 pairs)
        # inclusive, eec_aa and eec_bb
        for region, jet_tracks, p1, p2 in (
            ('sdjet_eec', tracks, perp1, perp2),
            ('eec_aa', tracks_a, perp1_a, perp2_a),
            ('eec_bb', tracks_b, perp1_b, perp2_b),
        ):
            terms.append((
                region,
                itertools.chain(itertools.product(jet_tracks, p1), itertools.product(p1, jet_tracks)),
                itertools.permutations(p1, 2),
                itertools.chain(itertools.product(p1, p2), itertools.product(p2, p1)),
            ))
        # eec_ab
        terms.append((
            'eec_ab',
            itertools.chain(itertools.product(tracks_a, perp1_b), itertools.product(perp1_a, tracks_b)),
            itertools.product(perp1_a, perp1_b),
            itertools.chain(itertools.product(perp1_a, perp2_b), itertools.product(perp2_a, perp1_b)),
        ))

        for region, jetperp, perpperp, perp1perp2 in terms:
            self._fill_eec_pairs(jetperp, f"{prefix}_{region}_jetperp", ew_denom=ew_denom, jet_pt_bin=jet_pt_bin, event_weight=event_weight)
            self._fill_eec_pairs(perpperp, f"{prefix}_{region}_perpperp", ew_denom=ew_denom, jet_pt_bin=jet_pt_bin, event_weight=event_weight)
            self._fill_eec_pairs(perp1perp2, f"{prefix}_{region}_perp1perp2", ew_denom=ew_denom, jet_pt_bin=jet_pt_bin, event_weight=event_weight)

    def _raw_jet(self, cs_jet, parts):
        """
        Match the constituents of a subtracted jet (or subjet) with the pre-subtracted
        particles through user_index. This includes particles fully removed by CS, which
        are kept with pT = 1e-50 (remove_zero_pt_particles: false).

        Returns a PseudoJet joined from the raw particles of cs_jet.
        """
        indices = {c.user_index() for c in cs_jet.constituents() if not c.is_pure_ghost()} # {}: set
        return fj.join(std.vector[fj.PseudoJet]([p for p in parts if p.user_index() in indices]))

    def _fill_eec_pairs(self, pairs, hist_name, *, ew_denom, jet_pt_bin, event_weight=1.0):
        for p1, p2 in pairs:
            ew = p1.pt() * p2.pt() / ew_denom / ew_denom
            rl = delta_R(p1, p2)
            self.hists[hist_name].Fill(jet_pt_bin, rl, ew*event_weight)

    def _perpcone_parts(self, ref_jet, parts, dphi):
        """Return copies of parts within perpcone_R of ref_jet rotated by dphi, rotated back by -dphi."""
        perpcone = fj.PseudoJet()
        perpcone.reset_PtYPhiM(ref_jet.perp(), ref_jet.rapidity(), ref_jet.phi() + dphi, ref_jet.m())
        rotated = []
        for part in parts:
            if delta_R(perpcone, part) > self.perpcone_R:
                continue
            p = fj.PseudoJet()
            p.reset_PtYPhiM(part.pt(), part.rapidity(), part.phi() - dphi, part.m())
            p.set_user_index(part.user_index())
            rotated.append(p)
        return rotated

    def _assign_to_subjets(self, jet, perp):
        """
        A/B assignment of perp-cone particles by reclustering.

        Copies of the perp-cone particles scaled by RECLUSTER_SCALE are reclustered with
        C/A together with the non-ghost constituents of jet, and SD is redone with
        select_soft_drop (rho = 0); each copy lands where a soft particle there would.
        Jet membership is not checked: a copy just outside the anti-kT boundary can merge
        early with an edge particle and be assigned to A or B.

        Returns (perp_a, perp_b, categories):
          perp_a, perp_b  lists of PseudoJets, the perp-cone particles assigned to A / B
          categories      list of size len(perp), one entry per perp cone particle:
                          ASSIGN_A or ASSIGN_B if its copy is in subjet A / B, ASSIGN_NONE
                          if it is groomed away
        """
        if len(perp) == 0:
            return [], [], []
        inputs = [c for c in jet.constituents() if not c.is_pure_ghost()]
        for i, p in enumerate(perp):
            copy = fj.PseudoJet(p.px() * RECLUSTER_SCALE, p.py() * RECLUSTER_SCALE,
                                p.pz() * RECLUSTER_SCALE, p.e() * RECLUSTER_SCALE)
            copy.set_user_index(PERP_INDEX_OFFSET - i)
            inputs.append(copy)
        # cs must stay alive while its jets are used
        cs = fj.ClusterSequence(std.vector[fj.PseudoJet](inputs), self.recluster_jet_def)
        test_jet = fj.sorted_by_pt(cs.inclusive_jets())[0] # the only jet, with R = max_allowable_R

        # Redo SD on test_jet, as get_subjets() did on the CS jet (rho = 0: CS jets are already
        # subtracted). The copies have pT -> 0, so the C/A tree of the real particles and the 
        # first splitting passing z_cut are unchanged.
        categories = [ASSIGN_NONE] * len(perp)
        l, swapped = self.select_soft_drop(self.lund_gen.result(test_jet), z_cut=self.z_cut)
        test_subjet_a, test_subjet_b = (l.softer(), l.harder()) if swapped else (l.harder(), l.softer())

        for category, branch in ((ASSIGN_A, test_subjet_a), (ASSIGN_B, test_subjet_b)):
            for c in branch.constituents():
                index = c.user_index()
                if index <= PERP_INDEX_OFFSET:
                    categories[PERP_INDEX_OFFSET - index] = category

        perp_a = [p for p, category in zip(perp, categories) if category == ASSIGN_A]
        perp_b = [p for p, category in zip(perp, categories) if category == ASSIGN_B]
        return perp_a, perp_b, categories

    def _fill_assign_diagnostics(self, categories, rg, prefix, *, jet_pt_bin, event_weight=1.0):
        """
        Diagnostics for the reclustering A/B assignment of the perp-cone particles:
          {prefix}_perp_assign               assignment category of perp-cone particles vs pT_g
          {prefix}_perp_assign_rg            assignment category of perp-cone particles vs R_g
        """
        for category in categories:
            self.hists[f'{prefix}_perp_assign'].Fill(jet_pt_bin, category, event_weight)
            self.hists[f'{prefix}_perp_assign_rg'].Fill(rg, category, event_weight)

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