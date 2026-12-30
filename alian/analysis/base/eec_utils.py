"""
EEC tools shared by the data (analysis/test/data.py) and the embedding/response
(analysis/test/embed_cs.py), so that both use the same definitions: SubjetEECMixin holds
jet selection, soft drop, the 2D subjet EECs, the 3D subjet EEC pairs for the unfolding
and the perp-cone terms.
"""

import itertools

import numpy as np

import heppyy
fj = heppyy.load_cppyy('fastjet')
from cppyy.gbl import std

from .selector import TrackSelector
from .utils import delta_R

# perp-cone assignment categories (values filled on the "assign" axis)
ASSIGN_A, ASSIGN_B, ASSIGN_NONE = 0, 1, 2
# perp-cone particles are reclustered as scaled copies with negligible pT, tagged by
# user_index = offset - its index
RECLUSTER_SCALE = 1e-50
PERP_INDEX_OFFSET = -10_000_000
# particles fully removed by CS are kept with pT = 1e-50 (constituent_subtractor
# remove_zero_pt_particles: false); constituents below this pT (these and explicit ghosts,
# pT ~ 1e-100) are not counted as real
CS_ZERO_PT = 1e-40


class SubjetEECMixin:
    """
    Jet selection, soft drop, subjet EECs (2D and 3D) and perp-cone terms shared by
    analysis/test/data.py and analysis/test/embed_cs.py, so that data and the response
    use identical definitions. Inherit it before the base class, e.g. 
    class DataAnalysis(SubjetEECMixin, AnalysisBase).
    Call every method through self; @staticmethod ones use no state and can also be
    called as SubjetEECMixin.<name>(...).

    The class using it must set:
      self.hists              booked histograms (Output.hists)
      self.pt_min_eec         minimum track pT for EEC pairs
      self.z_cut              soft-drop z_cut
      self.perpcone_R         perp-cone radius (_perpcone_parts)
    and then call self.init_eec_tools().
    """

    def init_eec_tools(self):
        """
        Create eec_trk_selector, real_trk_selector (used by embed_cs.py only), lund_gen and
        recluster_jet_def. Call after self.pt_min_eec is set.
        """
        self.eec_trk_selector = TrackSelector(pt_min=self.pt_min_eec)
        # drops particles fully removed by CS (pT = 1e-50) and explicit ghosts (pT ~ 1e-100)
        self.real_trk_selector = TrackSelector(pt_min=CS_ZERO_PT)
        self.lund_gen = fj.contrib.LundGenerator()
        # C/A with R large enough to merge all inputs into one jet (_assign_to_subjets)
        self.recluster_jet_def = fj.JetDefinition(fj.cambridge_algorithm, fj.JetDefinition.max_allowable_R)

    # -----------------------------------------------------------------------
    # jet selection and grooming
    # -----------------------------------------------------------------------

    @staticmethod
    def reject_high_track_pt_jets(jets_preselect):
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

    @staticmethod
    def select_soft_drop(lund_seq, z_cut=0.1, rho=0.0):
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

    @staticmethod
    def raw_jet(cs_jet, parts):
        """
        Match the constituents of a subtracted jet (or subjet) with the pre-subtracted
        particles through user_index. Particles fully removed by CS (kept with pT = 1e-50,
        remove_zero_pt_particles: false) are dropped: only constituents with subtracted
        pT > CS_ZERO_PT get their raw particle.

        Returns a PseudoJet joined from the raw particles of cs_jet.
        """
        indices = {c.user_index() for c in cs_jet.constituents() if not c.is_pure_ghost() and c.pt() > CS_ZERO_PT} # {}: set
        return fj.join(std.vector[fj.PseudoJet]([p for p in parts if p.user_index() in indices]))

    # -----------------------------------------------------------------------
    # EEC pairs, shared by the 2D and 3D EECs
    # -----------------------------------------------------------------------

    @staticmethod
    def pair_coords(pair, ew_denom):
        """(R_L, w) of a pair, w = pT_1 pT_2 / ew_denom^2."""
        p1, p2 = pair
        return delta_R(p1, p2), p1.pt() * p2.pt() / (ew_denom * ew_denom)

    # -----------------------------------------------------------------------
    # 2D EECs
    # -----------------------------------------------------------------------

    def do_eec(self, jet, hist_name, *, ew_denom, jet_pt_bin, event_weight=1.0):
        tracks = self.eec_trk_selector.select_from(jet.constituents())
        self.fill_eec_pairs(itertools.permutations(tracks, 2), hist_name, ew_denom=ew_denom, jet_pt_bin=jet_pt_bin, event_weight=event_weight)

    def do_subjet_eec(self, jet, subjet_a, subjet_b, prefix, *, ew_denom, jet_pt_bin, event_weight=1.0, rg=None):
        """Fill {prefix}_sdjet_eec, _eec_aa, _eec_bb, _eec_ab and _rg, binned by groomed pT.
        rg is the value filled in _rg; default delta_R(subjet_a, subjet_b). Pass it when jet and
        subjets are raw-particle jets whose axes are not the groomed subjets'."""
        tracks = self.eec_trk_selector.select_from(jet.constituents())
        tracks_a = self.eec_trk_selector.select_from(subjet_a.constituents())
        tracks_b = self.eec_trk_selector.select_from(subjet_b.constituents())
        for lab, pairs in (
            ('sdjet_eec', itertools.permutations(tracks, 2)), # jet passes SD, but this includes stuff removed by SD
            ('eec_aa', itertools.permutations(tracks_a, 2)),
            ('eec_bb', itertools.permutations(tracks_b, 2)),
            ('eec_ab', itertools.product(tracks_a, tracks_b)),
        ):
            self.fill_eec_pairs(pairs, f'{prefix}_{lab}', ew_denom=ew_denom, jet_pt_bin=jet_pt_bin, event_weight=event_weight)
        self.hists[f'{prefix}_rg'].Fill(jet_pt_bin, delta_R(subjet_a, subjet_b) if rg is None else rg, event_weight)

    def do_subjet_eec_truth(self, jet, subjet_a, subjet_b, prefix, *, ew_denom, jet_pt_bin, event_weight=1.0):
        """
        Split {prefix}_sdjet_eec, _eec_aa, _eec_bb, _eec_ab by the truth origin of the pair:
        fills {prefix}_<lab>_sigsig / _sigbkg / _bkgbkg (signal = user_index >= 0).
        Same pairs and weights as do_subjet_eec, so the three sum to {prefix}_<lab>.
        """
        tracks = self.eec_trk_selector.select_from(jet.constituents())
        tracks_a = self.eec_trk_selector.select_from(subjet_a.constituents())
        tracks_b = self.eec_trk_selector.select_from(subjet_b.constituents())
        pair_types = ('bkgbkg', 'sigbkg', 'sigsig') # indexed by number of signal tracks in the pair
        for lab, pairs in (
            ('sdjet_eec', itertools.permutations(tracks, 2)),
            ('eec_aa', itertools.permutations(tracks_a, 2)),
            ('eec_bb', itertools.permutations(tracks_b, 2)),
            ('eec_ab', itertools.product(tracks_a, tracks_b)),
        ):
            for p1, p2 in pairs:
                pair_type = pair_types[(p1.user_index() >= 0) + (p2.user_index() >= 0)] # adding 2 booleans, index will be 0, 1 or 2
                rl, ew = self.pair_coords((p1, p2), ew_denom)
                self.hists[f'{prefix}_{lab}_{pair_type}'].Fill(jet_pt_bin, rl, ew*event_weight)

    def fill_eec_pairs(self, pairs, hist_name, *, ew_denom, jet_pt_bin, event_weight=1.0):
        """Fill the 2D histogram hist_name (jet_pt_bin, R_L) once per pair, weighted by w."""
        for pair in pairs:
            rl, ew = self.pair_coords(pair, ew_denom)
            self.hists[hist_name].Fill(jet_pt_bin, rl, ew*event_weight)

    # -----------------------------------------------------------------------
    # 3D EECs for the unfolding, binned (pT,g, R_L, w)
    #
    # Conventions (following unfolding/process/make_rms_etc.py, except where noted):
    #   - each unordered pair is counted ONCE: combinations for aa and bb, A x B for ab.
    #     (Differs from make_rms_etc.py, where aa, ab and bb are all 2x of mine.
    #     The 2D *_eec_aa / _bb histograms use both orders (no self-pairs), so they are 2x the
    #     projection; *_eec_ab uses one orientation, the same as here.)
    #   - w = pT_i pT_j / ew_denom^2 with the pT of the tracks given (raw tracks for CS jets);
    #     ew_denom and jet_pt_bin are passed by the caller, as in do_subjet_eec (both are
    #     pT,g for now: subtracted pT,g for CS jets).
    #   - pairs are matched det-gen by the unordered pair of MC labels, per lab: a det aa
    #     pair whose gen partner is in ab is unmatched at both levels.
    # -----------------------------------------------------------------------

    def do_subjet_eec_3d(self, subjet_a, subjet_b, prefix, *, ew_denom, jet_pt_bin, event_weight=1.0):
        """Fill h3_{prefix}_eec_{aa,ab,bb} (jet_pt_bin, R_L, w) with the subjet pairs (subjet_pairs),
        w normalized by ew_denom (both usually pT,g)."""
        for lab, pairs in self.subjet_pairs(subjet_a, subjet_b).items():
            self.fill_eec_pairs_3d(pairs, f'h3_{prefix}_eec_{lab}', ew_denom=ew_denom, jet_pt_bin=jet_pt_bin, event_weight=event_weight)

    def subjet_pairs(self, subjet_a, subjet_b):
        """Return {lab: list of (p1, p2)}, lab in ("aa", "ab", "bb"), for the tracks of the
        subjets passing self.eec_trk_selector."""
        tracks_a = self.eec_trk_selector.select_from(subjet_a.constituents())
        tracks_b = self.eec_trk_selector.select_from(subjet_b.constituents())
        return {
            "aa": list(itertools.combinations(tracks_a, 2)),
            "ab": list(itertools.product(tracks_a, tracks_b)),
            "bb": list(itertools.combinations(tracks_b, 2)),
        }

    def fill_eec_pairs_3d(self, pairs, hist_name, *, ew_denom, jet_pt_bin, event_weight=1.0):
        """Fill the 3D histogram hist_name (jet_pt_bin, R_L, w) once per pair."""
        for pair in pairs:
            rl, ew = self.pair_coords(pair, ew_denom)
            self.hists[hist_name].Fill(jet_pt_bin, rl, ew, event_weight)

    @staticmethod
    def match_pairs(det_pairs, gen_pairs, det_label, gen_label):
        """
        Match det and gen pairs by the unordered pair of MC labels.

        det_label(p) / gen_label(p) return the MC label of a track / particle, or None if it
        has none (e.g. an OO track in the combined event); a det pair with a None label is
        unmatched. Each gen pair is used at most once. Raises ValueError if two gen pairs have
        the same labels (the labels must be unique within an event).

        Returns (matched, det_unmatched, gen_unmatched), matched being a list of
        (det_pair, gen_pair).
        """
        # gen_pairs is created from subjet_pairs, a dictionary of lists of tuples of fj.PseudoJet.
        # subjet_pairs output looks like this:
        # {
        #     "aa": [(a0, a1), (a0, a2), (a1, a2)],
        #     "ab": [(a0, b0), (a0, b1), (a1, b0), (a1, b1), (a2, b0), (a2, b1)],
        #     "bb": [(b0, b1)]
        # }
        # here gen_pairs is specified by the key given in embed_cs.py, so it looks like:
        # [(a0, a1), (a0, a2), (a1, a2)]

        gen_by_key = {} # gen pairs not yet matched, one per key
        for g in gen_pairs:
            # g <- (a0, a1)
            key = frozenset((gen_label(g[0]), gen_label(g[1])))
            if key in gen_by_key:
                raise ValueError(f"two gen pairs with MC labels {set(key)}: labels are not unique")
            gen_by_key[key] = g
            # gen_by_key[(gen_label(a0), gen_label(a1))] = (a0, a1)
            # defined in embed_cs.py, gen_label(p) returns: int(truth_mcid[p.user_index()])
            # gen_by_key[(truth ID of a0, truth ID of a1)] = (a0, a1)

        matched, det_unmatched = [], []
        for d in det_pairs:
            # d <- (track 1, track 2)
            l1, l2 = det_label(d[0]), det_label(d[1])  # truth IDs that tracks 1, 2 correspond to
            # pop removes the gen pair, so it is matched at most once
            g = gen_by_key.pop(frozenset((l1, l2)), None) if l1 is not None and l2 is not None else None
            if g is not None:
                matched.append((d, g))
            else:
                det_unmatched.append(d)
        gen_unmatched = list(gen_by_key.values()) # whatever no det pair claimed
        return matched, det_unmatched, gen_unmatched

    # -----------------------------------------------------------------------
    # perp cone
    # -----------------------------------------------------------------------

    def do_subjet_eec_perpcone(self, jet, subjet_a, subjet_b, jet_raw, subjet_a_raw, subjet_b_raw, combined, prefix, *, ew_denom, jet_pt_bin, event_weight=1.0):
        """
        Fill perp-cone EEC terms for the SD jet and for subjets A and B of jet.

        jet, subjet_a, subjet_b: the CS jet and subjets.
        jet_raw, subjet_a_raw, subjet_b_raw: the raw counterparts of the CS jet 
        and subjets (see raw_jet), which give the jet-side tracks.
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

        terms = [] # (lab, jet-P1 pairs, P1-P1 pairs, P1-P2 pairs)
        # inclusive, eec_aa and eec_bb
        for lab, jet_tracks, p1, p2 in (
            ('sdjet_eec', tracks, perp1, perp2),
            ('eec_aa', tracks_a, perp1_a, perp2_a),
            ('eec_bb', tracks_b, perp1_b, perp2_b),
        ):
            terms.append((
                lab,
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

        for lab, jetperp, perpperp, perp1perp2 in terms:
            self.fill_eec_pairs(jetperp, f"{prefix}_{lab}_jetperp", ew_denom=ew_denom, jet_pt_bin=jet_pt_bin, event_weight=event_weight)
            self.fill_eec_pairs(perpperp, f"{prefix}_{lab}_perpperp", ew_denom=ew_denom, jet_pt_bin=jet_pt_bin, event_weight=event_weight)
            self.fill_eec_pairs(perp1perp2, f"{prefix}_{lab}_perp1perp2", ew_denom=ew_denom, jet_pt_bin=jet_pt_bin, event_weight=event_weight)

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
