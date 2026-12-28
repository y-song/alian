#!/usr/bin/env python3
"""
Embeds pp det-level jet tracks in an OO MB event (paired by vz) and removes the background
with constituent subtraction (CS). CS gives the jet pT, selection, SD subjets and matching;
the EECs use the raw tracks of the CS jet (_raw_jet), normalized by the CS pT,g. Tracks
fully removed by CS are not in the EECs.

Histograms ("sub_" = CS jet, "pp_" = pp det, "pp_gen_" = pp gen, "combined_" = embedded):
  sub_*, residual_*             CS jet kinematics; vs and minus pp / gen
  sub_pT_rho_cent_matched       (CS jet pT, event rho, OO centrality), one weighted entry per matched jet
                                (no SD); compare with sub_pT_rho_cent in data.py. cent_rho is per event, unweighted
  pp_*, pp_gen_*                pp det / gen jets; pp_gen_all_* before matching
  *_eec, *_sdjet_eec, *_eec_{aa,bb,ab}, *_rg   jet, SD jet and subjet-pair EECs; Rg
  combined_matched_*_{jetperp,perpperp,perp1perp2}   perp-cone terms (analysis.do_perpcone)
  combined_matched_*_{sigsig,sigbkg,bkgbkg}          EEC split by pair truth origin
  combined_matched_perp_assign[_rg]                  perp particle A/B/neither assignment
  combined_matched_prong_match  pp vs CS prong matching (analysis.do_prong_matching)
  delta_vz                      vz_OO - vz_pp
"_matched": CS jet matched to a pp det jet matched to a gen jet; groomed ones also need SD
at all three levels. sub_pTg_matched_to_ungroomed_only needs SD on the CS jet only.

3D response (analysis.fill_response), xy in (aa, ab, bb), axes (pT,g, R_L, w), each
unordered pair once (eec_utils.py). unfolding/3Dunfolding/ still reads groomed_{AA,AB,BB}_*.
  response_roounfold_eec_xy   det = CS jet, truth = pp gen jet; pairs matched by MC label;
                              unmatched gen pairs in matched jets are Miss()
  h3_reco_all_eec_xy          det pp-pp pairs (both user_index >= 0) of groomed matched jets
  h3_reco_oo_eec_xy           det pairs with at least one OO track, same jets (OO background)
  h3_reco_matched_eec_xy      det pairs with a gen partner inside the truth binning (subset of reco_all)
  h3_gen_matched_eec_xy       gen pairs (inside the truth binning) with a det partner
  h3_gen_all_eec_xy           all gen pairs of gen jets passing SD
Pair purity = reco_matched / reco_all is detector-only; the OO pairs must be removed from the data
separately (from reco_oo). reco_matched / (reco_all + reco_oo) is the old purity, OO included.
Jet-level losses are not in the response: correct them with the jet efficiency. Unlike
make_rms_etc.py, reco_all has no unmatched jets.

analysis.oo_reuse > 1 embeds into each OO event up to that many times, each time with a different
pp event. Pairs sharing an OO event are correlated, so the histogram errors are too small: take
errors from the spread between output files (all uses of an OO event are in the same file).

Thermal closure test (config/embed_thermal.yaml): with a 'thermal' block in the config, the OO events
are replaced by a toy background (analysis/base/thermal_generator.py), one new event per pp event, and
-i2 is not used. "oo" in histogram names then means thermal tracks. The settings and seed are saved
in the output as thermal_config. Extra histograms:
  thermal_ntrack, thermal_pT   N and pT of the generated tracks, unweighted
  sub_pTg, h3_data_eec_{aa,ab,bb}   pseudo-data (analysis.fill_pseudo_data): ALL CS jets passing SD, no
                                matching, weighted; same names and definitions as in data.py
Every file has both the response and the pseudo-data, which must come from different events. Each pp
file is a single run, so split by event and not by file: --half 0 analyzes every other selected pp event,
--half 1 the remaining ones, with different thermal events. Response from one half, pseudo-data from the other.

Example usage (-n caps the number of event pairs):
python analysis/test/embed_cs.py -i1 /rstorage/youqi/MC_pp_anchored_OO_HYL_split/combined1.root -i2 /rstorage/alice/run3/data/LHC25ae_mb_100/BerkeleyTrees/7/BerkeleyTree.root -c config/embed_cs.yaml -o output/embed_test.root -n 100
python analysis/test/embed_cs.py -i1 /rstorage/youqi/MC_pp_anchored_OO_HYL_split/combined1.root -c config/embed_thermal.yaml -o output/thermal_test_half0.root --half 0 -n 100
"""

import argparse
import inspect
import math
from collections import Counter, defaultdict, deque
from itertools import islice
from types import SimpleNamespace
from time import perf_counter
import numpy as np

import heppyy
fj = heppyy.load_cppyy('fastjet')
alian = heppyy.load_cppyy("alian")
from cppyy.gbl import std

from ROOT import (
    TFile, TH2F, TNamed, TCanvas, TGraph, TEllipse, TLegend,
    kBlack, kRed, kBlue, kGreen,
    RooUnfoldResponse,
)
from alian.analysis.base import (
    AnalysisSelector, JetFinder,
    set_up_logger, delta_R,
)
from alian.analysis.base.bkg_estimator import BkgEstimator
from alian.analysis.base.csubtractor import CEventSubtractor
from alian.analysis.base.eec_utils import SubjetEECMixin, CS_ZERO_PT
from alian.analysis.base.output import Output
from alian.analysis.base.selector import TrackSelector
from alian.analysis.base.event import Event, get_selected_tracks, get_selected_particles
from alian.analysis.base.thermal_generator import ThermalGenerator
from alian.analysis.base.utils import read_yaml, is_slurm
from alian.io.data_io import DataInput

# vertex matching (_vz_matched_pairs): waiting OO events are stored in vz slices of this width (cm)
VZ_SLICE_WIDTH = 0.1
# prong matching (_fill_prong_matching): status of a pp subjet, i.e. which CS subjet holds
# more than prong_match_threshold of its pT
PRONG_SAME, PRONG_OTHER, PRONG_NONE = 0, 1, 2
# category (values filled on the "prong_match" axis), keyed by (status of A, status of B);
# for B, PRONG_OTHER means "in the CS leading subjet"
PRONG_CATEGORY = {
    (PRONG_SAME, PRONG_SAME): 0,   # pure match
    (PRONG_SAME, PRONG_NONE): 1,   # leading matched, subleading unmatched
    (PRONG_NONE, PRONG_SAME): 2,   # leading unmatched, subleading matched
    (PRONG_SAME, PRONG_OTHER): 3,  # leading matched, subleading in leading
    (PRONG_OTHER, PRONG_SAME): 4,  # leading in subleading, subleading matched
    (PRONG_NONE, PRONG_OTHER): 5,  # leading unmatched, subleading in leading
    (PRONG_OTHER, PRONG_NONE): 6,  # leading in subleading, subleading unmatched
    (PRONG_OTHER, PRONG_OTHER): 7, # swap
    (PRONG_NONE, PRONG_NONE): 8,   # both unmatched
}

# source code locations
# /home/youqi/yasp/.workdir/bundle/hepbase/fastjet/3.4.2/fastjet-3.5.1/include/fastjet
# /home/youqi/yasp/.workdir/bundle/hepbase/fjcontrib/mp/fjcontrib-master/RecursiveTools/SoftDrop.cc
# /home/youqi/yasp/.workdir/bundle/hepbase/fjcontrib/mp/fjcontrib-master/RecursiveTools/include/fastjet/contrib/SoftDrop.hh
# /home/youqi/yasp/.workdir/bundle/hepbase/fjcontrib/mp/fjcontrib-master/LundPlane/LundGenerator.cc
# /home/youqi/yasp/.workdir/bundle/hepbase/fjcontrib/mp/fjcontrib-master/LundPlane/include/fastjet/contrib/LundGenerator.hh

class EmbeddingAnalysis(SubjetEECMixin):
    """Embed pp events from a pp file into OO events from an OO file.

    nev limits the number of event *pairs* processed. Events that fail their
    respective event selectors are skipped without consuming a slot from the
    other source.
    """

    def __init__(self, pp_file, oo_file, output_file, cfg_file,
                 pp_tree_struct, oo_tree_struct,
                 nev=-1, lhc_run=3, half=None):
        self.pp_file = pp_file
        self.oo_file = oo_file
        self.output_file = output_file
        self.cfg_file = cfg_file
        self.pp_tree_struct = pp_tree_struct
        self.oo_tree_struct = oo_tree_struct
        self.nev = nev
        self.lhc_run = lhc_run
        self.half = half # 0 or 1: every other selected pp event; None: all of them

    def run(self):
        self.start_time = perf_counter()
        self.logger = set_up_logger(__name__)
        self.logger.info("Starting embedding analysis!")
        self.init()
        self.analyze_events()
        self.finalize()
        self.save()
        self.note_time("Embedding analysis complete")

    def init(self):
        self.cfg = read_yaml(self.cfg_file)

        for k, v in self.cfg.get('analysis', {}).items():
            setattr(self, k, v)
        self.vz_max_diff = getattr(self, 'vz_max_diff', None) or 0
        self.vz_buffer_max = getattr(self, 'vz_buffer_max', 10000)
        self.vz_counts = Counter()
        self.oo_reuse = getattr(self, 'oo_reuse', 1)
        if not isinstance(self.oo_reuse, int) or self.oo_reuse < 1:
            raise ValueError(f"analysis.oo_reuse must be an integer >= 1, not {self.oo_reuse!r}")
        self.pairs_per_pass = []  # pairs made in each pass over the OO file, before the veto

        # --- signal source (file 1) ---
        pp_cfg = self.cfg.get('pp', {})
        self.pTHat_min = pp_cfg.get('pTHat_min', 5.0)
        self.pp_source = DataInput(
            self.pp_file,
            lhc_run=self.lhc_run,
            yaml_file=self.pp_tree_struct,
            n_events=-1,
        )
        self.pp_selector = AnalysisSelector.load(pp_cfg)
        # single pp events dropped by hand (_is_vetoed), each identified by run_number, ptHat and vtx_z
        self.veto_events = pp_cfg.get('veto_events') or []
        self.n_vetoed = 0
        self.pp_particle_selector = TrackSelector(pt_min=self.pp_selector.track.pt_min)

        # --- background source (file 2) ---
        oo_cfg = self.cfg.get('oo', {})
        self.oo_selector = AnalysisSelector.load(oo_cfg)
        # toy background instead of the OO file (thermal closure test)
        self.thermal = None
        if self.cfg.get('thermal'):
            if self.oo_file:
                raise ValueError("The config has a 'thermal' block: run without an OO file (-i2)")
            self.thermal = ThermalGenerator(self.cfg['thermal'], self.pp_file, self.half)
            self.logger.info(f"Thermal background: {self.thermal.description}")
        elif not self.oo_file:
            raise ValueError("An OO file (-i2) is needed, unless the config has a 'thermal' block")
        elif self.half is not None:
            # both halves would be embedded into the same OO events
            raise ValueError("--half needs a config with a 'thermal' block")
        self.fill_pseudo_data = getattr(self, 'fill_pseudo_data', False)

        # --- background estimator ---
        self.bkg_estimator = BkgEstimator(self.cfg.get('bkg_estimator') or {}, self.logger)
        self.logger.info(f"Background estimator configuration details:\n\n{self.bkg_estimator.bge.description()}\n")

        # --- constituent subtractor ---
        self.constituent_subtractor = CEventSubtractor(self.cfg.get('constituent_subtractor') or {}, self.logger, bkg_estimator=self.bkg_estimator)
        self.logger.info(f"Constituent subtractor configuration:\n{self.constituent_subtractor.subtractor.description()}")
        if self.constituent_subtractor.remove_zero_pt_particles:
            self.logger.warning("constituent_subtractor.remove_zero_pt_particles is true: raw particles fully removed by CS "
                                "have no counterpart in the CS jet and are put in neither subjet A nor B.")

        # --- jet finders ---
        self.pp_gen_jet_finder = JetFinder.load(pp_cfg)
        self.pp_jet_finder = JetFinder.load(pp_cfg)
        self.combined_jet_finder = JetFinder.load(oo_cfg)
        self.R = self.pp_jet_finder.R
        self.area_cut = 0.56*np.pi*self.R*self.R

        # --- substructure tools ---
        self.eec_trk_selector = TrackSelector(pt_min=self.pt_min_eec)
        # drops particles fully removed by CS (pT = 1e-50) and explicit ghosts (pT ~ 1e-100)
        self.real_trk_selector = TrackSelector(pt_min=CS_ZERO_PT)
        self.lund_gen = fj.contrib.LundGenerator()
        # C/A with R large enough to merge all inputs into one jet (_assign_to_subjets)
        self.recluster_jet_def = fj.JetDefinition(fj.cambridge_algorithm, fj.JetDefinition.max_allowable_R)
        # self.sd = fj.contrib.SoftDrop(0, self.z_cut)

        self.output = Output.load(self.cfg)
        self.hists = self.output.hists

        # --- 3D subjet EEC responses ---
        self.responses = {}
        if self.fill_response:
            for lab in ("aa", "ab", "bb"):
                name = f'response_roounfold_eec_{lab}'
                self.responses[lab] = RooUnfoldResponse(
                    self.hists[f'h3_reco_matched_eec_{lab}'], self.hists[f'h3_gen_matched_eec_{lab}'], name, name)
            # truth binning (pT,g, R_L, w) of the response: [min, max) per axis, as TAxis::FindBin
            h3_gen = self.hists['h3_gen_matched_eec_aa']
            self.gen_range = [(ax.GetXmin(), ax.GetXmax()) for ax in (h3_gen.GetXaxis(), h3_gen.GetYaxis(), h3_gen.GetZaxis())]
        self.logger.info(f"Optional parts: do_perpcone={self.do_perpcone}, do_prong_matching={self.do_prong_matching}, "
                         f"fill_response={self.fill_response}")
        self.logger.info("Embedding analysis initialized.")

    # -----------------------------------------------------------------------
    # event loop
    # -----------------------------------------------------------------------

    def _selected_events(self, source, selector, disable_bar=False):
        """Yield raw event structs from source that pass the event selector."""
        for ev in source.next_event(disable_bar=disable_bar):
            event = Event(ev)
            if selector.event and not selector.event.selects(event):
                continue
            if event.pTHat is not None and event.pTHat < self.pTHat_min:
                continue
            yield ev

    def analyze_events(self):
        self.logger.info("Analyzing embedded events...")
        slurm_check = is_slurm()
        n_pairs = 0
        pp_events = self._selected_events(self.pp_source, self.pp_selector, slurm_check)
        if self.thermal:
            self.logger.info("Thermal background: one generated event per pp event, no vertex matching.")
            if self.half is not None:
                self.logger.info(f"Half {self.half}: every other selected pp event.")
        elif self.vz_max_diff > 0:
            self.logger.info(f"Vertex matching: |vz_OO - vz_pp| <= {self.vz_max_diff} cm (buffer {self.vz_buffer_max} OO events).")
        else:
            self.logger.info("No vertex matching.")
        for pp_ev, oo_ev in self._event_pairs(pp_events, slurm_check):
            # vetoed after pairing, so the other pairs in the file are unchanged
            if self._is_vetoed(pp_ev):
                continue
            if not self.thermal:
                self.hists['delta_vz'].Fill(oo_ev.data['vtx_z'] - pp_ev.data['vtx_z'])
            self.analyze_event_pair(pp_ev, oo_ev)
            n_pairs += 1
            if self.nev > 0 and n_pairs >= self.nev:
                break
        self.logger.info(f"Processed {n_pairs} event pairs.")
        if not self.thermal:
            self.logger.info(f"Pairs per pass over the OO file (analysis.oo_reuse = {self.oo_reuse}): {self.pairs_per_pass}")
            if inspect.getgeneratorstate(pp_events) == inspect.GEN_CLOSED:
                self.logger.warning(f"pp events ran out in OO pass {len(self.pairs_per_pass)} of {self.oo_reuse}")
        self.logger.info(f"Vetoed pp events (pp.veto_events): {self.n_vetoed}")
        if self.vz_max_diff > 0 and not self.thermal:
            self.logger.info(f"Vertex matching counts: {self.vz_counts}")
        self.note_time("Events analyzed")

    def _event_pairs(self, pp_events, disable_bar=False):
        """
        Yield (pp event, OO event) pairs from oo_reuse passes over the OO file. The pp events
        continue from one pass to the next, so each pp event is used at most once. Stops early
        when the pp events run out. With a thermal background: one new generated event per pp event.
        """
        if self.thermal:
            if self.half is not None:
                pp_events = islice(pp_events, self.half, None, 2)
            for pp_ev in pp_events:
                yield pp_ev, self.thermal.next_event()
            return
        for _ in range(self.oo_reuse):
            # a new DataInput for each pass: DataInput cannot be read twice
            oo_source = DataInput(
                self.oo_file,
                lhc_run=self.lhc_run,
                yaml_file=self.oo_tree_struct,
                n_events=-1,
            )
            oo_events = self._selected_events(oo_source, self.oo_selector, disable_bar)
            if self.vz_max_diff > 0:
                pairs = self._vz_matched_pairs(pp_events, oo_events)
            else:
                pairs = zip(pp_events, oo_events)
            self.pairs_per_pass.append(0)
            for pair in pairs:
                self.pairs_per_pass[-1] += 1
                yield pair
            if inspect.getgeneratorstate(pp_events) == inspect.GEN_CLOSED:
                return

    def _is_vetoed(self, pp_ev):
        """True if pp_ev matches an entry of pp.veto_events (same run_number, ptHat and vtx_z)."""
        for v in self.veto_events:
            if (int(pp_ev.data['run_number']) == int(v['run_number'])
                    and math.isclose(float(pp_ev.data['ptHat']), float(v['ptHat']), rel_tol=1e-6)
                    and math.isclose(float(pp_ev.data['vtx_z']), float(v['vtx_z']), rel_tol=1e-6, abs_tol=1e-6)):
                self.n_vetoed += 1
                self.logger.info(f"Vetoed pp event: {v}")
                return True
        return False

    def _vz_matched_pairs(self, pp_events, oo_events):
        """
        Yield (pp event, OO event) pairs with |vz_OO - vz_pp| <= vz_max_diff, each OO event used
        once per call: the oldest waiting OO event in the window, else the next one in the window read from
        file. OO events read on the way wait in FIFOs per VZ_SLICE_WIDTH slice (at most
        vz_buffer_max in total; the oldest is dropped when full). pp events with no OO event in
        their window are skipped. Counts go to self.vz_counts.
        """
        dvz = self.vz_max_diff
        slices = defaultdict(deque)  # slice index -> deque of (serial, vz, event); no empty deques
        n_waiting = 0
        serial = 0
        oo_iter = iter(oo_events)
        oo_done = False
        for pp_ev in pp_events:
            vz = float(pp_ev.data['vtx_z'])

            # oldest waiting OO event in the window: the first in-window entry of each slice
            best = None
            for k in range(math.floor((vz - dvz) / VZ_SLICE_WIDTH), math.floor((vz + dvz) / VZ_SLICE_WIDTH) + 1):
                for i, (s, oo_vz, _) in enumerate(slices.get(k, ())):
                    if abs(oo_vz - vz) <= dvz:
                        if best is None or s < best[0]:
                            best = (s, k, i)
                        break
            if best is not None:
                _, k, i = best
                oo_ev = slices[k][i][2]
                del slices[k][i]
                if not slices[k]:
                    del slices[k]
                n_waiting -= 1
                self.vz_counts['pairs_waiting'] += 1
                yield pp_ev, oo_ev
                continue

            # none waiting: read OO events until one is in the window
            match = None
            while not oo_done:
                oo_ev = next(oo_iter, None)
                if oo_ev is None:
                    oo_done = True
                    break
                oo_vz = float(oo_ev.data['vtx_z'])
                if abs(oo_vz - vz) <= dvz:
                    match = oo_ev
                    break
                if n_waiting >= self.vz_buffer_max:
                    k_oldest = min(slices, key=lambda k: slices[k][0][0])
                    slices[k_oldest].popleft()
                    if not slices[k_oldest]:
                        del slices[k_oldest]
                    n_waiting -= 1
                    self.vz_counts['oo_dropped_buffer_full'] += 1
                # the reader reuses one event object, so keep a copy of the data
                data = {key: v.copy() if isinstance(v, np.ndarray) else v for key, v in oo_ev.data.items()}
                slices[math.floor(oo_vz / VZ_SLICE_WIDTH)].append((serial, oo_vz, SimpleNamespace(data=data)))
                serial += 1
                n_waiting += 1
            if match is not None:
                self.vz_counts['pairs_read'] += 1
                yield pp_ev, match
                continue
            if n_waiting == 0:
                self.vz_counts['stopped_oo_exhausted'] += 1
                return
            self.vz_counts['pp_no_oo_in_window'] += 1

    # -----------------------------------------------------------------------
    # per-event-pair analysis
    # -----------------------------------------------------------------------

    def analyze_event_pair(self, pp_ev, oo_ev):

        # --- pp particles, tracks, gen jets and det jets ---
        pp_particles = get_selected_particles(pp_ev, self.pp_particle_selector)
        pp_tracks = get_selected_tracks(pp_ev, self.pp_selector.track)
        pp_gen_jets = self.pp_gen_jet_finder.find_jets(pp_particles, use_area=False)
        pp_gen_jets = [j for j in pp_gen_jets if j.pt() >= self.pt_min_pp_jet]
        pp_jets_preselect = self.pp_jet_finder.find_jets(pp_tracks, use_area=False)
        pp_jets_preselect = [j for j in pp_jets_preselect if j.pt() >= self.pt_min_pp_jet]
        weight = pp_ev.data['weight']
        pTHat = pp_ev.data['ptHat']
        if (len(pp_gen_jets) > 0 and pp_gen_jets[0].pt() > 6 * pTHat):
            return
        if (len(pp_jets_preselect) > 0 and pp_jets_preselect[0].pt() > 4 * pTHat):
            return
        pp_jets = self.reject_high_track_pt_jets(pp_jets_preselect)
        
        # --- all pp gen jets ---
        [self.hists['pp_gen_all_pT'].Fill(j.pt(), weight) for j in pp_gen_jets]
        pp_gen_all_subjets_list = [self.get_subjets(j, self.pt_min_pp_jet) for j in pp_gen_jets]

        for j, subjets in zip(pp_gen_jets, pp_gen_all_subjets_list):
            self.do_eec(j, "pp_gen_all_eec", ew_denom=j.pt(), jet_pt_bin=j.pt(), event_weight=weight)
            if subjets is None:
                continue
            gj, gj_pt, subjet_a, subjet_b = subjets
            self.hists['pp_gen_all_pTg'].Fill(gj_pt, weight)
            self.do_subjet_eec(j, subjet_a, subjet_b, "pp_gen_all", ew_denom=gj_pt, jet_pt_bin=gj_pt, event_weight=weight)
            if self.fill_response:
                self.do_subjet_eec_3d(subjet_a, subjet_b, "gen_all", ew_denom=gj_pt, jet_pt_bin=gj_pt, event_weight=weight)

        # --- match pp det jets to pp gen jets ---
        pp_jet_matched_indices = self.match_pp_gen_to_pp_det(pp_gen_jets, pp_jets)
        # ordered by det jet: pp_gen_jets[k] is the truth partner of pp_jets[k] (matches are one-to-one)
        pp_gen_jets = [pp_gen_jets[g] for g in pp_jet_matched_indices if g >= 0]
        pp_jets = [j for index, j in enumerate(pp_jets) if pp_jet_matched_indices[index] >= 0]

        # !!! from now on, only look at pp jets with a truth match !!!
        # --- pp det jets ---
        [self.hists['pp_pT'].Fill(j.pt(), weight) for j in pp_jets]
        [self.hists['pp_n'].Fill(len(j.constituents()), weight) for j in pp_jets]
        pp_subjets_list = [self.get_subjets(j, self.pt_min_pp_jet) for j in pp_jets] # one entry per jet: (gj, gj_pt, subjet_a, subjet_b), or None if that jet fails grooming

        for j, subjets in zip(pp_jets, pp_subjets_list):
            self.do_eec(j, "pp_eec", ew_denom=j.pt(), jet_pt_bin=j.pt(), event_weight=weight)
            if subjets is None:
                continue
            gj, gj_pt, subjet_a, subjet_b = subjets
            self.hists['pp_pTg'].Fill(gj_pt, weight)
            self.do_subjet_eec(j, subjet_a, subjet_b, "pp", ew_denom=gj_pt, jet_pt_bin=gj_pt, event_weight=weight)

        # --- pp gen jets, same order as pp_jets ---
        [self.hists['pp_gen_pT'].Fill(j.pt(), weight) for j in pp_gen_jets]
        pp_gen_subjets_list = [pp_gen_all_subjets_list[g] for g in pp_jet_matched_indices if g >= 0] # reuse SD from all gen jets

        for j, subjets in zip(pp_gen_jets, pp_gen_subjets_list):
            self.do_eec(j, "pp_gen_eec", ew_denom=j.pt(), jet_pt_bin=j.pt(), event_weight=weight)
            if subjets is None:
                continue
            gj, gj_pt, subjet_a, subjet_b = subjets
            self.hists['pp_gen_pTg'].Fill(gj_pt, weight)
            self.do_subjet_eec(j, subjet_a, subjet_b, "pp_gen", ew_denom=gj_pt, jet_pt_bin=gj_pt, event_weight=weight)

        # --- combined event: pp jet tracks + oo tracks ---
        pp_jet_tracks = [c for j in pp_jets for c in j.constituents()]
        oo_tracks = get_selected_tracks(oo_ev, self.oo_selector.track, index_offset=-9999)
        if self.thermal:
            self.hists['thermal_ntrack'].Fill(len(oo_tracks))
            for t in oo_tracks:
                self.hists['thermal_pT'].Fill(t.pt())
        combined = self._combined_event(pp_jet_tracks, oo_tracks)

        # --- rho from bkg_estimator on the combined event ---
        rho, sigma = self.bkg_estimator.estimate(combined)
        self.hists['cent_rho'].Fill(rho, oo_ev.data['centrality'])
        sub_combined = self.constituent_subtractor.process_event(combined)
        
        # --- combined jets: cluster CS combined event ---
        combined_jets_preselect = self.combined_jet_finder.find_jets(sub_combined, use_area=True)
        combined_jets = self.reject_high_track_pt_jets(combined_jets_preselect)
        for j in combined_jets:
            self.hists['sub_pT'].Fill(j.pt(), weight)
            self.hists['sub_area_sub_pT'].Fill(j.pt(), j.area(), weight)
        self.hists['sub_njet_pp_njet'].Fill(len(pp_jets), len(combined_jets), weight)
        if self.fill_pseudo_data:
            self._fill_pseudo_data(combined_jets, combined, weight)

        # --- match the pp det jets to combined jets ---
        # This starts a fresh matching pass, clearing the truth-match JetInfo.
        combined_jet_matched_indices = self.match_pp_det_to_combined(pp_jets, combined_jets)

        # --- fill cut flow histogram per combined jet ---
        for combined_jet in combined_jets:
            self.hists['combined_sub_cutflow'].Fill(0.5, weight) # all combined jets
            combined_jet_info = combined_jet.user_info[alian.JetInfo]()
            if combined_jet_info.matching_candidates.size() > 0:
                self.hists['candidate_dR'].Fill(combined_jet_info.closest_jet_deltaR, weight)
            deltaR_matches = []
            for pp_jet in pp_jets:
                if self.is_geo_matched(combined_jet, pp_jet):
                    deltaR_matches.append(pp_jet)
            if len(deltaR_matches) > 0:
                self.hists['combined_sub_cutflow'].Fill(1.5, weight) # combined jets with pp jets within delta R
                for pp_jet in deltaR_matches:
                    if self.mc_fraction(pp_jet, combined_jet) > self.mc_fraction_threshold:
                        self.hists['combined_sub_cutflow'].Fill(2.5, weight) # combined jets with pp jets within delta R and mc fraction
                        break
        for pp_ijet in combined_jet_matched_indices:
            if pp_ijet >= 0:
                self.hists['combined_sub_cutflow'].Fill(3.5, weight) # mutually unique matches

        # --- fill histograms per combined jet matched to a pp det jet ---
        for combined_ijet, j in enumerate(combined_jets):

            pp_ijet = combined_jet_matched_indices[combined_ijet] # -1 if unmatched to pp det
            if pp_ijet == -1:
                continue
            pp_j = pp_jets[pp_ijet]
            pp_gen_j = pp_gen_jets[pp_ijet] # truth partner of pp_j (same index)
            combined_constituents = self.real_trk_selector.select_from(j.constituents()) # drop ghosts

            # --- ungroomed: jet matching only, no SD requirement at any level ---
            self.hists['pp_pT_matched'].Fill(pp_j.pt(), weight)
            self.hists['pp_gen_pT_matched'].Fill(pp_gen_j.pt(), weight)
            self.hists['sub_area_sub_pT_matched'].Fill(j.pt(), j.area(), weight)
            self.hists['sub_pT_rho_cent_matched'].Fill(j.pt(), rho, oo_ev.data['centrality'], weight)
            self.hists['sub_pT_pp_pT_matched'].Fill(pp_j.pt(), j.pt(), weight)
            self.hists['sub_n_pp_n_matched'].Fill(len(pp_j.constituents()), len(combined_constituents), weight)
            self.hists['residual_pp_pT_matched'].Fill(pp_j.pt(), j.pt()-pp_j.pt(), weight)
            self.hists['residual_sub_pT_matched'].Fill(j.pt(), j.pt()-pp_j.pt(), weight)
            self.hists['sub_pT_pp_gen_pT_matched'].Fill(pp_gen_j.pt(), j.pt(), weight)
            self.hists['residual_pp_gen_pT_matched'].Fill(pp_gen_j.pt(), j.pt()-pp_gen_j.pt(), weight)
            self.hists['residual_sub_pT_gen_matched'].Fill(j.pt(), j.pt()-pp_gen_j.pt(), weight)

            # Raw counterpart of the CS jet; jet pT stays that of the CS jet
            j_raw = self._raw_jet(j, combined)
            self.do_eec(pp_j, "pp_matched_eec", ew_denom=pp_j.pt(), jet_pt_bin=pp_j.pt(), event_weight=weight)
            self.do_eec(pp_gen_j, "pp_gen_matched_eec", ew_denom=pp_gen_j.pt(), jet_pt_bin=pp_gen_j.pt(), event_weight=weight)
            self.do_eec(j_raw, "combined_matched_eec", ew_denom=j.pt(), jet_pt_bin=j.pt(), event_weight=weight)

            # --- groomed: SD must pass on the combined (pT,g >= pt_min_combined_jet), pp det and pp gen jets ---
            subjets = self.get_subjets(j, self.pt_min_combined_jet, rho=0.0)
            pp_subjets = pp_subjets_list[pp_ijet]
            pp_gen_subjets = pp_gen_subjets_list[pp_ijet]
            if subjets is None:
                continue
            gj, gj_pt, subjet_a, subjet_b = subjets
            self.hists['sub_pTg_matched_to_ungroomed_only'].Fill(gj.pt(), weight)
            if pp_subjets is None or pp_gen_subjets is None:
                continue
            pp_gj, pp_gj_pt, pp_subjet_a, pp_subjet_b = pp_subjets
            pp_gen_gj, pp_gen_gj_pt, pp_gen_subjet_a, pp_gen_subjet_b = pp_gen_subjets
            combined_g_constituents = self.real_trk_selector.select_from(gj.constituents())

            self.hists['pp_gen_pTg_matched'].Fill(pp_gen_gj_pt, weight)
            self.hists['pp_gen_pTg_pp_gen_pT_matched'].Fill(pp_gen_j.pt(), pp_gen_gj_pt, weight)  
            self.hists['sub_pTg_pp_gen_pTg_matched'].Fill(pp_gen_gj_pt, gj.pt(), weight)
            self.hists['residual_pp_gen_pTg_matched'].Fill(pp_gen_gj_pt, gj.pt()-pp_gen_gj_pt, weight)
            self.hists['residual_sub_pTg_gen_matched'].Fill(gj.pt(), gj.pt()-pp_gen_gj_pt, weight)
            self.do_subjet_eec(pp_gen_j, pp_gen_subjet_a, pp_gen_subjet_b, "pp_gen_matched", ew_denom=pp_gen_gj_pt, jet_pt_bin=pp_gen_gj_pt, event_weight=weight)

            self.hists['pp_pTg_matched'].Fill(pp_gj.pt(), weight)
            self.hists['pp_pTg_pp_pT_matched'].Fill(pp_j.pt(), pp_gj.pt(), weight)
            self.hists['sub_pTg_pp_pTg_matched'].Fill(pp_gj.pt(), gj.pt(), weight)
            self.hists['sub_ng_pp_ng_matched'].Fill(len(pp_gj.constituents()), len(combined_g_constituents), weight)
            self.hists['residual_pp_pTg_matched'].Fill(pp_gj.pt(), gj.pt()-pp_gj.pt(), weight)
            self.hists['residual_sub_pTg_matched'].Fill(gj.pt(), gj.pt()-pp_gj.pt(), weight)
            self.do_subjet_eec(pp_j, pp_subjet_a, pp_subjet_b, "pp_matched", ew_denom=pp_gj_pt, jet_pt_bin=pp_gj_pt, event_weight=weight)

            self.hists['sub_pTg_matched'].Fill(gj.pt(), weight)
            self.hists['sub_area_a_sub_pTg_matched'].Fill(gj.pt(), subjet_a.area(), weight)
            self.hists['sub_area_b_sub_pTg_matched'].Fill(gj.pt(), subjet_b.area(), weight)
            # Raw counterparts of the CS subjets; pT,g and Rg stay those of the CS subjets
            subjet_a_raw = self._raw_jet(subjet_a, combined)
            subjet_b_raw = self._raw_jet(subjet_b, combined)
            self.do_subjet_eec(j_raw, subjet_a_raw, subjet_b_raw, "combined_matched", ew_denom=gj.pt(), jet_pt_bin=gj.pt(), event_weight=weight, rg=delta_R(subjet_a, subjet_b))
            self.do_subjet_eec_truth(j_raw, subjet_a_raw, subjet_b_raw, "combined_matched", ew_denom=gj.pt(), jet_pt_bin=gj.pt(), event_weight=weight)
            if self.fill_response:
                self._fill_response(subjet_a_raw, subjet_b_raw, gj.pt(), pp_gen_subjet_a, pp_gen_subjet_b, pp_gen_gj_pt, pp_ev, weight)
            if self.do_perpcone:
                self.do_subjet_eec_perpcone(j, subjet_a, subjet_b, j_raw, subjet_a_raw, subjet_b_raw, combined, "combined_matched", ew_denom=gj.pt(), jet_pt_bin=gj.pt(), event_weight=weight)
            if self.do_prong_matching:
                self._fill_prong_matching(pp_subjet_a, pp_subjet_b, subjet_a, subjet_b, "combined_matched", pp_jet_pt_bin=pp_gj_pt, jet_pt_bin=gj.pt(), event_weight=weight)

    def _fill_pseudo_data(self, combined_jets, combined, weight):
        """Fill sub_pTg and h3_data_eec_* with all CS jets passing SD, matched or not, as data.py does."""
        for j in combined_jets:
            subjets = self.get_subjets(j, self.pt_min_combined_jet, rho=0.0)
            if subjets is None:
                continue
            gj, _, subjet_a, subjet_b = subjets
            self.hists['sub_pTg'].Fill(gj.pt(), weight)
            self.do_subjet_eec_3d(self._raw_jet(subjet_a, combined), self._raw_jet(subjet_b, combined), "data",
                                  ew_denom=gj.pt(), jet_pt_bin=gj.pt(), event_weight=weight)

    # -----------------------------------------------------------------------
    # event building
    # -----------------------------------------------------------------------

    def _combined_event(self, pp_tracks, oo_tracks):
        """Merge pp tracks with background tracks."""
        combined = list(oo_tracks)
        combined.extend(pp_tracks)
        return std.vector[fj.PseudoJet](combined)

    # -----------------------------------------------------------------------
    # pp jet selection and jet matching
    # -----------------------------------------------------------------------

    def match_pp_gen_to_pp_det(self, particle_jets, det_jets):
        """Return the particle-jet index for each det jet, or -1."""
        return self.match_jets(particle_jets, det_jets)

    def match_pp_det_to_combined(self, det_jets, combined_jets):
        """Return the det-jet index for each combined jet, or -1."""
        return self.match_jets(det_jets, combined_jets, require_mc_fraction=True)

    def match_jets(self, source_jets, target_jets, require_mc_fraction=False):
        """Find mutually unique matches; return one source index per target jet.

        Every pass replaces JetInfo on both collections. Previous matching
        metadata is discarded; returned index lists remain valid for the
        collection ordering used in that pass.

        All candidates must pass the geometrical cut. Embedding candidates
        must additionally pass mc_fraction(source, target) > threshold.
        """
        for jets in (source_jets, target_jets):
            for jet in jets:
                jet.set_user_info(alian.JetInfo())

        for source_index, source_jet in enumerate(source_jets):
            for target_index, target_jet in enumerate(target_jets):
                if not self.is_geo_matched(source_jet, target_jet):
                    continue
                if require_mc_fraction:
                    if not (self.mc_fraction(source_jet, target_jet) > self.mc_fraction_threshold):
                        continue
                deltaR = delta_R(source_jet, target_jet)
                self.set_jet_info(source_jet, target_index, deltaR)
                self.set_jet_info(target_jet, source_index, deltaR)

        matched_indices = [-1 for _ in target_jets]
        for source_index, source_jet in enumerate(source_jets):
            if not self.is_match_unique(source_jet, target_jets):
                continue
            source_info = source_jet.user_info[alian.JetInfo]()
            target_index = source_info.closest_jet_index
            target_info = target_jets[target_index].user_info[alian.JetInfo]()
            source_info.match_index = target_index
            target_info.match_index = source_index
            matched_indices[target_index] = source_index

        return matched_indices

    def set_jet_info(self, jet, jet_match_index, deltaR):
        """
        Add jet_match_index as a matching candidate in the JetInfo of jet, and
        update the closest match
        Adapted directly from:
        pyjetty/alice_analysis/process/base/process_base.py
        """
        if jet.has_user_info[alian.JetInfo]():
            jet_user_info = jet.user_info[alian.JetInfo]()
        else:
            jet_user_info = alian.JetInfo()
            jet.set_user_info(jet_user_info)
        jet_user_info.matching_candidates.push_back(jet_match_index)
        if deltaR < jet_user_info.closest_jet_deltaR:
            jet_user_info.closest_jet_index = jet_match_index
            jet_user_info.closest_jet_deltaR = deltaR

    def is_match_unique(self, jet, matched_jets):
        """
        Return whether a jet has a unique match
        Adapted directly from:
        pyjetty/alice_analysis/process/base/process_base.py
        """
        if jet.has_user_info[alian.JetInfo]():
            jet_info = jet.user_info[alian.JetInfo]()
            if jet_info.matching_candidates.size() == 1:
                jet_match = matched_jets[jet_info.closest_jet_index]
                if jet_match.has_user_info[alian.JetInfo]():
                    jet_match_info = jet_match.user_info[alian.JetInfo]()
                    if jet_match_info.matching_candidates.size() == 1:
                        return True
        return False

    def is_geo_matched(self, jet1, jet2):
        deltaR = delta_R(jet1, jet2)

        # Add a matching candidate to the list if it is within the geometrical cut
        if deltaR < 0.6 * self.R:
            return True
        else:
            return False

    def mc_fraction(self, jet_pp, jet_combined):
        """
        Return the pt-fraction of the tracks in jet_pp that are contained in jet_combined.

        jet_combined is a CS jet whose constituents carry subtracted pT, so tracks are
        identified by user_index and their raw (unsubtracted) pT from jet_pp is summed;
        the denominator is the raw jet_pp pT. Only tracks of jet_pp count, not those of
        other pp jets. Tracks removed entirely by CS (kept with pT = 1e-50) do not count
        as contained, so a perfect match gives 1 only if CS removed none of them.
        """
        pt_total = jet_pp.pt()
        combined_pp_indices = {c.user_index() for c in self.real_trk_selector.select_from(jet_combined.constituents()) if c.user_index() >= 0}
        pt_contained = 0.
        for track in jet_pp.constituents():
          if track.user_index() in combined_pp_indices:
            pt_contained += track.pt()
        return pt_contained/pt_total

    def _fill_prong_matching(self, pp_subjet_a, pp_subjet_b, subjet_a, subjet_b, prefix, *, pp_jet_pt_bin, jet_pt_bin, event_weight=1.0):
        """
        Subjet prong matching between the SD splitting of the pp det jet and that of the
        matched CS jet (rho = 0), seen from the pp side:
          {prefix}_prong_match category (PRONG_CATEGORY) vs pp pT,g (pp_jet_pt_bin) and CS pT,g (jet_pt_bin)
        A pp subjet is matched to a CS subjet if mc_fraction(pp subjet, CS subjet)
        exceeds prong_match_threshold. Tracks fully removed by CS (pT = 1e-50) do not count as found.
        """
        statuses = []
        for pp_subjet, same, other in ((pp_subjet_a, subjet_a, subjet_b), (pp_subjet_b, subjet_b, subjet_a)):
            if self.mc_fraction(pp_subjet, same) > self.prong_match_threshold:
                statuses.append(PRONG_SAME)
            elif self.mc_fraction(pp_subjet, other) > self.prong_match_threshold:
                statuses.append(PRONG_OTHER)
            else:
                statuses.append(PRONG_NONE)
        category = PRONG_CATEGORY[tuple(statuses)]

        self.hists[f'{prefix}_prong_match'].Fill(pp_jet_pt_bin, jet_pt_bin, category, event_weight)

    # -----------------------------------------------------------------------
    # 3D EEC response (SD and the 2D EECs are in SubjetEECMixin, analysis/base/eec_utils.py)
    # -----------------------------------------------------------------------

    def _fill_response(self, subjet_a, subjet_b, pt_g, gen_subjet_a, gen_subjet_b, gen_pt_g, pp_ev, weight):
        """
        3D subjet EEC response (see the docstring) for one groomed matched jet.

        subjet_a, subjet_b: raw counterparts of the CS subjets (_raw_jet); pt_g: CS pT,g.
        gen_subjet_a, gen_subjet_b, gen_pt_g: the same for the matched pp gen jet.
        Pairs are matched by MC label: track_mcid of a pp track (user_index >= 0) and
        truth_mcid of a gen particle; OO tracks have no label, so pairs with an OO track
        never match. They are filled in h3_reco_oo_eec_*, not in h3_reco_all_eec_*.
        """
        track_mcid = pp_ev.data['track_mcid']
        truth_mcid = pp_ev.data['truth_mcid']

        def det_label(p):
            if p.user_index() < 0:
                return None
            label = int(track_mcid[p.user_index()])
            return label if label >= 0 else None

        def gen_label(p):
            return int(truth_mcid[p.user_index()])

        det_pairs = self.subjet_pairs(subjet_a, subjet_b)
        gen_pairs = self.subjet_pairs(gen_subjet_a, gen_subjet_b)
        for lab, lab_pairs in det_pairs.items():
            # pp-pp pairs -> reco_all (pair purity denominator); pairs with an OO track -> reco_oo (background)
            pp_pairs, oo_pairs = [], []
            for pair in lab_pairs:
                (pp_pairs if pair[0].user_index() >= 0 and pair[1].user_index() >= 0 else oo_pairs).append(pair)
            self.fill_pairs_3d(self.hists[f'h3_reco_all_eec_{lab}'], pp_pairs, ew_denom=pt_g, jet_pt_bin=pt_g, event_weight=weight)
            self.fill_pairs_3d(self.hists[f'h3_reco_oo_eec_{lab}'], oo_pairs, ew_denom=pt_g, jet_pt_bin=pt_g, event_weight=weight)
        # a dictionary of lists of tuples of fj.PseudoJet. looks like this:
        # {
        #     "aa": [(a0, a1), (a0, a2), (a1, a2)],
        #     "ab": [(a0, b0), (a0, b1), (a1, b0), (a1, b1), (a2, b0), (a2, b1)],
        #     "bb": [(b0, b1)]
        # }

        for lab in det_pairs:
            matched, _, gen_unmatched = self.match_pairs(det_pairs[lab], gen_pairs[lab], det_label, gen_label)
            # det_label is a function, passed in for callback in match_pairs
            # matched is ((track 1, track 2), (truth 1, truth 2))
            
            response = self.responses[lab]
            for d, g in matched:
                rl_d, w_d = self.pair_coords(d, pt_g)
                rl_g, w_g = self.pair_coords(g, gen_pt_g)
                # make sure that gen outside the truth binning isn't filled in response
                if not all(lo <= v < hi for (lo, hi), v in zip(self.gen_range, (gen_pt_g, rl_g, w_g))):
                    continue
                response.Fill(pt_g, rl_d, w_d, gen_pt_g, rl_g, w_g, weight)
                self.hists[f'h3_reco_matched_eec_{lab}'].Fill(pt_g, rl_d, w_d, weight)
                self.hists[f'h3_gen_matched_eec_{lab}'].Fill(gen_pt_g, rl_g, w_g, weight)
            for g in gen_unmatched:
                rl_g, w_g = self.pair_coords(g, gen_pt_g)
                response.Miss(gen_pt_g, rl_g, w_g, weight)

    # -----------------------------------------------------------------------
    # output / timing
    # -----------------------------------------------------------------------

    def finalize(self):
        pass

    def save(self):
        self.logger.info(f"Saving output to: {self.output_file}")

        with TFile(self.output_file, "RECREATE") as f:
            self.output.save(f)
            for response in self.responses.values():
                f.WriteTObject(response)
            if self.thermal:
                f.WriteTObject(TNamed("thermal_config", self.thermal.description))

        self.logger.info("Output saved.")

    def note_time(self, msg):
        self.logger.info(
            f"{msg}: ------- {self.fmt_time(perf_counter() - self.start_time)} -------",
            stacklevel=2,
        )

    def fmt_time(self, seconds):
        m, s = divmod(round(seconds), 60)
        h, m = divmod(m, 60)
        return f"{h:d}h {m:02d}m {s:02d}s"


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=(
            "Embed signal jet constituents into background events and compare "
            "grid-median vs jet-median rho estimation."
        )
    )
    parser.add_argument(
        '-i1', '--pp-file', type=str, required=True,
        help="pp input file (Run3 tree).",
    )
    parser.add_argument(
        '-i2', '--oo-file', type=str, default=None,
        help="OO input file (Run3 tree). Required, unless the config has a 'thermal' block.",
    )
    parser.add_argument(
        '-o', '--output-file', type=str, default="embed.root",
        help="Output ROOT file.",
    )
    parser.add_argument(
        '-c', '--config-file', type=str, required=True,
        help="YAML configuration file.",
    )
    parser.add_argument(
        '-t1', '--pp-tree-struct', type=str, default="config/mc_tstruct.yaml",
        help="YAML describing the pp tree structure (default: mc_tstruct.yaml).",
    )
    parser.add_argument(
        '-t2', '--oo-tree-struct', type=str, default="config/run3_tstruct.yaml",
        help="YAML describing the OO tree structure (default: auto-detected).",
    )
    parser.add_argument(
        '-n', '--nev', type=int, default=-1,
        help="Number of event pairs to process (-1 for all).",
    )
    parser.add_argument(
        '--lhc-run', type=int, default=3,
        help="LHC run number (used for both files).",
    )
    parser.add_argument(
        '--half', type=int, choices=(0, 1), default=None,
        help="Thermal closure test: analyze only the even (0) or odd (1) selected pp events (default: all).",
    )
    args = parser.parse_args()

    ana = EmbeddingAnalysis(
        pp_file=args.pp_file,
        oo_file=args.oo_file,
        output_file=args.output_file,
        cfg_file=args.config_file,
        pp_tree_struct=args.pp_tree_struct,
        oo_tree_struct=args.oo_tree_struct,
        nev=args.nev,
        lhc_run=args.lhc_run,
        half=args.half,
    )
    ana.run()
