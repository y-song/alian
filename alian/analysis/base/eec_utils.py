"""
Subjet EEC pairs in the 3D unfolding binning (pT,g, R_L, w), shared by the data
(analysis/test/data.py) and the response (analysis/test/embed_cs.py), so that both use
the same pairs, weight definition and track cut.

Conventions (following unfolding/process/make_rms_etc.py, except where noted):
  - labels aa, ab, bb: pairs within the leading subjet, across, within the subleading.
  - each unordered pair is counted ONCE: combinations for AA and BB, A x B for AB.
    (The 2D *_eec_aa / _bb histograms use both orders, so they are 2x the projection;
    *_eec_ab uses one orientation, the same as here.)
  - w = pT_i pT_j / pT,g^2 with the pT of the tracks given (raw tracks for CS jets)
    and pT,g passed by the caller (subtracted pT,g for CS jets).
  - pairs are matched det-gen by the unordered pair of MC labels, per label: a det AA
    pair whose gen partner is in AB is unmatched at both levels.
"""

import itertools

from .utils import delta_R


def subjet_pairs(subjet_a, subjet_b, trk_selector):
    """Return {label: list of (p1, p2)}, label in ("aa", "ab", "bb"), for the tracks of the
    subjets passing trk_selector."""
    tracks_a = trk_selector.select_from(subjet_a.constituents())
    tracks_b = trk_selector.select_from(subjet_b.constituents())
    return {
        "aa": list(itertools.combinations(tracks_a, 2)),
        "ab": list(itertools.product(tracks_a, tracks_b)),
        "bb": list(itertools.combinations(tracks_b, 2)),
    }


def pair_coords(pair, pt_g):
    """(R_L, w) of a pair, w = pT_1 pT_2 / pT,g^2."""
    p1, p2 = pair
    return delta_R(p1, p2), p1.pt() * p2.pt() / (pt_g * pt_g)


def fill_pairs_3d(h3, pairs, pt_g, weight=1.0):
    """Fill h3(pT,g, R_L, w) once per pair."""
    for pair in pairs:
        rl, w = pair_coords(pair, pt_g)
        h3.Fill(pt_g, rl, w, weight)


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

    # gen pairs not yet matched, one per key: labels are assumed unique within an event,
    # so two gen pairs never share a key (checked below, instead of silently overwriting)
    gen_by_key = {}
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
