"""
Toy thermal background for the thermal closure test (embed_cs.py with config/embed_thermal.yaml),
similar to pyjetty's ThermalGenerator. No hard-scattered particles, jets or flow.

  N, centrality   drawn together from the measured 2D histogram cent_ntrack (data.py on OO MB)
  pT              gamma distribution, pT^(alpha - 1) exp(-pT / beta), above pt_min
  eta, phi        uniform
"""

import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from ROOT import TFile


class ThermalGenerator:

    def __init__(self, cfg, pp_file):
        """cfg: the 'thermal' block of the config. pp_file: gives each pp file its own random numbers."""
        self.pt_min = cfg['pt_min']
        self.eta_max = cfg['eta_max']
        self.pt_cfg = cfg['pt']
        if self.pt_cfg['function'] != 'gamma':
            raise ValueError(f"thermal.pt.function: {self.pt_cfg['function']} is not implemented")

        # same config seed and pp file name -> same events
        seed = [cfg['seed'], zlib.crc32(Path(pp_file).name.encode())]
        self.rng = np.random.default_rng(seed)
        self.description = f"{cfg}, seed = {seed}"

        self.load_ntrack(cfg)

    def load_ntrack(self, cfg):
        """List the filled (N, centrality) bins of the histogram and their probabilities."""
        f = TFile(cfg['ntrack_file'], "READ")
        h = f.Get(cfg['ntrack_hist'])
        bins = []
        for iy in range(1, h.GetNbinsY() + 1):
            cent = h.GetYaxis().GetBinCenter(iy)
            if cent < cfg['cent_min'] or cent > cfg['cent_max']:
                continue
            for ix in range(1, h.GetNbinsX() + 1):
                if h.GetBinContent(ix, iy) > 0:
                    bins.append((ix - 1, cent, h.GetBinContent(ix, iy))) # bin ix holds N = ix - 1
        f.Close()
        self.n, self.cent, counts = np.array(bins).T
        self.prob = counts / counts.sum()

    def draw_pt(self, n):
        """n values from the gamma distribution; those below pt_min are drawn again."""
        alpha, beta = self.pt_cfg['alpha'], self.pt_cfg['beta']
        pt = self.rng.gamma(alpha, beta, n)
        while np.any(pt < self.pt_min):
            low = pt < self.pt_min
            pt[low] = self.rng.gamma(alpha, beta, low.sum())
        return pt

    def next_event(self):
        """One event, with the same .data arrays as an event read from an OO tree."""
        i = self.rng.choice(len(self.n), p=self.prob)
        n = int(self.n[i])
        pt = self.draw_pt(n)
        eta = self.rng.uniform(-self.eta_max, self.eta_max, n)
        phi = self.rng.uniform(0, 2 * np.pi, n)
        # must be float32: the C++ function that makes the tracks does not check the type
        return SimpleNamespace(data={
            'track_pt': pt.astype(np.float32),
            'track_eta': eta.astype(np.float32),
            'track_phi': phi.astype(np.float32),
            'centrality': self.cent[i],
        })
