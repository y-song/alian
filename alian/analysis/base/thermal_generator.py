"""
Toy thermal background for the thermal closure test (embed_cs.py with config/embed_thermal.yaml),
similar to pyjetty's ThermalGenerator. No hard-scattered particles, jets or flow.

  N               from the measured histogram cent_ntrack (data.py on OO MB), summed over cent_min to cent_max
  pT              above pt_min, from one of (thermal.pt.function in the config):
                    gamma       pT^(alpha - 1) exp(-pT / beta)
                    blast_wave  see blast_wave() below
  eta, phi        uniform
"""

import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from ROOT import TFile

PION_MASS = 0.13957 # GeV
BLAST_WAVE_PT_MAX = 30. # GeV, end of the sampling table; the spectrum is negligible there


def blast_wave(pt, T, beta_s, n):
    """
    Boost-invariant blast wave dN/dpT for pions, not normalized (pt: numpy array, GeV):
      pT mT int_0^1 x dx I0(pT sinh(rho) / T) K1(mT cosh(rho) / T),  rho = atanh(beta_s x^n)
    Only a parametrization of the measured spectrum, the parameters are not interpreted physically.
    """
    nodes, weights = np.polynomial.legendre.leggauss(48)
    nodes, weights = (nodes + 1) / 2, weights / 2 # for integrals from 0 to 1
    phi = (np.arange(200) + 0.5) * np.pi / 200    # I0(a) = average of exp(a cos(phi)) over 0 to pi
    t, dt = 6 * nodes, 6 * weights                # K1(b) = int_0^inf exp(-b cosh(t)) cosh(t) dt, negligible above 6
    mt = np.sqrt(pt**2 + PION_MASS**2)
    total = np.zeros_like(pt)
    for x, dx in zip(nodes, weights):
        rho = np.arctanh(beta_s * x**n)
        a, b = pt * np.sinh(rho) / T, mt * np.cosh(rho) / T
        # exp(a) and exp(-b) are taken out of I0 and K1, which would overflow at high pT
        i0 = np.exp(np.outer(a, np.cos(phi) - 1)).mean(axis=1)
        k1 = np.exp(-np.outer(b, np.cosh(t) - 1)) @ (np.cosh(t) * dt)
        total += x * dx * i0 * k1 * np.exp(a - b)
    return pt * mt * total


class ThermalGenerator:

    def __init__(self, cfg, pp_file, half=None):
        """
        cfg: the 'thermal' block of the config. pp_file and half (0, 1 or None, see embed_cs.py --half):
        give each pp file and each half its own random numbers.
        """
        self.pt_min = cfg['pt_min']
        self.eta_max = cfg['eta_max']
        self.pt_cfg = cfg['pt']
        if self.pt_cfg['function'] == 'blast_wave':
            self._make_blast_wave_table()
        elif self.pt_cfg['function'] != 'gamma':
            raise ValueError(f"thermal.pt.function: {self.pt_cfg['function']} is not implemented")

        # need to make sure half 0 and half 1 don't get the same thermal event
        seed = [cfg['seed'], zlib.crc32(Path(pp_file).name.encode())]
        if half is not None:
            seed.append(half + 1)
        self.rng = np.random.default_rng(seed)

        self.description = f"{cfg}, seed = {seed}"
        self._load_ntrack(cfg)

    def _load_ntrack(self, cfg):
        """List the filled N bins of the histogram, summed over the centrality range, and their probabilities."""
        f = TFile(cfg['ntrack_file'], "READ")
        h_cent_ntrack = f.Get('cent_ntrack')
        cent_min_bin = h_cent_ntrack.GetYaxis().FindBin(cfg['cent_min'])
        cent_max_bin = h_cent_ntrack.GetYaxis().FindBin(cfg['cent_max'] - 0.001)
        h = h_cent_ntrack.ProjectionX('ntrack', cent_min_bin, cent_max_bin)
        bins = []
        for ix in range(1, h.GetNbinsX() + 1):
            if h.GetBinContent(ix) > 0:
                bins.append((ix - 1, h.GetBinContent(ix))) # bin ix holds N = ix - 1
        f.Close()
        self.n, counts = np.array(bins).T
        self.prob = counts / counts.sum()

    def _make_blast_wave_table(self):
        """Cumulative distribution of the blast wave from pt_min to BLAST_WAVE_PT_MAX, used by _draw_pt."""
        self.table_pt = np.geomspace(self.pt_min, BLAST_WAVE_PT_MAX, 3000)
        y = blast_wave(self.table_pt, self.pt_cfg['T'], self.pt_cfg['beta_s'], self.pt_cfg['n'])
        cdf = np.concatenate([[0.], np.cumsum((y[1:] + y[:-1]) / 2 * np.diff(self.table_pt))])
        self.table_cdf = cdf / cdf[-1]

    def _draw_pt(self, n):
        """n values above pt_min. Gamma: those below pt_min are drawn again. Blast wave: from the table."""
        if self.pt_cfg['function'] == 'blast_wave':
            return np.interp(self.rng.random(n), self.table_cdf, self.table_pt)
        elif self.pt_cfg['function'] == 'gamma':
            alpha, beta = self.pt_cfg['alpha'], self.pt_cfg['beta']
            pt = self.rng.gamma(alpha, beta, n)
            while np.any(pt < self.pt_min):
                low = pt < self.pt_min
                pt[low] = self.rng.gamma(alpha, beta, low.sum())
            return pt

    def next_event(self):
        """One event, with the same .data arrays as an event read from an OO tree."""
        n = int(self.rng.choice(self.n, p=self.prob))
        pt = self._draw_pt(n)
        eta = self.rng.uniform(-self.eta_max, self.eta_max, n)
        phi = self.rng.uniform(0, 2 * np.pi, n)
        return SimpleNamespace(data={
            'track_pt': pt.astype(np.float32),
            'track_eta': eta.astype(np.float32),
            'track_phi': phi.astype(np.float32),
            'centrality': -1,
        })
