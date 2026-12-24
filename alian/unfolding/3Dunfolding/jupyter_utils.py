import numpy as np

def findbin(h_axis, value): # inclusive on bottom bin, exclusive on top bin
    edges = h_axis.edges()
    for i in range(len(edges)-1):
        if edges[i] <= value and value < edges[i+1]:
            return i
    return len(edges)-1

def projectionXY(h):
    return np.sum(h, axis=2)

def projectionYZ(h):
    return np.sum(h, axis=0)

def projectionZY(h):
    return np.sum(h, axis=0).T   # (ny, nz) -> (nz, ny)

def xslice(h, bin_lo, bin_hi): # input can be any dimension
    h_slice = h[bin_lo:bin_hi]
    return np.sum(h_slice, axis=0)

def yslice(th2d, bin_lo, bin_hi): # input must be 2D np array
    h_slice = th2d.T[bin_lo:bin_hi]
    return np.sum(h_slice, axis=0)

def zslice(th3d, bin_lo, bin_hi): # input must be 3D np array
    h_slice = th3d[:, :, bin_lo:bin_hi]
    return np.sum(h_slice, axis=2)

def xslice_th3d(th3d, bin_lo, bin_hi): # input must be 3D np array
    h_slice = th3d[bin_lo:bin_hi, :, :]
    return np.sum(h_slice, axis=0)

def projectionX(h):
    if len(h.shape) == 3:
        return np.sum(projectionXY(h), axis=1)
    return np.sum(h, axis=1)

def projectionY(h):
    if len(h.shape) == 3:
        return np.sum(projectionXY(h), axis=0)
    return np.sum(h, axis=0)

def projectionZ(h):
    return np.sum(np.sum(h, axis=0), axis=0)

def rebin(h, bin_edges, factor):
    assert len(h) % factor == 0
    bin_width = bin_edges[1] - bin_edges[0]
    h_combined = np.array([np.sum(h[i*factor:(i+1)*factor]) for i in range(int(len(h) / factor))]) / factor
    bin_edges = bin_edges[::factor]
    return h_combined, bin_edges

def get_log_bincenters(logbins):
    return np.array([np.exp( (np.log(logbins[i+1]) + np.log(logbins[i])) / 2 ) for i in range(len(logbins)-1)])

def get_lin_bincenters(linbins):
    return np.array([(linbins[i+1] + linbins[i]) / 2 for i in range(len(linbins)-1)])

def safe_divide(a, b, filler=0):
    if filler == 1:
        return np.divide(a, b, out=np.ones_like(a), where=b!=0)
    return np.divide(a, b, out=np.zeros_like(a), where=b!=0)

def get_ratio_safe(num, denom, numerr=None, denomerr=None, filler=0):
    assert len(num) == len(denom)

    central_vals = safe_divide(num, denom, filler=filler)
    if numerr is None: numerr = np.zeros(len(num))
    if denomerr is None: denomerr = np.zeros(len(denom))

    assert len(denom) == len(numerr) and len(numerr) == len(denomerr)
    errs = np.sqrt( safe_divide(numerr, denom)**2 + safe_divide(num * denomerr, denom**2)**2 )
    return central_vals, errs

def get_ratio_err(num, denom, numerr, denomerr):
    return np.sqrt( (numerr / denom)**2 + (num * denomerr / (denom**2))**2 )

def get_binwidths(a):
    return np.array([a[i+1] - a[i] for i in range(len(a) - 1)])
    # return np.diff(bin_edges)

def get_err_ab(a, b, a_err=None, b_err=None):
    if a_err is None: a_err = np.zeros(len(a))
    if b_err is None: b_err = np.zeros(len(b))
    return np.sqrt( (b*a_err)**2 + (a*b_err)**2 )

# --- R_L rebinning (merge adjacent R_L bins after unfolding) ---

def rebin_rl_counts(U, factor=2):
    """Sum adjacent R_L bins (axis 0) of an (n_RL, n_E) array of counts."""
    U = np.asarray(U)
    n_rl = U.shape[0]
    if n_rl % factor != 0:
        raise ValueError(f"Number of R_L bins ({n_rl}) not divisible by rebin factor {factor}")
    return U.reshape(n_rl // factor, factor, *U.shape[1:]).sum(axis=1)

def rebin_rl_errors(E, factor=2):
    """Combine errors of adjacent R_L bins in quadrature (ignores bin-to-bin correlations)."""
    E = np.asarray(E)
    n_rl = E.shape[0]
    if n_rl % factor != 0:
        raise ValueError(f"Number of R_L bins ({n_rl}) not divisible by rebin factor {factor}")
    return np.sqrt((E**2).reshape(n_rl // factor, factor, *E.shape[1:]).sum(axis=1))

def rebin_rl_axis(edges, centers, factor=2):
    """Return merged edges, centers, widths. Keeps the same center convention
    (geometric or arithmetic) as the original binning."""
    edges = np.asarray(edges)
    centers = np.asarray(centers)
    new_edges = edges[::factor]
    new_widths = np.diff(new_edges)
    if np.all(edges > 0) and np.allclose(centers, np.sqrt(edges[:-1] * edges[1:])):
        new_centers = np.sqrt(new_edges[:-1] * new_edges[1:])   # log binning
    else:
        new_centers = 0.5 * (new_edges[:-1] + new_edges[1:])    # linear binning
    return new_edges, new_centers, new_widths
