"""APD v5 physics: equal-length arms, heater-SHAPED bias, per-arm taper positions.

WHAT CHANGED FROM v4 (Nem, 10-11 Dec 2026)
  v4 deleted the path offset outright and demanded pi from geometry alone with
  only a 2 deg trim. That was too strict: Nem does not want the offset killed,
  he wants its SHAPE changed. Extra waveguide gives a bias going as
  n_eff(lam)/lam; a heater gives one going as 1/lam. So the design may carry a
  bias

      dphi_bias(lam) = phi0 * (1550 nm / lam),      |phi0| <= cap

  supplied by the heater on the active chip and divided out in the analysis on
  the passive chip. One design then serves both chips, and nothing on the mask
  needs nanometre-accurate path length. Caps to report: 5, 15, 40 deg.

  phi0 is ONE number per design (the nominal heater setting). The per-bias trim
  (<= 2 deg) is separate and covers fabrication spread, so the total 1/lam
  freedom at a given width bias is phi0 + trim_b.

OTHER CHANGES
  * Tapers: Nem asks for 80-160 um, so the 60 um class of v3/v4 is gone.
    taper_length() -> 160 um if the step crosses 5.6 um or |dw| > 1.2 um,
    else 80 um.
  * Widths: drawn widths restricted to 2.35-6.70 um so that EVERY width stays
    inside the 2.30-6.75 um table under the +-50 nm bias. v4 allowed 6.75,
    which the +50 nm bias pushed to 6.80 - off the end of the corrected table,
    i.e. silent extrapolation. Fixed here.
  * Arm length caps: 3.68 mm for (c), 2.5 mm for (b), per arm.
  * Lengths quoted on a 1 nm grid, and the arms are made equal ON that grid,
    not merely in the continuous solution.

TAPER PHASE
  Included, as in every version: the integral runs over straights and tapers
  alike, with w(z) = w0 + (w1-w0)(1-cos(pi z/L_t))/2 and n_eff(w(z),lam)
  integrated by 16-point Gauss-Legendre, the panel split at every width-grid
  node so no panel straddles a spline knot. With per-arm taper positions the
  taper phase cannot cancel between the arms, which is the whole point of
  integrating it rather than bolting it on.
"""
import csv
import os

import numpy as np
from scipy.interpolate import CubicSpline

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE = os.path.join(HERE, "StraightWaveguide_neff.csv")

CUTOFF_UM = 5.6          # the step size above which Nem's rule goes to 160 um
GUIDE = 3.4              # access / I-O guide width
LAM0 = 1.55              # the wavelength the heater phase is quoted at
BIASES = np.array([-0.05, 0.0, 0.05])
NOMINAL = 1
L_MIN = 60.0             # minimum straight section, as in v3
W_LO, W_HI = 2.35, 6.70  # drawn widths; +-50 nm keeps every width in the table

# ---------------------------------------------------------------- table
_rows = list(csv.DictReader(open(TABLE)))
_wl = sorted({round(float(r["wavelength"]), 6) for r in _rows})
_wd = sorted({round(float(r["width"]), 6) for r in _rows})
LAM = np.array(_wl)
WGRID = np.array(_wd)
NEFF = np.zeros((len(LAM), len(WGRID)))
_iw = {w: i for i, w in enumerate(_wd)}
_il = {l: i for i, l in enumerate(_wl)}
for r in _rows:
    NEFF[_il[round(float(r["wavelength"]), 6)],
         _iw[round(float(r["width"]), 6)]] = float(r["neff"])

# ONE spline over the width axis, returning all 21 wavelengths at once. (Building
# 21 separate splines and looping made the taper quadrature ~20x slower, which
# dominated the width search.) axis=1 keeps not-a-knot, matching scipy's default
# and Nem's module.
_SPL = CubicSpline(WGRID, NEFF, axis=1)
K = 2 * np.pi / LAM
TRIM_BASIS = LAM0 / LAM                      # the heater's shape
WCAND = np.array([w for w in WGRID if W_LO - 1e-9 <= w <= W_HI + 1e-9])

_NEFF_CACHE = {}


def neff(w):
    """n_eff(w) at every table wavelength. No extrapolation: w must be in range."""
    key = round(float(w), 6)
    v = _NEFF_CACHE.get(key)
    if v is None:
        if not (WGRID[0] - 1e-9 <= w <= WGRID[-1] + 1e-9):
            raise ValueError(f"width {w} um outside table {WGRID[0]}-{WGRID[-1]} um")
        v = _SPL(w)
        _NEFF_CACHE[key] = v
    return v


def neff_many(ws):
    """n_eff for an array of widths -> (len(ws), 21). Used by the taper quadrature.

    _SPL has the width axis at position 1, so evaluating at an array returns
    (21, n); transpose so the width index comes first.
    """
    ws = np.asarray(ws, float)
    if ws.min() < WGRID[0] - 1e-9 or ws.max() > WGRID[-1] + 1e-9:
        raise ValueError(f"width outside table {WGRID[0]}-{WGRID[-1]} um")
    return _SPL(ws).T


# ---------------------------------------------------------------- tapers
def taper_length(w0, w1):
    """Nem's v5 rule: 160 um for a big or threshold-crossing step, else 80 um."""
    d = abs(w1 - w0)
    if d < 1e-9:
        return 0.0
    crosses = min(w0, w1) < CUTOFF_UM < max(w0, w1)
    return 160.0 if (crosses or d > 1.2 + 1e-9) else 80.0


def arm_tapers(widths):
    """Taper length at each boundary of ONE arm, access guide to access guide."""
    e = [GUIDE] + list(widths) + [GUIDE]
    return [taper_length(e[i], e[i + 1]) for i in range(len(e) - 1)]


_GLX, _GLW = np.polynomial.legendre.leggauss(16)
_GS = 0.5 * (_GLX + 1.0)
_GW = 0.5 * _GLW
_TAPER_CACHE = {}


def taper_mean_neff(w0, w1):
    """(1/L) * integral of n_eff(w(z)) along a raised-cosine taper w0 -> w1.

    w(s) = w0 + (w1-w0)(1 - cos(pi s))/2 on s in [0,1]. The integral is split at
    every width-grid node the taper crosses, so no Gauss panel straddles a
    cubic-spline knot; 16 nodes per panel then integrates each smooth piece to
    machine precision.
    """
    key = (round(w0, 6), round(w1, 6))
    v = _TAPER_CACHE.get(key)
    if v is not None:
        return v
    if abs(w1 - w0) < 1e-12:
        v = neff(w0)
    else:
        lo, hi = min(w0, w1), max(w0, w1)
        nodes = [w for w in WGRID if lo + 1e-9 < w < hi - 1e-9]
        if w1 < w0:
            nodes = nodes[::-1]
        cuts = np.array([0.0]
                        + [np.arccos(np.clip(1 - 2 * (w - w0) / (w1 - w0), -1, 1)) / np.pi
                           for w in nodes] + [1.0])
        a, c = cuts[:-1], cuts[1:]
        keep = (c - a) > 1e-14
        a, c = a[keep], c[keep]
        # all panels x all Gauss nodes in one spline evaluation
        s = a[:, None] + (c - a)[:, None] * _GS[None, :]
        wq = w0 + (w1 - w0) * (0.5 - 0.5 * np.cos(np.pi * s))
        nq = neff_many(wq.ravel()).reshape(s.shape + (len(LAM),))
        v = np.einsum("p,q,pql->l", (c - a), _GW, nq)
    _TAPER_CACHE[key] = v
    return v


def arm_taper_opl(widths, tapers, bias):
    """Optical path (um of n_eff-weighted length) from one arm's tapers."""
    e = [GUIDE + bias] + [w + bias for w in widths] + [GUIDE + bias]
    out = np.zeros(len(LAM))
    for i, Lt in enumerate(tapers):
        if Lt > 0:
            out = out + Lt * taper_mean_neff(e[i], e[i + 1])
    return out


def arm_opl(widths, lengths, tapers, bias):
    """Total optical path of one arm: straights + tapers, at a given width bias."""
    out = arm_taper_opl(widths, tapers, bias)
    for w, L in zip(widths, lengths):
        out = out + L * neff(w + bias)
    return out


# ---------------------------------------------------------------- error
def raw_err(wt, wb, Lt, Lb, tap_t, tap_b, target):
    """err[b, j] = geometric differential phase - target. No bias, no trim."""
    out = []
    for bv in BIASES:
        out.append(K * (arm_opl(wt, Lt, tap_t, bv)
                        - arm_opl(wb, Lb, tap_b, bv)) - target)
    return np.array(out)


def residual(err, phi0, trim_max_deg=2.0):
    """Worst |error| per bias once phi0 is applied and a <= trim_max trim is re-fitted.

    phi0 is the designed heater bias (one number); the trim is re-fitted at each
    width bias, which is what Nem's metric asks for.
    """
    from scipy.optimize import linprog
    tmax = np.radians(trim_max_deg)
    out = []
    for e in np.atleast_2d(err):
        f = e + phi0 * TRIM_BASIS
        B = TRIM_BASIS[:, None]
        # The heater ADDS tau * (lam0/lam), so minimize max_j |f_j + tau B_j|:
        #   f + tau B <= t  ->  [ B, -1] x <= -f
        #  -f - tau B <= t  ->  [-B, -1] x <=  f
        # (Getting these two rows the other way round returns -tau. The worst
        # value is the same either way, because the bound on tau is symmetric,
        # but the reported trim and the trimmed curve come out sign-flipped.)
        rows = np.vstack([np.c_[B, -np.ones(len(LAM))], np.c_[-B, -np.ones(len(LAM))]])
        r = linprog([0, 1], A_ub=rows, b_ub=np.r_[-f, f],
                    bounds=[(-tmax, tmax), (0, None)], method="highs")
        out.append(dict(worst=float(r.x[1]), trim=float(r.x[0])))
    return out


def _minimax(e, B):
    """min over c of max_j |e_j - (B c)_j|."""
    from scipy.optimize import linprog
    nl, nk = B.shape
    rows = np.vstack([np.c_[-B, -np.ones(nl)], np.c_[B, -np.ones(nl)]])
    r = linprog(np.r_[np.zeros(nk), 1.0], A_ub=rows, b_ub=np.r_[-e, e],
                bounds=[(None, None)] * nk + [(0, None)], method="highs")
    return float(r.x[-1]), r.x[:nk]


def lattice_basis():
    """What a 3-section MZI lattice can remove: a cubic in wavelength, plus 1/lam.

    Anusha: the heaters correct low-order phase variation up to a 3rd-degree
    polynomial, a few degrees in amplitude. v3 stopped at x^2.
    """
    x = (LAM - LAM.mean()) / (0.5 * (LAM.max() - LAM.min()))
    return np.column_stack([np.ones_like(x), x, x ** 2, x ** 3, TRIM_BASIS])


def blind(err, phi0):
    """Worst over bias of what a cubic-capable lattice cannot remove."""
    B = lattice_basis()
    return max(_minimax(e + phi0 * TRIM_BASIS, B)[0] for e in np.atleast_2d(err))


# ---------------------------------------------------------------- geometry
def geometry(widths, lengths, tapers):
    """Element list for one arm: (kind, start, length, w_start, w_end).

    Alternates taper / straight / taper / ... from the access guide and back.
    start positions accumulate exactly, so the table and any layout drawn from
    it agree to the nm.
    """
    e = [GUIDE] + list(widths) + [GUIDE]
    items = []
    for i, Lt in enumerate(tapers):
        if Lt > 0:
            items.append(["taper", Lt, e[i], e[i + 1]])
        if i < len(lengths):
            # Merge with the previous straight when the optimiser gave two
            # adjacent sections the same width (then the taper between them is
            # zero length and there is physically one straight, not two). Keeps
            # the table something Anusha can draw element by element.
            if (items and items[-1][0] == "straight"
                    and abs(items[-1][2] - widths[i]) < 1e-9):
                items[-1][1] += lengths[i]
            else:
                items.append(["straight", lengths[i], widths[i], widths[i]])
    out, z = [], 0.0
    for kind, L, w0, w1 in items:
        out.append((kind, z, L, w0, w1))
        z += L
    return out, z
