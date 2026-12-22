''' Bend-to-straight offsets, bend loss and bend n_eff from the FemSIM bend-mode scan.

A bend pushes its mode toward the outside of the curve, so a straight guide butted against a bend couples with a
mismatch. Shifting the bend guide toward the inside of the curve by the right amount (Straight_offset in the .ind)
recovers it. That amount is the lateral shift of the bend mode that maximizes its overlap with the straight-guide mode.

Files expected from the FemSIM bend scan, for each radius and wavelength:

    <mode_dir>/<root>_Wav1p450_Radius500p000.mon      mode list: z column = mode number
    <mode_dir>/<root>_Wav1p450_Radius500p000.nef      n_eff of each mode: index, Re n_eff, Im n_eff
    <mode_dir>/<root>_Wav1p450_Radius500p000_ex.m00   Ex field of mode 0 (.m01, .m02, ...)

The straight-guide reference is the fundamental mode of the straight-waveguide library (modes.mode_field), by
default the 3.4 um wide guide, resampled onto the bend-mode grid if the grids differ. In a 3.4 x 3.4 um guide the TE
and TM modes are degenerate, so the stored mode may be a TE/TM mixture; the overlap uses only the normalized Ex field,
and both polarizations share the same Ex/Ey profile in a square guide, so the mixture does not matter to first order.
Both fields must have the guide centered at x = 0.

Offsets are signed: positive means "move the bend guide toward +x".

Contents
--------
Bend-to-straight offsets
    straight_offset, junction_offset, bend_offsets; straight_offset interpolates between scanned radii and
    wavelengths
Bend loss
    build_bend_loss_table, get_loss, sbend_loss: loss in dB/cm from Im(n_eff) of the TE bend mode
Bend n_eff
    build_bend_neff_table, bend_neff, BendModel: complex n_eff of the TE bend mode at any radius and wavelength
'''
from __future__ import annotations

import os
import re
from functools import lru_cache

import numpy as np
from scipy.ndimage import shift as nd_shift
from scipy.optimize import minimize_scalar

from .fields import FieldData, read_mode, regrid
from .geometry import sbend_lengths
from .modes import MODE_LIB_DIR, mode_field, straight_model
from .monitors import read_monitor
from .utils import interp_pchip, param_str, parse_param

BEND_MODE_DIR = r"D:\DATA\ETL_PIC\simulation\rsoft_lib\StraightWaveguide_simulatedBend_neff_table"
BEND_MODE_ROOT = "StraightWaveguide_simulatedBend"


# --------------------------------------------------------------------------- #
# Locating and reading the TE mode
# --------------------------------------------------------------------------- #

def bend_stem(radius, wav, mode_dir=BEND_MODE_DIR, root=BEND_MODE_ROOT):
    ''' Common path prefix of the FemSIM files for one radius and wavelength.

    Parameters
    ----------
    radius : float
        Bend radius, in um
    wav : float
        Wavelength, in um
    mode_dir : str
        Directory of the FemSIM bend scan
    root : str
        File-name root of the scan

    Returns
    -------
    stem : str
        <mode_dir>/<root>_Wav<wav>_Radius<radius>, without an extension (e.g. ..._Wav1p450_Radius500p000)
    '''
    return os.path.join(mode_dir, f"{root}_Wav{param_str(wav)}_Radius{param_str(radius)}")


def te_mode_index(radius, wav, mode_dir=BEND_MODE_DIR, root=BEND_MODE_ROOT, n_candidates=2):
    ''' Mode number of the fundamental TE (Ex-dominant) bend mode.

    Takes the n_candidates modes with the largest first-monitor value in the .mon file and returns the one
    whose Ex field has the largest peak.

    Parameters
    ----------
    radius : float
        Bend radius, in um
    wav : float
        Wavelength, in um
    mode_dir : str
        Directory of the FemSIM bend scan
    root : str
        File-name root of the scan
    n_candidates : int
        Number of modes compared

    Returns
    -------
    index : int
        Mode number: the NN of the _ex.mNN file and the row of the .nef file
    '''
    stem = bend_stem(radius, wav, mode_dir, root)
    mon = read_monitor(stem + ".mon")
    cand = mon.z[np.argsort(mon.values[:, 0])[::-1]][:n_candidates].astype(int)
    peaks = [read_mode(f"{stem}_ex.m{k:02d}").peak_amp() for k in cand]
    return int(cand[int(np.argmax(peaks))])


def read_te_mode(radius, wav, mode_dir=BEND_MODE_DIR, root=BEND_MODE_ROOT, n_candidates=2):
    ''' Ex field of the fundamental TE bend mode at one radius and wavelength.

    Parameters
    ----------
    radius : float
        Bend radius, in um
    wav : float
        Wavelength, in um
    mode_dir : str
        Directory of the FemSIM bend scan
    root : str
        File-name root of the scan
    n_candidates : int
        Number of modes compared to find the TE mode (see te_mode_index)

    Returns
    -------
    field : FieldData
        Ex field of the TE mode
    '''
    k = te_mode_index(radius, wav, mode_dir, root, n_candidates)
    return read_mode(f"{bend_stem(radius, wav, mode_dir, root)}_ex.m{k:02d}")


@lru_cache(maxsize=64)
def read_straight_mode(wav, width=3.4, mode_dir=MODE_LIB_DIR):
    ''' Ex field of the straight-guide fundamental mode from the mode library.

    Cached, so each (wavelength, width) is read once.

    Parameters
    ----------
    wav : float
        Wavelength, in um
    width : float
        Guide width, in um
    mode_dir : str
        Directory of the straight-waveguide mode library

    Returns
    -------
    field : FieldData
        Ex field of the Ex-dominant fundamental mode (modes.mode_field)
    '''
    return read_mode(mode_field(wav, width, mode_dir=mode_dir)[0])


# --------------------------------------------------------------------------- #
# Offset from two modes
# --------------------------------------------------------------------------- #

def mode_centroid_x(f: FieldData) -> float:
    ''' Intensity-weighted centroid of a mode along x.

    Parameters
    ----------
    f : FieldData
        Mode field

    Returns
    -------
    x : float
        Centroid of |E|^2 along x (summed over y), in um
    '''
    p = (f.amp ** 2).sum(axis=0)            # sum over y -> (nx,)
    return float((f.x * p).sum() / p.sum())


def best_offset(f_straight: FieldData, f_bend: FieldData, smax=0.5):
    ''' Shift of the bend guide that maximizes its overlap with the straight-guide mode.

    Shifting the bend mode by s along x is equivalent to moving the bend guide by s. Uses the scalar overlap of the
    signed Ex fields.

    Parameters
    ----------
    f_straight : FieldData
        Straight-guide mode; resampled onto the grid of f_bend if the grids differ
    f_bend : FieldData
        Bend mode
    smax : float
        Search range of the shift, +-smax, in um

    Returns
    -------
    s_star : float
        Optimal shift, in um (+ = toward +x)
    eta_0 : float
        Power overlap with no shift
    eta_best : float
        Power overlap at s_star (1 - eta is the mismatch loss)
    '''
    f_straight = regrid(f_straight, f_bend)
    dx = f_straight.x[1] - f_straight.x[0]
    a, b = f_straight.signed_field(), f_bend.signed_field()
    na, nb = np.sqrt((a ** 2).sum()), np.sqrt((b ** 2).sum())

    def eta(s):
        bs = nd_shift(b, (0, s / dx), order=3, mode="constant", cval=0.0)
        return ((a * bs).sum() / (na * nb)) ** 2

    res = minimize_scalar(lambda s: -eta(s), bounds=(-smax, smax),
                          method="bounded", options={"xatol": 1e-4})
    return float(res.x), float(eta(0.0)), float(-res.fun)


@lru_cache(maxsize=256)
def _straight_offset_exact(radius, wav, ref_width, mode_dir, root, ref_dir, smax):
    ''' Bend-to-straight offset at a (radius, wavelength) point of the FemSIM scan.

    Cached, so each point is computed once (straight_offset calls it for every scanned radius it interpolates between).

    Parameters
    ----------
    radius : float
        Bend radius, in um; must be a radius of the scan
    wav : float
        Wavelength, in um; must be a wavelength of the scan
    ref_width : float
        Width of the straight reference guide, in um
    mode_dir : str
        Directory of the FemSIM bend scan
    root : str
        File-name root of the scan
    ref_dir : str
        Directory of the straight-waveguide mode library
    smax : float
        Search range of the shift, +-smax, in um

    Returns
    -------
    offset : float
        Signed offset, in um (+ = move the bend guide toward +x)
    centroid_shift : float
        Independent estimate from the mode centroids, in um
    eta_no_offset : float
        Power overlap without the offset
    eta_offset : float
        Power overlap with the offset
    '''
    ref = read_straight_mode(wav, ref_width, ref_dir)
    bend = read_te_mode(radius, wav, mode_dir, root)
    s, eta0, eta1 = best_offset(ref, bend, smax)
    return s, -(mode_centroid_x(bend) - mode_centroid_x(regrid(ref, bend))), eta0, eta1


def scanned_points(mode_dir=BEND_MODE_DIR, root=BEND_MODE_ROOT):
    ''' Radius and wavelength pairs of the FemSIM bend scan.

    A point counts as scanned if its .mon file exists.

    Parameters
    ----------
    mode_dir : str
        Directory of the FemSIM bend scan
    root : str
        File-name root of the scan

    Returns
    -------
    points : list of (float, float)
        (radius, wavelength) pairs in um, sorted
    '''
    pattern = re.compile(rf"^{re.escape(root)}_Wav(\d+p\d+)_Radius(\d+p\d+)\.mon$", re.IGNORECASE)
    return sorted((parse_param(h.group(2)), parse_param(h.group(1))) for h in map(pattern.match, os.listdir(mode_dir)) if h)


def straight_offset(radius, wav, ref_width=3.4, mode_dir=BEND_MODE_DIR, root=BEND_MODE_ROOT,
                    ref_dir=MODE_LIB_DIR, smax=0.5, details=False, interpolate=True):
    ''' Signed bend-to-straight offset for one radius and wavelength.

    Positive means "move the bend guide toward +x"; the magnitude is the value for Straight_offset in the .ind (or for
    offset_wavelength in Circuit.add_route). The reference is the straight-guide mode of width ref_width from ref_dir;
    the bend mode comes from the FemSIM scan in mode_dir.

    If (radius, wav) is a point of the scan, the offset is computed from its mode. Otherwise, with interpolate=True, it
    is interpolated from the scanned radii at that wavelength, or, if the wavelength was not scanned, at the two scanned
    wavelengths around it and then linearly in wavelength. The offset falls roughly as 1/R, so offset * R is
    interpolated in R (PCHIP). Above the largest scanned radius offset * R is held (offset ~ 1/R, with a warning).

    Parameters
    ----------
    radius : float
        Bend radius, in um
    wav : float
        Wavelength, in um
    ref_width : float
        Width of the straight reference guide, in um
    mode_dir : str
        Directory of the FemSIM bend scan
    root : str
        File-name root of the scan
    ref_dir : str
        Directory of the straight-waveguide mode library
    smax : float
        Search range of the shift, +-smax, in um
    details : bool
        Return a dict with more information instead of the offset alone
    interpolate : bool
        Interpolate a point that was not scanned; False raises FileNotFoundError for such a point

    Returns
    -------
    offset : float
        Signed offset, in um; with details=True, a dict instead: offset, interpolated (bool), and for a scanned
        point centroid_shift, eta_no_offset and eta_offset (power overlap without and with the offset; 1 - eta is the
        mismatch loss), for an interpolated one the wavelengths and radii it was interpolated from

    Raises
    ------
    ValueError
        Radius below the smallest scanned radius, or wavelength outside the scanned wavelengths
    FileNotFoundError
        No scan in mode_dir, or interpolate=False and the point was not scanned
    '''
    import warnings
    args = (ref_width, mode_dir, root, ref_dir, smax)
    if os.path.exists(bend_stem(radius, wav, mode_dir, root) + ".mon") or not interpolate:
        s, centroid, eta0, eta1 = _straight_offset_exact(float(radius), float(wav), *args)
        if not details:
            return s
        return dict(offset=s, interpolated=False, centroid_shift=centroid, eta_no_offset=eta0, eta_offset=eta1)

    points = scanned_points(mode_dir, root)
    wavs = np.array(sorted({w for _, w in points}))
    if len(wavs) == 0:
        raise FileNotFoundError(f"No {root}_Wav*_Radius*.mon files in {mode_dir}")
    if np.any(np.isclose(wavs, wav, rtol=0, atol=5e-4)):
        use = [(float(wavs[np.isclose(wavs, wav, rtol=0, atol=5e-4)][0]), 1.0)]
    elif wavs[0] < wav < wavs[-1]:
        hi = int(np.searchsorted(wavs, wav))
        t = (wav - wavs[hi - 1]) / (wavs[hi] - wavs[hi - 1])
        use = [(float(wavs[hi - 1]), 1 - t), (float(wavs[hi]), t)]
    else:
        raise ValueError(f"Wavelength {wav:g} um is outside the bend scan ({wavs[0]:g}-{wavs[-1]:g} um) in {mode_dir}")

    total, used = 0.0, {}
    for w, weight in use:
        radii = np.array(sorted({r for r, w2 in points if abs(w2 - w) < 5e-4}))
        if radius < radii[0] * (1 - 1e-9):
            raise ValueError(f"Radius {radius:g} um is below the smallest scanned radius at {w:g} um ({radii[0]:g} um); "
                             f"the offset is not extrapolated toward small radii")
        q = np.array([_straight_offset_exact(float(r), w, *args)[0] * r for r in radii])        # offset * R
        if radius > radii[-1] * (1 + 1e-9):
            warnings.warn(f"Radius {radius:g} um is above the largest scanned radius at {w:g} um ({radii[-1]:g} um): "
                          f"the offset is extrapolated as 1/R from it")
            value = q[-1] / radius
        else:
            value = float(interp_pchip(radii, q, [radius])[0]) / radius
        total += weight * value
        used[w] = radii
    if not details:
        return total
    return dict(offset=float(total), interpolated=True, wavelengths=list(used), radii={w: [float(x) for x in r] for w, r in used.items()})


def mirror_x(f: FieldData) -> FieldData:
    ''' Field reflected about x = 0: the mode of the same bend curving the other way.

    The sign of the Ex component also flips under this reflection; the overlaps used here do not depend on that sign.

    Parameters
    ----------
    f : FieldData
        Mode field

    Returns
    -------
    mirrored : FieldData
        The reflected field, on the grid of f
    '''
    g = FieldData(x=-f.x[::-1].copy(), y=f.y.copy(), amp=f.amp[:, ::-1].copy(), phase=f.phase[:, ::-1].copy(),
                  wavelength=f.wavelength, y_extra_tokens=list(f.y_extra_tokens),
                  preamble=list(f.preamble), keyword=f.keyword)
    return regrid(g, f)


def junction_offset(radius, wav, radius2=None, same_direction=False, mode_dir=BEND_MODE_DIR,
                    root=BEND_MODE_ROOT, ref_dir=MODE_LIB_DIR, smax=2.0, details=False):
    ''' Optimal bend-to-bend offset at the junction of two circular arcs.

    The field leaving the first arc (radius) is its bend mode, displaced toward the outside of that arc. This finds the
    lateral shift of the second arc (radius2) that maximizes the overlap between the two arcs' bend modes at the
    junction. With the arcs curving in opposite directions (an S-bend) the offset is, to first order, the sum of the two
    bend-to-straight offsets; curving the same way (a compound curve), their difference.

    Parameters
    ----------
    radius : float
        Radius of the first arc, in um
    wav : float
        Wavelength, in um
    radius2 : float or None
        Radius of the second arc, in um (None: the same as radius)
    same_direction : bool
        True if both arcs curve the same way; False (an S-bend): the second arc's mode is the mirror image of the mode
        of a bend of radius2
    mode_dir : str
        Directory of the FemSIM bend scan; both (radius, wav) points must be scanned
    root : str
        File-name root of the scan
    ref_dir : str
        Directory of the straight-waveguide mode library (for the first-order estimate with details=True)
    smax : float
        Search range of the shift, +-smax, in um
    details : bool
        Return a dict with more information instead of the offset alone

    Returns
    -------
    offset : float
        Shift to apply to the second arc, in um, signed in the frame of the FemSIM bend (use abs() as for
        straight_offset); with details=True, a dict instead: offset, centroid_shift (difference of the mode centroids),
        eta_no_offset and eta_offset (power overlap of the two arcs' modes without and with the offset; 1 - eta is the
        mismatch loss), straight_offset_1 and straight_offset_2 (bend-to-straight offsets of the two radii, or None),
        first_order (their sum or difference) and ratio (abs(offset) / first_order)
    '''
    radius2 = radius if radius2 is None else radius2
    bend1 = read_te_mode(radius, wav, mode_dir, root)
    bend2 = bend1 if radius2 == radius else read_te_mode(radius2, wav, mode_dir, root)
    second = bend2 if same_direction else mirror_x(bend2)         # the second arc's mode in the frame of the first
    s, eta0, eta1 = best_offset(bend1, second, smax)
    if not details:
        return s
    try:
        s1 = abs(straight_offset(radius, wav, mode_dir=mode_dir, root=root, ref_dir=ref_dir))
        s2 = s1 if radius2 == radius else abs(straight_offset(radius2, wav, mode_dir=mode_dir, root=root, ref_dir=ref_dir))
        first_order = abs(s1 - s2) if same_direction else s1 + s2
    except (FileNotFoundError, OSError, ValueError):
        s1 = s2 = first_order = None
    return dict(offset=s,
                centroid_shift=mode_centroid_x(bend1) - mode_centroid_x(second),
                eta_no_offset=eta0, eta_offset=eta1,
                straight_offset_1=s1, straight_offset_2=s2, first_order=first_order,
                ratio=(abs(s) / first_order) if first_order else None)


def bend_offsets(radii, directions, wav, mode_dir=BEND_MODE_DIR, root=BEND_MODE_ROOT, ref_dir=MODE_LIB_DIR,
                 exact=False):
    ''' Signed lateral shifts for a chain of circular arcs, from the bend-mode displacement.

    A bend mode is displaced toward the outside of its arc, so each arc is shifted toward its inside (the side of its
    center of curvature) by the displacement of its radius. The shifts add up to zero, so the straights before and after
    the chain stay where the geometry puts them.

    Parameters
    ----------
    radii : list of float
        Radius of each arc in order, in um, e.g. [500, 500] for an S-bend
    directions : list of int
        +1 if the arc turns toward +x as z increases (center of curvature at +x), -1 if toward -x; an S-bend is
        [+1, -1] or [-1, +1]
    wav : float
        Wavelength, in um
    mode_dir : str
        Directory of the FemSIM bend scan
    root : str
        File-name root of the scan
    ref_dir : str
        Directory of the straight-waveguide mode library
    exact : bool
        False: the displacement of a radius is abs(straight_offset). True: each junction magnitude comes from the full
        overlap of the two arcs' modes (junction_offset), only its sign from the rule above; both radii must be scanned

    Returns
    -------
    shifts : dict
        entry (shift of the first arc relative to the straight before it), junctions (list: shift of each arc relative
        to the end of the previous one) and exit (shift of the straight after the last arc relative to that arc's end),
        in um, in CAD x
    '''
    delta = [abs(straight_offset(R, wav, mode_dir=mode_dir, root=root, ref_dir=ref_dir)) for R in radii]
    shifts = [d * k for d, k in zip(directions, delta)]                  # each arc, toward its inside
    junctions = [shifts[k + 1] - shifts[k] for k in range(len(radii) - 1)]
    if exact:
        for k in range(len(junctions)):
            same = directions[k] == directions[k + 1]
            magnitude = abs(junction_offset(radii[k], wav, radii[k + 1], same_direction=same, mode_dir=mode_dir,
                                            root=root, ref_dir=ref_dir))
            junctions[k] = np.sign(junctions[k]) * magnitude
    return dict(entry=shifts[0], junctions=junctions, exit=-shifts[-1])


# --------------------------------------------------------------------------- #
# Bend loss from the imaginary part of n_eff, and lookup of the loss table
#
# 1. build_bend_loss_table turns Im(n_eff) of the TE bend mode at each (radius, wavelength) into a
#    loss in dB/cm and writes the CSV (radius, wavelength, loss_dB_per_cm).
# 2. get_loss(radius, wavelength) reads that CSV and interpolates.
# 3. sbend_loss combines it with the S-bend length (geometry.sbend_lengths) into the expected loss of
#    a whole S-bend, as a dB value and as a fraction of the power.
# --------------------------------------------------------------------------- #

BEND_LOSS_CSV = (r"D:\DATA\ETL_PIC\simulation\rsoft_lib\StraightWaveguide_simulatedBend_neff_table"
                 r"\StraightWaveguide_simulatedBend_bendloss_dB_per_cm.csv")


def loss_dB_per_cm_from_neff_imag(neff_imag, wav):
    ''' Power loss from the imaginary part of n_eff.

    The field decays as exp(-k0 Im(n_eff) z), so the power decays with alpha = 4 pi |Im(n_eff)| / wav.

    Parameters
    ----------
    neff_imag : float or ndarray
        Imaginary part of n_eff (its sign is ignored)
    wav : float or ndarray
        Wavelength, in um

    Returns
    -------
    loss : float or ndarray
        Power loss, in dB/cm
    '''
    alpha_per_um = 4 * np.pi * np.abs(neff_imag) / wav
    return alpha_per_um * 1e4 * 10 / np.log(10)


@lru_cache(maxsize=4)
def load_loss_table(path=BEND_LOSS_CSV):
    ''' Bend-loss table, read from its CSV.

    Cached per path; call load_loss_table.cache_clear() after regenerating the CSV.

    Parameters
    ----------
    path : str
        CSV written by build_bend_loss_table (columns radius, wavelength, loss_dB_per_cm)

    Returns
    -------
    table : dict
        {radius: (wavelengths, loss_dB_per_cm)}, sorted by radius; arrays sorted by wavelength
    '''
    import pandas as pd
    df = pd.read_csv(path)
    table = {}
    for r, sub in df.groupby("radius"):
        sub = sub.sort_values("wavelength")
        table[float(r)] = (sub.wavelength.to_numpy(float), sub.loss_dB_per_cm.to_numpy(float))
    return dict(sorted(table.items()))


def get_loss(radius, wavelength, loss_file=None, log_radius=False, strict=False):
    ''' Bend loss at a given radius and wavelength, from the loss table.

    Linear interpolation in wavelength at each tabulated radius, then in radius. Loss falls roughly exponentially with
    radius, so log_radius=True interpolates log(loss) in radius instead, which is more accurate between widely spaced
    radii. Outside the table the end values are used (np.interp clamps), unless strict=True.

    Parameters
    ----------
    radius : float
        Bend radius, in um (a single value)
    wavelength : float or ndarray
        Wavelength(s), in um
    loss_file : str or None
        Loss-table CSV (None: BEND_LOSS_CSV)
    log_radius : bool
        Interpolate log(loss) in radius
    strict : bool
        Raise ValueError outside the table instead of clamping

    Returns
    -------
    loss : float or ndarray
        Bend loss, in dB/cm, one value per wavelength

    Raises
    ------
    ValueError
        strict=True and (radius, wavelength) outside the table
    '''
    table = load_loss_table(loss_file or BEND_LOSS_CSV)
    radii = np.array(list(table))
    if strict:
        wmin = max(w[0] for w, _ in table.values())
        wmax = min(w[-1] for w, _ in table.values())
        if not (radii[0] <= radius <= radii[-1]) or np.any(np.asarray(wavelength) < wmin) \
                or np.any(np.asarray(wavelength) > wmax):
            raise ValueError(f"(radius={radius}, wavelength={wavelength}) is outside the table "
                             f"(radii {radii[0]:g}-{radii[-1]:g} um, wavelengths {wmin:g}-{wmax:g} um)")
    at_radii = np.array([np.interp(wavelength, w, loss) for w, loss in table.values()])   # (n_radii[, n_wav])

    def over_radius(values):
        if log_radius:
            return np.exp(np.interp(radius, radii, np.log(values)))
        return np.interp(radius, radii, values)

    if at_radii.ndim == 1:
        return over_radius(at_radii)
    return np.array([over_radius(at_radii[:, j]) for j in range(at_radii.shape[1])])     # wavelength array


def sbend_loss(R, d, wav, junction_offset=0.0, straight_offset=0.0, loss_file=None, log_radius=False):
    ''' Expected loss of a circular S-bend, from the loss table.

    Uses the loss table along the arc length of the bend (geometry.sbend_lengths).

    Parameters
    ----------
    R : float
        Arc radius, in um
    d : float
        Lateral offset of the S-bend, in um
    wav : float or ndarray
        Wavelength(s), in um
    junction_offset : float
        Offset at the junction of the two arcs, in um
    straight_offset : float
        Bend-to-straight offset at each end, in um
    loss_file : str or None
        Loss-table CSV (None: BEND_LOSS_CSV)
    log_radius : bool
        Interpolate log(loss) in radius (see get_loss)

    Returns
    -------
    loss_dB : float or ndarray
        Total loss, in dB
    loss_fraction : float or ndarray
        Fraction of the power lost, 1 - 10**(-loss_dB / 10)
    '''
    arc_length_um = sbend_lengths(R, d, junction_offset, straight_offset)[0]
    loss_dB = get_loss(R, wav, loss_file, log_radius) * arc_length_um * 1e-4      # dB/cm * cm
    return loss_dB, 1 - 10 ** (-loss_dB / 10)


def build_bend_loss_table(radii, wavs, mode_dir=BEND_MODE_DIR, root=BEND_MODE_ROOT, csv_path=None):
    ''' Bend-loss table from the FemSIM bend-mode scan.

    For each (radius, wavelength) it finds the fundamental TE mode (te_mode_index), reads the imaginary part of its n_eff
    from the .nef file (column 2 of the row of that mode) and converts it to dB/cm. Missing or unreadable runs are
    skipped, with a warning.

    Parameters
    ----------
    radii : list of float
        Bend radii, in um
    wavs : list of float
        Wavelengths, in um
    mode_dir : str
        Directory of the FemSIM bend scan
    root : str
        File-name root of the scan
    csv_path : str or None
        Also save the table to this CSV

    Returns
    -------
    table : pandas.DataFrame
        Columns radius, wavelength, neff_imag, loss_dB_per_cm
    '''
    import pandas as pd

    rows, skipped = [], 0
    for R in radii:
        for wav in wavs:
            try:
                k = te_mode_index(R, wav, mode_dir, root)
                nef = np.atleast_2d(np.genfromtxt(bend_stem(R, wav, mode_dir, root) + ".nef"))
                im = nef[k, 2]
            except (FileNotFoundError, OSError, IndexError, ValueError):
                skipped += 1
                continue
            rows.append(dict(radius=R, wavelength=wav, neff_imag=im,
                             loss_dB_per_cm=float(loss_dB_per_cm_from_neff_imag(im, wav))))
    if skipped:
        print(f"Warning: {skipped} (radius, wavelength) combinations were skipped (missing or unreadable files).")
    df = pd.DataFrame(rows)
    if csv_path:
        df.to_csv(csv_path, index=False)
    return df


# --------------------------------------------------------------------------- #
# n_eff of the bend mode as a function of radius and wavelength
#
# 1. build_bend_neff_table reads Re and Im n_eff of the TE bend mode at each (radius, wavelength) of the FemSIM scan.
# 2. bend_neff interpolates it. The real part is interpolated as the shift from the straight guide's n_eff times R^2 (which varies
#    slowly with R, so a table of a few radii serves), and the loss as ln|Im n_eff| (loss falls roughly exponentially with R).
#    Above the largest tabulated radius the shift is continued as 1/R^2 and ln|Im n_eff| linearly: these values are extrapolated and
#    flagged.
# --------------------------------------------------------------------------- #

BEND_NEFF_CSV = (r"D:\DATA\ETL_PIC\simulation\rsoft_lib\StraightWaveguide_simulatedBend_neff_table"
                 r"\StraightWaveguide_simulatedBend_neff.csv")


def build_bend_neff_table(radii=None, wavs=None, mode_dir=BEND_MODE_DIR, root=BEND_MODE_ROOT, csv_path=None):
    ''' n_eff table of the TE bend mode from the FemSIM bend scan.

    For each (radius, wavelength) it finds the fundamental TE mode (te_mode_index) and reads Re n_eff (column 1) and
    Im n_eff (column 2) of its row in the .nef file. Missing or unreadable runs are skipped, with a warning.

    Parameters
    ----------
    radii : list of float or None
        Bend radii, in um (None: every radius found in mode_dir)
    wavs : list of float or None
        Wavelengths, in um (None: every wavelength found in mode_dir)
    mode_dir : str
        Directory of the FemSIM bend scan
    root : str
        File-name root of the scan
    csv_path : str or None
        Also save the table to this CSV

    Returns
    -------
    table : pandas.DataFrame
        Columns radius, wavelength, neff_real, neff_imag, loss_dB_per_cm

    Raises
    ------
    FileNotFoundError
        radii or wavs is None and there are no .nef files of the scan in mode_dir
    '''
    import pandas as pd

    pattern = re.compile(rf"^{re.escape(root)}_Wav(\d+p\d+)_Radius(\d+p\d+)\.nef$", re.IGNORECASE)
    if radii is None or wavs is None:
        found = [(parse_param(h.group(1)), parse_param(h.group(2))) for h in map(pattern.match, os.listdir(mode_dir)) if h]
        if not found:
            raise FileNotFoundError(f"No {root}_Wav*_Radius*.nef files in {mode_dir}")
        wavs = sorted({w for w, _ in found}) if wavs is None else wavs
        radii = sorted({r for _, r in found}) if radii is None else radii
    rows, skipped = [], 0
    for R in radii:
        for wav in wavs:
            try:
                k = te_mode_index(R, wav, mode_dir, root)
                nef = np.atleast_2d(np.genfromtxt(bend_stem(R, wav, mode_dir, root) + ".nef"))
                re_, im = float(nef[k, 1]), (float(nef[k, 2]) if nef.shape[1] > 2 else 0.0)
            except (FileNotFoundError, OSError, IndexError, ValueError):
                skipped += 1
                continue
            rows.append(dict(radius=float(R), wavelength=float(wav), neff_real=re_, neff_imag=im,
                             loss_dB_per_cm=float(loss_dB_per_cm_from_neff_imag(im, wav))))
    if skipped:
        print(f"Warning: {skipped} (radius, wavelength) combinations were skipped (missing or unreadable files).")
    df = pd.DataFrame(rows)
    if csv_path:
        df.to_csv(csv_path, index=False)
    return df


@lru_cache(maxsize=4)
def load_bend_neff_table(csv_path=BEND_NEFF_CSV, mode_dir=BEND_MODE_DIR, root=BEND_MODE_ROOT):
    ''' Bend n_eff table: its CSV if it exists, otherwise built from the scan.

    Building it reads the mode fields to find the TE mode at every point, which takes a while; save it once with
    build_bend_neff_table(csv_path=...) to avoid that. Cached; call load_bend_neff_table.cache_clear() after
    regenerating it.

    Parameters
    ----------
    csv_path : str
        CSV written by build_bend_neff_table
    mode_dir : str
        Directory of the FemSIM bend scan (used if the CSV does not exist)
    root : str
        File-name root of the scan

    Returns
    -------
    table : pandas.DataFrame
        Columns radius, wavelength, neff_real, neff_imag, loss_dB_per_cm
    '''
    import pandas as pd
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    print(f"{csv_path} not found: building the bend n_eff table from the .nef files in {mode_dir}")
    return build_bend_neff_table(mode_dir=mode_dir, root=root)


class BendModel:
    ''' Complex n_eff of the TE bend mode at any radius and wavelength, from the bend n_eff table.

    n_eff(R, wav) = n_straight(wav, table_width) + shift(R, wav) + i |Im n_eff|. The shift is interpolated as
    shift * R^2, which varies slowly with R, and the loss as ln|Im n_eff|, since loss falls roughly exponentially with R.
    Wavelengths are interpolated first (PCHIP), then radii. Above the largest tabulated radius the shift is continued as
    1/R^2 and ln|Im n_eff| linearly; below the smallest, the values at the smallest radius are used. Both are flagged.

    n_eff is the value the FemSIM bend mode reports; the phase along the guide's center line is then taken as
    2 pi / wav * n_eff * (arc length), which assumes that n_eff refers to the guide's center (not checked).

    Parameters
    ----------
    table : pandas.DataFrame
        The table of build_bend_neff_table or load_bend_neff_table
    straight : modes.StraightModel or None
        n_eff of the straight guides (None: the default mode library)
    table_width : float
        Width of the guide the bend scan was computed for, in um

    Attributes
    ----------
    radii : ndarray
        Tabulated radii, in um, sorted
    wavelengths : ndarray
        Tabulated wavelengths, in um, sorted
    '''

    def __init__(self, table, straight=None, table_width=3.4):
        self.table_width = table_width
        self.straight = straight or straight_model()
        self.rows = {}
        for R, sub in table.groupby("radius"):
            sub = sub.sort_values("wavelength")
            wv = sub.wavelength.to_numpy(float)
            ns = self.straight.neff(wv, table_width)[0].real
            shift = (sub.neff_real.to_numpy(float) - ns) * float(R) ** 2
            ln_im = np.log(np.maximum(np.abs(sub.neff_imag.to_numpy(float)), 1e-30))
            self.rows[float(R)] = (wv, shift, ln_im)
        self.radii = np.array(sorted(self.rows))
        self.wavelengths = np.array(sorted({w for wv, _, _ in self.rows.values() for w in wv}))
        self._grid_key, self._grid_val = None, None

    def _grid(self, lams):
        ''' Shift * R^2 and ln|Im n_eff| of every tabulated radius at the given wavelengths.

        Kept for the most recent lams only, so a sweep over many radii at the same wavelengths interpolates the wavelengths
        once.

        Parameters
        ----------
        lams : ndarray
            Wavelengths, in um, sorted and unique

        Returns
        -------
        q : ndarray
            Shift * R^2 at each (radius, wavelength), shape (n_radii, len(lams)); NaN where a radius's own table does not
            cover the wavelength
        lm : ndarray
            ln|Im n_eff| at each (radius, wavelength), same shape
        '''
        key = lams.tobytes()
        if self._grid_key != key:
            q, lm = np.empty((len(self.radii), len(lams))), np.empty((len(self.radii), len(lams)))
            for k, R in enumerate(self.radii):
                wv, shift, ln_im = self.rows[R]
                q[k], lm[k] = interp_pchip(wv, shift, lams), interp_pchip(wv, ln_im, lams)
            self._grid_key, self._grid_val = key, (q, lm)
        return self._grid_val

    def neff(self, radius, wav):
        ''' Complex n_eff at the given radii and wavelengths.

        Vectorized over the wavelengths.

        Parameters
        ----------
        radius : float or ndarray
            Bend radius, in um; broadcast with wav
        wav : float or ndarray
            Wavelength, in um

        Returns
        -------
        neff : ndarray of complex
            Complex n_eff, Im part positive (the loss)
        status : ndarray of int
            0 inside the table, 1 for a radius above the largest tabulated one (extrapolated), -1 for one below the
            smallest (the value at the smallest radius is used)

        Raises
        ------
        ValueError
            A wavelength outside the table, or not covered at every tabulated radius
        '''
        from scipy.interpolate import PchipInterpolator
        radius, wav = np.broadcast_arrays(np.asarray(radius, float), np.asarray(wav, float))
        flat_w, flat_r = wav.ravel(), radius.ravel()
        out = np.empty(flat_w.shape, complex)
        status = np.zeros(flat_w.shape, int)
        lams, inverse = np.unique(flat_w, return_inverse=True)
        q, lm = self._grid(lams)
        full = ~np.isnan(q).any(axis=0)
        if not full.any():
            raise ValueError(f"Wavelengths {lams[0]:g}-{lams[-1]:g} um are outside the bend table ({self.wavelengths[0]:g}-{self.wavelengths[-1]:g} um)")
        if not full.all():
            raise ValueError(f"Wavelength {lams[~full][0]:g} um is not covered by the bend table at every radius "
                             f"({self.wavelengths[0]:g}-{self.wavelengths[-1]:g} um)")
        n_straight = self.straight.neff(lams, self.table_width)[0].real
        rs = self.radii
        below, above = flat_r < rs[0] * (1 - 1e-9), flat_r > rs[-1] * (1 + 1e-9)
        rc = np.clip(flat_r, rs[0], rs[-1])
        ur, ir = np.unique(rc, return_inverse=True)
        if len(rs) == 1:
            qv, lv = q[0][inverse], lm[0][inverse]
        else:
            qv = PchipInterpolator(rs, q, axis=0)(ur)[ir, inverse]
            lv = PchipInterpolator(rs, lm, axis=0)(ur)[ir, inverse]
            slope = np.minimum((lm[-1] - lm[-2]) / (rs[-1] - rs[-2]), 0.0)         # per wavelength, for radii above the table
            lv = np.where(above, lm[-1][inverse] + slope[inverse] * (flat_r - rs[-1]), lv)
        shift = qv / np.where(above, flat_r, rc) ** 2
        out = n_straight[inverse] + shift + 1j * np.exp(lv)
        status = np.where(above, 1, np.where(below, -1, 0))
        return out.reshape(wav.shape), status.reshape(wav.shape)


@lru_cache(maxsize=4)
def bend_model(csv_path=BEND_NEFF_CSV, mode_dir=BEND_MODE_DIR, root=BEND_MODE_ROOT, straight_dir=MODE_LIB_DIR, table_width=3.4):
    ''' BendModel of the bend scan, built once.

    Cached; call bend_model.cache_clear() after regenerating the tables.

    Parameters
    ----------
    csv_path : str
        Bend n_eff table CSV (see load_bend_neff_table)
    mode_dir : str
        Directory of the FemSIM bend scan
    root : str
        File-name root of the scan
    straight_dir : str
        Directory of the straight-waveguide mode library
    table_width : float
        Width of the guide the bend scan was computed for, in um

    Returns
    -------
    model : BendModel
        The interpolating model
    '''
    return BendModel(load_bend_neff_table(csv_path, mode_dir, root), straight_model(straight_dir), table_width)


def bend_neff(radius, wav, csv_path=BEND_NEFF_CSV, mode_dir=BEND_MODE_DIR, root=BEND_MODE_ROOT, straight_dir=MODE_LIB_DIR,
              table_width=3.4, return_status=False):
    ''' Complex n_eff of the TE bend mode at a radius and wavelength.

    Interpolated in the FemSIM bend scan (see BendModel); Im n_eff is the loss.

    Parameters
    ----------
    radius : float or ndarray
        Bend radius, in um; broadcast with wav
    wav : float or ndarray
        Wavelength, in um
    csv_path : str
        Bend n_eff table CSV (see load_bend_neff_table)
    mode_dir : str
        Directory of the FemSIM bend scan
    root : str
        File-name root of the scan
    straight_dir : str
        Directory of the straight-waveguide mode library
    table_width : float
        Width of the guide the bend scan was computed for, in um
    return_status : bool
        Also return where each value lies relative to the table

    Returns
    -------
    neff : complex or ndarray of complex
        Complex n_eff
    status : int or ndarray of int
        Only with return_status=True: 0 inside the table, 1 radius above it (extrapolated), -1 below it
    '''
    n, status = bend_model(csv_path, mode_dir, root, straight_dir, table_width).neff(radius, wav)
    return (n[()], status[()]) if return_status else n[()]