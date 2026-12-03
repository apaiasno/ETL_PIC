''' Straight-waveguide mode library: mode files and n_eff of the Ex-dominant mode, by wavelength and width.

The library is a folder (MODE_LIB_DIR) of FemSIM results, one set per wavelength and width:

    StraightWaveguide_Wav1p550_Width3p400.nef       n_eff of each mode: index, Re n_eff[, Im n_eff]
    StraightWaveguide_Wav1p550_Width3p400_ex.m00    Ex field of mode 0 (.m01, ...; _ey for Ey)

The Ex-dominant mode is the one used for launching and as the monitor reference (mode_field, ex_mode_index).

Contents
--------
Mode files
    mode_field, ex_mode_index, classify_modes
n_eff
    straight_neff (interpolated in wavelength and width), StraightModel, straight_model
'''
import os
import re
from functools import lru_cache

import numpy as np

from .utils import interp_pchip, param_str, parse_param

# Directory of StraightWaveguide_Wav{wav}_Width{width}.nef / _ex.m00 / _ex.m01 files.
MODE_LIB_DIR = r"D:\DATA\ETL_PIC\simulation\rsoft_lib\StraightWaveguide_neff_table"


def ex_mode_index(width, height=3.4):
    ''' Index of the Ex-dominant mode of a width x height guide.

    The fundamental mode is polarized along the longer cross-section dimension, so for width < height the Ex-dominant
    mode is the second (.m01); otherwise it is the fundamental (.m00). At width == height the two polarizations are
    degenerate, so the result is not meaningful there.

    Parameters
    ----------
    width : float
        Guide width, in um
    height : float
        Guide height, in um

    Returns
    -------
    index : int
        0 or 1
    '''
    return 1 if round(width, 3) < height else 0


def mode_field(wav, width, mode_dir=MODE_LIB_DIR, height=3.4):
    ''' Mode file and n_eff of the Ex-dominant mode (the one used for launching).

    Parameters
    ----------
    wav : float
        Wavelength, in um
    width : float
        Guide width, in um
    mode_dir : str
        Folder of the mode library
    height : float
        Guide height, in um (sets which mode is Ex-dominant)

    Returns
    -------
    mode_filename : str
        Mode field file, for a launch field or a monitor reference
    neff : float
        Its effective index
    '''
    idx = ex_mode_index(width, height)
    stem = os.path.join(mode_dir, f"StraightWaveguide_Wav{param_str(wav)}_Width{param_str(width)}")
    nef = np.atleast_2d(np.genfromtxt(stem + ".nef"))     # one row per mode: [index, neff]
    return f"{stem}_ex.m0{idx}", float(nef[idx, 1])


def _lobes(profile, threshold):
    ''' Number of lobes in a 1D field profile.

    A lobe is a sign-alternating region above threshold x the peak.

    Parameters
    ----------
    profile : ndarray
        Signed field along a line
    threshold : float
        Fraction of the peak below which the field is ignored

    Returns
    -------
    lobes : int
        Number of lobes
    '''
    p = profile[np.abs(profile) > threshold * np.abs(profile).max()]
    sign = np.sign(p)
    return 1 + int((sign[1:] != sign[:-1]).sum())


def classify_modes(stem, threshold=0.05):
    ''' Polarization, lobe counts and symmetry of every mode FemSIM computed for one guide.

    Reads <stem>.nef and <stem>_ex.mNN / <stem>_ey.mNN for each mode NN. A mode with x_lobes = 3 and y_lobes = 1 is the
    second laterally even mode (even modes have an odd number of lobes).

    Parameters
    ----------
    stem : str
        Path of the files without the extension, e.g. <mode_dir>/StraightWaveguide_Wav1p550_Width3p400
    threshold : float
        Lobes smaller than threshold x the peak are ignored

    Returns
    -------
    modes : pandas.DataFrame
        One row per mode: number (the NN of the file name; modes ordered by n_eff), neff (Re), pol ("Ex" or "Ey" if
        one component's peak is over 3 times the other's, else "mixed"), x_lobes and y_lobes (lobes of the dominant
        component along x and y, through the field maximum), parity_x and parity_y (+1 even, -1 odd under x -> -x and
        y -> -y; NaN if the grid is not symmetric)
    '''
    import pandas as pd
    from .fields import read_mode

    nef = np.atleast_2d(np.genfromtxt(stem + ".nef"))
    rows = []
    for k in range(len(nef)):
        ex = read_mode(f"{stem}_ex.m{k:02d}")
        ey = read_mode(f"{stem}_ey.m{k:02d}")
        ratio = ex.peak_amp() / ey.peak_amp()
        pol = "Ex" if ratio > 3 else "Ey" if ratio < 1 / 3 else "mixed"
        f = (ey if pol == "Ey" else ex).signed_field()          # shape (ny, nx)
        iy, ix = np.unravel_index(np.abs(f).argmax(), f.shape)
        norm = (f ** 2).sum()
        sym_x = np.allclose(ex.x, -ex.x[::-1], atol=1e-6)
        sym_y = np.allclose(ex.y, -ex.y[::-1], atol=1e-6)
        rows.append(dict(
            number=k, neff=float(nef[k, 1]), pol=pol,
            x_lobes=_lobes(f[iy, :], threshold), y_lobes=_lobes(f[:, ix], threshold),
            parity_x=float((f * f[:, ::-1]).sum() / norm) if sym_x else np.nan,
            parity_y=float((f * f[::-1, :]).sum() / norm) if sym_y else np.nan,
        ))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# n_eff of straight guides as a function of wavelength and width
# --------------------------------------------------------------------------- #

_STRAIGHT_NEF = re.compile(r"^StraightWaveguide_Wav(\d+p\d+)_Width(\d+p\d+)\.nef$", re.IGNORECASE)


class StraightModel:
    ''' n_eff of the Ex-dominant mode of the straight guides in a mode library, interpolated in wavelength and width.

    Reads every StraightWaveguide_Wav<wav>_Width<width>.nef in mode_dir (the row of the Ex-dominant mode, as in
    mode_field; Im n_eff from a third column, 0 if there is none). The wavelength is interpolated first (PCHIP, per
    width), then the width (PCHIP). Nothing is extrapolated: a wavelength or width outside the table raises ValueError,
    or with clamp=True a width outside it uses the nearest one.

    Parameters
    ----------
    mode_dir : str
        Folder of the mode library
    height : float
        Guide height, in um (sets which mode is Ex-dominant)

    Attributes
    ----------
    widths : ndarray
        Tabulated widths, in um, sorted
    wavelengths : ndarray
        Tabulated wavelengths, in um, sorted
    data : dict
        {width: (wavelengths, Re n_eff, Im n_eff)}

    Raises
    ------
    FileNotFoundError
        No .nef files of the library in mode_dir
    '''

    def __init__(self, mode_dir=MODE_LIB_DIR, height=3.4):
        self.mode_dir, self.height = mode_dir, height
        found = {}
        for name in os.listdir(mode_dir):
            hit = _STRAIGHT_NEF.match(name)
            if not hit:
                continue
            wav, width = parse_param(hit.group(1)), parse_param(hit.group(2))
            nef = np.atleast_2d(np.genfromtxt(os.path.join(mode_dir, name)))
            row = ex_mode_index(width, height)
            if row >= len(nef):
                continue
            im = float(nef[row, 2]) if nef.shape[1] > 2 else 0.0
            found.setdefault(width, []).append((wav, float(nef[row, 1]), im))
        if not found:
            raise FileNotFoundError(f"No StraightWaveguide_Wav*_Width*.nef files in {mode_dir}")
        self.data = {}
        for width, rows in sorted(found.items()):
            a = np.array(sorted(rows))
            self.data[width] = (a[:, 0], a[:, 1], a[:, 2])
        self.widths = np.array(list(self.data))
        self.wavelengths = np.array(sorted({w for wv, _, _ in self.data.values() for w in wv}))
        self._cache = {}
        self._grid_key, self._grid_val = None, None

    def _along_width(self, wav):
        ''' Widths whose table covers a wavelength, with their n_eff there.

        Used for wavelengths that not every width covers. Cached per wavelength.

        Parameters
        ----------
        wav : float
            Wavelength, in um

        Returns
        -------
        widths : ndarray
            The widths covering wav, in um
        neff_real, neff_imag : ndarray
            Re and Im n_eff at wav for those widths
        '''
        key = round(float(wav), 9)
        if key not in self._cache:
            ws, re_, im_ = [], [], []
            for width, (wv, r, i) in self.data.items():
                a = interp_pchip(wv, r, [wav])[0]
                if np.isfinite(a):
                    ws.append(width)
                    re_.append(a)
                    im_.append(interp_pchip(wv, i, [wav])[0])
            self._cache[key] = (np.array(ws), np.array(re_), np.array(im_))
        return self._cache[key]

    def _grid(self, lams):
        ''' Re and Im n_eff of every tabulated width at the given wavelengths.

        Kept for the most recent lams only, so many widths at the same wavelengths interpolate the wavelengths once.

        Parameters
        ----------
        lams : ndarray
            Wavelengths, in um, sorted and unique

        Returns
        -------
        neff_real, neff_imag : ndarray
            Shape (n_widths, len(lams)); NaN where a width's own table does not cover the wavelength
        '''
        key = lams.tobytes()
        if self._grid_key != key:
            re_, im_ = np.empty((len(self.widths), len(lams))), np.empty((len(self.widths), len(lams)))
            for k, width in enumerate(self.widths):
                wv, r, i = self.data[width]
                re_[k], im_[k] = interp_pchip(wv, r, lams), interp_pchip(wv, i, lams)
            self._grid_key, self._grid_val = key, (re_, im_)
        return self._grid_val

    def neff(self, wav, width, clamp=False):
        ''' Complex n_eff at the given wavelengths and widths.

        The wavelength is interpolated for all wavelengths at once, then the width.

        Parameters
        ----------
        wav : float or ndarray
            Wavelength, in um; broadcast with width
        width : float or ndarray
            Guide width, in um
        clamp : bool
            Use the nearest tabulated width for a width outside the table instead of raising

        Returns
        -------
        neff : ndarray of complex
            Re from the table, Im the table's Im n_eff (0 if it has none)
        clamped : ndarray of bool
            True where the width was outside the table and the nearest was used

        Raises
        ------
        ValueError
            A wavelength outside the table, or a width outside it with clamp=False
        '''
        from scipy.interpolate import PchipInterpolator
        wav, width = np.broadcast_arrays(np.asarray(wav, float), np.asarray(width, float))
        flat_w, flat_x = wav.ravel(), width.ravel()
        out = np.empty(flat_w.shape, complex)
        clamped = np.zeros(flat_w.shape, bool)
        lams, inverse = np.unique(flat_w, return_inverse=True)
        re_, im_ = self._grid(lams)
        full = ~np.isnan(re_).any(axis=0)                                           # wavelengths covered by every width's table
        sel = full[inverse]
        if sel.any():
            ws = self.widths
            xs = flat_x[sel]
            bad = (xs < ws[0] - 1e-9) | (xs > ws[-1] + 1e-9)
            if bad.any() and not clamp:
                raise ValueError(f"Width {xs[bad][0]:g} um is outside the straight-guide table ({ws[0]:g}-{ws[-1]:g} um) in {self.mode_dir}; "
                                 f"clamp=True uses the nearest width")
            xc = np.clip(xs, ws[0], ws[-1])
            cols = (np.cumsum(full) - 1)[inverse[sel]]
            if len(ws) == 1:
                out[sel] = re_[0, full][cols] + 1j * im_[0, full][cols]
            else:
                uw, iw = np.unique(xc, return_inverse=True)
                out[sel] = (PchipInterpolator(ws, re_[:, full], axis=0)(uw)[iw, cols]
                            + 1j * PchipInterpolator(ws, im_[:, full], axis=0)(uw)[iw, cols])
            clamped[sel] = bad
        for lam in lams[~full]:                                                     # wavelengths some widths do not cover: per wavelength
            ws, r, i = self._along_width(lam)
            if len(ws) == 0:
                raise ValueError(f"Wavelength {lam:g} um is outside the straight-guide table "
                                 f"({self.wavelengths[0]:g}-{self.wavelengths[-1]:g} um) in {self.mode_dir}")
            sel = flat_w == lam
            wq = flat_x[sel]
            bad = (wq < ws[0] - 1e-9) | (wq > ws[-1] + 1e-9)
            if bad.any() and not clamp:
                raise ValueError(f"Width {wq[bad][0]:g} um is outside the straight-guide table ({ws[0]:g}-{ws[-1]:g} um) in {self.mode_dir}; "
                                 f"clamp=True uses the nearest width")
            wc = np.clip(wq, ws[0], ws[-1])
            out[sel] = interp_pchip(ws, r, wc) + 1j * interp_pchip(ws, i, wc)
            clamped[sel] = bad
        return out.reshape(wav.shape), clamped.reshape(wav.shape)


@lru_cache(maxsize=4)
def straight_model(mode_dir=MODE_LIB_DIR, height=3.4):
    ''' StraightModel of a mode library, read once per folder.

    Cached; call straight_model.cache_clear() after adding files.

    Parameters
    ----------
    mode_dir : str
        Folder of the mode library
    height : float
        Guide height, in um

    Returns
    -------
    model : StraightModel
        The interpolating model
    '''
    return StraightModel(mode_dir, height)


def straight_neff(wav, width, mode_dir=MODE_LIB_DIR, height=3.4, clamp=False):
    ''' Complex n_eff of the Ex-dominant mode of a straight guide, interpolated in the mode library.

    Parameters
    ----------
    wav : float or ndarray
        Wavelength, in um; broadcast with width
    width : float or ndarray
        Guide width, in um
    mode_dir : str
        Folder of the mode library
    height : float
        Guide height, in um
    clamp : bool
        Use the nearest tabulated width for a width outside the table instead of raising

    Returns
    -------
    neff : complex or ndarray of complex
        Complex n_eff (see StraightModel)

    Raises
    ------
    ValueError
        A wavelength outside the table, or a width outside it with clamp=False
    '''
    return straight_model(mode_dir, height).neff(wav, width, clamp)[0][()]