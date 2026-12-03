''' Transverse field data: reading, combining and writing RSoft OUTPUT_AMP_PHASE_3D files (.fld, .m00/.m01).

Conventions
-----------
FieldData.x is the first axis in the file header (one value per data row), FieldData.y the second. amp and phase have
shape (ny, nx), so plt.pcolormesh(field.x, field.y, field.amp) works with no transpose. Phase is in degrees
throughout.

.fld layout (reverse-engineered from exported files, not an official spec):

    /rn/ls1
    /r
    /rq
    <n1> <min1> <max1> <extra...> OUTPUT_AMP_PHASE_3D Wavelength=<wl>
    <n2> <min2> <max2>
    0 <v2_0> <v2_1> ... <v2_{n2-1}>
    <v1_0> <amp_00> <phase_00> <amp_01> <phase_01> ...
    ...

.m00/.m01 mode-file layout (no coordinate rows; coordinates are evenly spaced):

    /rn,a,b/nx0/ls1
    /r,qa,qb
    <n1> <min1> <max1> <extra...> OUTPUT_AMP_PHASE_3D <neff> 0 Wavelength=<wl>
    <n2> <min2> <max2>
    <amp_00> <phase_00> <amp_01> <phase_01> ...   (one row per value of axis 1)

Contents
--------
FieldData
    A field on a grid: complex_field, signed_field, peak_amp, edge_amp_max; a + b adds two fields coherently
Reading
    read_fld, read_mode
Combining
    add_fields, regrid
Writing
    write_fld
Checks
    edge_to_peak_ratio
'''
from __future__ import annotations

import re
from dataclasses import dataclass, field as dc_field
from typing import List, Optional

import numpy as np


@dataclass
class FieldData:
    ''' A transverse field on a rectangular grid, as read from an RSoft field or mode file.

    Adding two FieldData (a + b, or sum([a, b, c])) adds them coherently on the grid of the first (see add_fields).

    Attributes
    ----------
    x : ndarray
        Coordinates of the first header axis (nx,), in um
    y : ndarray
        Coordinates of the second header axis (ny,), in um
    amp : ndarray
        Amplitude, shape (ny, nx)
    phase : ndarray
        Phase, shape (ny, nx), in degrees
    wavelength : float or None
        Wavelength from the header, in um
    y_extra_tokens : list of str
        Numeric header tokens between max1 and the keyword (kept for writing the file back)
    preamble : list of str
        The first header lines of the file
    keyword : str
        Output-type keyword of the header (OUTPUT_AMP_PHASE_3D)
    '''
    x: np.ndarray                   # (nx,)
    y: np.ndarray                   # (ny,)
    amp: np.ndarray                 # (ny, nx)
    phase: np.ndarray               # (ny, nx), degrees
    wavelength: Optional[float] = None
    y_extra_tokens: List[str] = dc_field(default_factory=list)  # tokens between max1 and the keyword
    preamble: List[str] = dc_field(default_factory=lambda: ["/rn/ls1", "/r", "/rq"])
    keyword: str = "OUTPUT_AMP_PHASE_3D"

    @property
    def nx(self) -> int:
        ''' Number of points along x.

        Returns
        -------
        nx : int
            len(x)
        '''
        return self.x.size

    @property
    def ny(self) -> int:
        ''' Number of points along y.

        Returns
        -------
        ny : int
            len(y)
        '''
        return self.y.size

    def complex_field(self) -> np.ndarray:
        ''' Complex field E = amp * exp(i * phase).

        Returns
        -------
        E : ndarray of complex
            Shape (ny, nx)
        '''
        return self.amp * np.exp(1j * np.deg2rad(self.phase))

    def signed_field(self) -> np.ndarray:
        ''' Real part of the complex field, amp * cos(phase).

        Useful for plotting a mode with its sign, and for the overlaps of bend_modes.

        Returns
        -------
        E_real : ndarray
            Shape (ny, nx)
        '''
        return self.amp * np.cos(np.deg2rad(self.phase))

    def peak_amp(self) -> float:
        ''' Largest amplitude on the grid.

        Returns
        -------
        peak : float
            max(amp)
        '''
        return float(np.max(self.amp))

    def edge_amp_max(self) -> float:
        ''' Largest amplitude anywhere on the outer boundary of the grid.

        Returns
        -------
        edge : float
            max(amp) over the first and last rows and columns
        '''
        edge = np.concatenate([self.amp[0, :], self.amp[-1, :], self.amp[:, 0], self.amp[:, -1]])
        return float(np.max(edge))

    def __add__(self, other):
        ''' Coherent sum of two fields, on the grid of this one (see add_fields).

        Parameters
        ----------
        other : FieldData
            Field to add

        Returns
        -------
        total : FieldData
            The complex sum
        '''
        if not isinstance(other, FieldData):
            return NotImplemented
        return add_fields(self, other)

    def __radd__(self, other):
        # lets sum([f1, f2, f3]) work (sum starts from 0 + f1)
        ''' Right-hand addition, so that sum([f1, f2, f3]) works (sum starts from 0 + f1).

        Parameters
        ----------
        other : FieldData or 0
            Field to add, or the 0 that sum() starts from

        Returns
        -------
        total : FieldData
            The complex sum (self if other is 0)
        '''
        if other == 0:
            return self
        if not isinstance(other, FieldData):
            return NotImplemented
        return add_fields(other, self)


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #

_WAVELENGTH_RE = re.compile(r"Wavelength\s*=\s*([-+0-9.eE]+)")


def _parse_header_line4(line: str):
    ''' Parse the axis-1 header line of a field file, e.g. '933 -20 70 19 OUTPUT_AMP_PHASE_3D Wavelength=1.55'.

    Numeric tokens after max1 are kept as extra tokens; the first non-numeric token is the keyword.

    Parameters
    ----------
    line : str
        The fourth line of a .fld file (third of a mode file)

    Returns
    -------
    n1 : int
        Number of points along axis 1
    min1, max1 : float
        Range of axis 1, in um
    extra_tokens : list of str
        Numeric tokens between max1 and the keyword
    keyword : str or None
        Output-type keyword
    wavelength : float or None
        Wavelength, in um
    '''
    tokens = line.split()
    n1, min1, max1 = int(float(tokens[0])), float(tokens[1]), float(tokens[2])

    extra_tokens, keyword = [], None
    idx = 3
    while idx < len(tokens):
        tok = tokens[idx]
        idx += 1
        try:
            float(tok)
            extra_tokens.append(tok)
        except ValueError:
            keyword = tok
            break

    m = _WAVELENGTH_RE.search(" ".join(tokens[idx:]))
    wavelength = float(m.group(1)) if m else None
    return n1, min1, max1, extra_tokens, keyword, wavelength


def read_fld(path: str) -> FieldData:
    ''' Read an OUTPUT_AMP_PHASE_3D .fld file (with coordinate rows).

    Parameters
    ----------
    path : str
        The .fld file

    Returns
    -------
    field : FieldData
        The field, with x from the data rows and y from the coordinate row

    Raises
    ------
    ValueError
        The numbers of coordinates or data rows, or the data shape, do not match the header
    '''
    with open(path, "r") as f:
        content = [ln.rstrip("\n") for ln in f if ln.strip()]

    preamble = content[0:3]
    n1, min1, max1, extra, keyword, wavelength = _parse_header_line4(content[3])
    n2 = int(float(content[4].split()[0]))

    # first token on the coordinate row is a placeholder 0
    col_coords = np.array(content[5].split(), dtype=float)[1:1 + n2]
    if col_coords.size != n2:
        raise ValueError(f"{path}: expected {n2} column coordinates, found {col_coords.size}.")

    data_lines = content[6:6 + n1]
    if len(data_lines) != n1:
        raise ValueError(f"{path}: expected {n1} data rows, found {len(data_lines)}.")
    data = np.loadtxt(data_lines, ndmin=2)
    if data.shape != (n1, 1 + 2 * n2):
        raise ValueError(f"{path}: data shape {data.shape}, expected {(n1, 1 + 2 * n2)}.")

    return FieldData(
        x=data[:, 0],
        y=col_coords,
        amp=data[:, 1::2].T,
        phase=data[:, 2::2].T,
        wavelength=wavelength,
        y_extra_tokens=extra,
        preamble=preamble,
        keyword=keyword or "OUTPUT_AMP_PHASE_3D",
    )


def read_mode(path: str) -> FieldData:
    ''' Read an RSoft mode file (.m00, .m01, ...), which has no coordinate rows.

    Coordinates are rebuilt as evenly spaced points from the header ranges. The first header axis is taken as x and the
    second as y, as in read_fld; if a plot of an asymmetric mode looks rotated by 90 degrees, that assumption is the thing
    to check.

    Parameters
    ----------
    path : str
        The mode file

    Returns
    -------
    field : FieldData
        The mode field

    Raises
    ------
    ValueError
        The data shape does not match the header
    '''
    with open(path, "r") as f:
        f.readline()
        f.readline()
        n1, min1, max1, extra, keyword, wavelength = _parse_header_line4(f.readline())
        axis2 = f.readline().split()
    n2, min2, max2 = int(float(axis2[0])), float(axis2[1]), float(axis2[2])

    data = np.loadtxt(path, skiprows=4, ndmin=2)
    if data.shape != (n1, 2 * n2):
        raise ValueError(f"{path}: data shape {data.shape}, expected {(n1, 2 * n2)}.")

    return FieldData(
        x=np.linspace(min1, max1, n1),
        y=np.linspace(min2, max2, n2),
        amp=data[:, 0::2].T,
        phase=data[:, 1::2].T,
        wavelength=wavelength,
        y_extra_tokens=extra,
        keyword=keyword or "OUTPUT_AMP_PHASE_3D",
    )


# --------------------------------------------------------------------------- #
# Combining
# --------------------------------------------------------------------------- #

def add_fields(*fields: FieldData, grid: Optional[FieldData] = None) -> FieldData:
    ''' Coherently add two or more fields (complex sum).

    Fields on the target grid are summed directly; any other is linearly interpolated onto it (real and imaginary parts
    separately, zero outside its own extent). Metadata is copied from the target.

    Parameters
    ----------
    *fields : FieldData
        Two or more fields
    grid : FieldData or None
        Field whose grid the sum is computed on (None: the first field's)

    Returns
    -------
    total : FieldData
        The complex sum, as amplitude and phase (degrees)

    Raises
    ------
    ValueError
        Fewer than two fields
    '''
    if len(fields) < 2:
        raise ValueError("Provide at least two fields to add.")

    target = grid if grid is not None else fields[0]
    tx, ty = target.x, target.y
    total = np.zeros((ty.size, tx.size), dtype=complex)

    for fd in fields:
        same_grid = (fd.x.shape == tx.shape and np.allclose(fd.x, tx)
                     and fd.y.shape == ty.shape and np.allclose(fd.y, ty))
        total += fd.complex_field() if same_grid else _interp_complex(fd, tx, ty)

    return FieldData(
        x=tx.copy(), y=ty.copy(),
        amp=np.abs(total), phase=np.rad2deg(np.angle(total)),
        wavelength=target.wavelength,
        y_extra_tokens=list(target.y_extra_tokens),
        preamble=list(target.preamble),
        keyword=target.keyword,
    )


def _interp_complex(fd: FieldData, tx: np.ndarray, ty: np.ndarray) -> np.ndarray:
    ''' Linearly interpolate a field's complex values onto another grid.

    Real and imaginary parts are interpolated separately, zero outside the field's extent.

    Parameters
    ----------
    fd : FieldData
        The field
    tx, ty : ndarray
        Coordinates of the target grid, in um

    Returns
    -------
    E : ndarray of complex
        The field on the target grid, shape (len(ty), len(tx))
    '''
    from scipy.interpolate import RegularGridInterpolator

    cf = fd.complex_field()
    interp_re = RegularGridInterpolator((fd.y, fd.x), cf.real, bounds_error=False, fill_value=0.0)
    interp_im = RegularGridInterpolator((fd.y, fd.x), cf.imag, bounds_error=False, fill_value=0.0)

    TY, TX = np.meshgrid(ty, tx, indexing="ij")
    pts = np.stack([TY.ravel(), TX.ravel()], axis=-1)
    return (interp_re(pts) + 1j * interp_im(pts)).reshape(ty.size, tx.size)


def regrid(f: FieldData, like: FieldData) -> FieldData:
    ''' Resample a field onto the grid of another.

    Linear interpolation of the complex field, zero outside f's extent; f itself if the grids are the same.

    Parameters
    ----------
    f : FieldData
        Field to resample
    like : FieldData
        Field whose grid is used

    Returns
    -------
    field : FieldData
        f on the grid of like, with f's metadata
    '''
    if (f.x.shape == like.x.shape and np.allclose(f.x, like.x)
            and f.y.shape == like.y.shape and np.allclose(f.y, like.y)):
        return f
    cf = _interp_complex(f, like.x, like.y)
    return FieldData(
        x=like.x.copy(), y=like.y.copy(),
        amp=np.abs(cf), phase=np.rad2deg(np.angle(cf)),
        wavelength=f.wavelength, y_extra_tokens=list(f.y_extra_tokens),
        preamble=list(f.preamble), keyword=f.keyword,
    )


# --------------------------------------------------------------------------- #
# Writing
# --------------------------------------------------------------------------- #

def write_fld(path: str, field: FieldData) -> None:
    ''' Write a field as an OUTPUT_AMP_PHASE_3D .fld file (the inverse of read_fld).

    Parameters
    ----------
    path : str
        File to write
    field : FieldData
        The field
    '''
    nx, ny = field.nx, field.ny
    amp_raw, phase_raw = field.amp.T, field.phase.T      # (nx, ny): row-major file layout

    lines = list(field.preamble)

    wl = f" Wavelength={field.wavelength}" if field.wavelength is not None else ""
    extra = f" {' '.join(field.y_extra_tokens)}" if field.y_extra_tokens else ""
    lines.append(f"{nx} {field.x.min():g} {field.x.max():g}{extra} {field.keyword}{wl}")
    lines.append(f"{ny} {field.y.min():g} {field.y.max():g}")
    lines.append("0 " + " ".join(f"{v:.10g}" for v in field.y))

    for i in range(nx):
        row = [f"{field.x[i]:.10g}"]
        for j in range(ny):
            row += [f"{amp_raw[i, j]:.5E}", f"{phase_raw[i, j]:.5E}"]
        lines.append(" ".join(row))

    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def edge_to_peak_ratio(field: FieldData) -> float:
    ''' Largest amplitude on the grid boundary divided by the peak amplitude.

    A small value means the computational domain is large enough for the field.

    Parameters
    ----------
    field : FieldData
        The field

    Returns
    -------
    ratio : float
        edge_amp_max / peak_amp
    '''
    return field.edge_amp_max() / field.peak_amp()