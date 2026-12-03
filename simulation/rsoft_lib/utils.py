''' Small helpers shared across the library.

Contents
--------
param_str, parse_param
    The naming convention of scan parameters in file names (Wav1p450, Radius500p000, ...)
interp_pchip
    Shape-preserving interpolation without extrapolation, used for the n_eff tables
'''


def param_str(value, decimals=3):
    ''' File-name-safe string for a scan parameter.

    The naming convention of scan outputs (Wav1p450, Radius500p000, ...): 1.45 -> '1p450', 500 -> '500p000'.

    Parameters
    ----------
    value : float
        Parameter value
    decimals : int
        Number of decimals

    Returns
    -------
    text : str
        The value with its decimal point written as p
    '''
    return f"{value:0.{decimals}f}".replace(".", "p")


def parse_param(text):
    ''' Value of a scan parameter in a file name: the inverse of param_str ('1p450' -> 1.45).

    Parameters
    ----------
    text : str
        The value as written by param_str

    Returns
    -------
    value : float
        The parameter value
    '''
    return float(str(text).replace("p", "."))


def interp_pchip(x, y, xq):
    ''' Shape-preserving (PCHIP) interpolation, without extrapolation.

    Points within a relative 1e-9 of the ends count as inside. With one point the result is that point's value, valid
    only at that x.

    Parameters
    ----------
    x : array_like
        Sample positions, increasing
    y : array_like
        Sample values
    xq : array_like
        Positions to interpolate at

    Returns
    -------
    yq : ndarray
        Interpolated values, shape of xq; NaN where xq is outside [x[0], x[-1]] (and everywhere if x is empty)
    '''
    import numpy as np
    from scipy.interpolate import PchipInterpolator
    x, y, xq = np.asarray(x, float), np.asarray(y, float), np.asarray(xq, float)
    out = np.full(xq.shape, np.nan)
    if len(x) == 0:
        return out
    tol = 1e-9 * max(1.0, abs(x[-1]))
    inside = (xq >= x[0] - tol) & (xq <= x[-1] + tol)
    if len(x) == 1:
        out[inside] = y[0]
    elif inside.any():
        out[inside] = PchipInterpolator(x, y)(np.clip(xq[inside], x[0], x[-1]))
    return out