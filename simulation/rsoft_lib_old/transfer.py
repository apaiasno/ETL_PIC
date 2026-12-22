''' Ideal polychromatic transfer matrices of standard photonic components, and the spectrum of a circuit built from them.

Use together with simulation.estimate_pathways: pathway(estimates, k) turns the phase and loss estimated for pathway k
into a transfer matrix, the ideal components (y_splitter, mmi_2x2, thermo_optic_phase_shifter, ...) are the other
blocks, and chain / parallel connect them. For example, an unbalanced Mach-Zehnder:

    est = rlib.estimate_pathways(c, wl)                       # wl: the wavelengths (um)
    T = rlib.transfer.mzi_response(wl, rlib.transfer.pathway(est, 1), rlib.transfer.pathway(est, 2))
    P = rlib.transfer.power(T)                                # (n_wavelengths, n_outputs)

Conventions
-----------
Wavelengths are in um. A field varies as exp(j w t - j beta z), so a length with phase phi (rad, positive) transmits
exp(-j phi), and the cross port of a 2x2 coupler is -j (it lags by 90 degrees); take the complex conjugate of every
matrix for the other convention (the powers do not change). A matrix has the shape (n_wavelengths, n_outputs,
n_inputs), one matrix per wavelength, so a signal chain is a batched matrix product; constant (broadband) components
are repeated for every wavelength so that all blocks have the same shape. Losses are in dB of power and enter as the
field amplitude 10 ** (-loss_dB / 20).

Contents
--------
Components
    y_splitter, y_combiner, mmi_2x2, thermo_optic_phase_shifter (thermo_optic_phase), waveguide, pathway
Connecting
    chain, parallel, mzi_response
Reading
    power, to_dB, fsr
'''
from functools import reduce

import numpy as np

__all__ = [
    "y_splitter", "y_combiner", "mmi_2x2", "thermo_optic_phase_shifter", "thermo_optic_phase", "waveguide", "pathway",
    "chain", "parallel", "mzi_response", "power", "to_dB", "fsr",
]


def _wavelengths(wav):
    ''' Wavelengths as a 1D float array.

    Parameters
    ----------
    wav : float or array_like
        Wavelength(s), in um

    Returns
    -------
    wav : ndarray
        1D array
    '''
    return np.atleast_1d(np.asarray(wav, float))


def _amplitude(loss_dB):
    ''' Field amplitude of a power loss.

    Parameters
    ----------
    loss_dB : float or array_like
        Loss, in dB

    Returns
    -------
    amplitude : ndarray
        10 ** (-loss_dB / 20)
    '''
    return 10 ** (-np.asarray(loss_dB, float) / 20)


def _constant(matrix, wav, excess_loss_dB):
    ''' The same matrix at every wavelength, scaled by an excess loss.

    Parameters
    ----------
    matrix : array_like
        Matrix (n_outputs, n_inputs)
    wav : float or array_like
        Wavelength(s), in um
    excess_loss_dB : float or array_like
        Loss, in dB: one value, or one per wavelength

    Returns
    -------
    T : ndarray of complex
        Shape (n_wavelengths, n_outputs, n_inputs)
    '''
    wav = _wavelengths(wav)
    out = np.broadcast_to(np.asarray(matrix, complex), (len(wav),) + np.shape(matrix)).copy()
    return out * np.reshape(_amplitude(excess_loss_dB) * np.ones(len(wav)), (-1, 1, 1))


# --------------------------------------------------------------------------- #
# Components
# --------------------------------------------------------------------------- #

def y_splitter(wav, split=0.5, excess_loss_dB=0.0):
    ''' Ideal 1x2 splitter (a Y-junction; an ideal 1x2 MMI has the same matrix).

    Parameters
    ----------
    wav : float or array_like
        Wavelength(s), in um
    split : float
        Power fraction that goes to output 2 (default a broadband 50/50)
    excess_loss_dB : float or array_like
        Loss of the device, in dB

    Returns
    -------
    T : ndarray of complex
        Shape (n, 2, 1): [[sqrt(1 - split)], [sqrt(split)]] times the loss amplitude
    '''
    return _constant([[np.sqrt(1 - split)], [np.sqrt(split)]], wav, excess_loss_dB)


def y_combiner(wav, split=0.5, excess_loss_dB=0.0):
    ''' Ideal 2x1 combiner: the transpose of y_splitter (reciprocity).

    It is not lossless: the part of the input that is not in the symmetric mode of the junction (for equal inputs, the
    part that is out of phase) is radiated, so the output power depends on the phase between the two inputs.

    Parameters
    ----------
    wav : float or array_like
        Wavelength(s), in um
    split : float
        Power fraction of input 2 (as in y_splitter)
    excess_loss_dB : float or array_like
        Loss of the device, in dB

    Returns
    -------
    T : ndarray of complex
        Shape (n, 1, 2)
    '''
    return np.swapaxes(y_splitter(wav, split, excess_loss_dB), 1, 2)


def mmi_2x2(wav, split=0.5, excess_loss_dB=0.0):
    ''' Ideal 2x2 MMI (paired interference).

    [[sqrt(1 - s), -j sqrt(s)], [-j sqrt(s), sqrt(1 - s)]] with s = split; unitary at 50/50 without excess loss.

    Parameters
    ----------
    wav : float or array_like
        Wavelength(s), in um
    split : float
        Power fraction that crosses to the other port (default a broadband 50/50)
    excess_loss_dB : float or array_like
        Loss of the device, in dB

    Returns
    -------
    T : ndarray of complex
        Shape (n, 2, 2)
    '''
    s = np.sqrt(split)
    c = np.sqrt(1 - split)
    return _constant([[c, -1j * s], [-1j * s, c]], wav, excess_loss_dB)


def thermo_optic_phase(wav, phase=None, wav0=1.55, delta_nL=None):
    ''' Phase of a thermo-optic phase shifter at each wavelength.

    delta_phi = 2 pi delta_n L / wav, so it scales as 1 / wav. Give either phase (at wav0) or delta_nL.

    Parameters
    ----------
    wav : float or array_like
        Wavelength(s), in um
    phase : float or None
        Phase at wavelength wav0, in rad
    wav0 : float
        Wavelength of phase, in um
    delta_nL : float or None
        Index change times the heated length, in um

    Returns
    -------
    phase : ndarray
        Phase at each wavelength, in rad

    Raises
    ------
    ValueError
        Both or neither of phase and delta_nL
    '''
    wav = _wavelengths(wav)
    if (phase is None) == (delta_nL is None):
        raise ValueError("Give exactly one of phase (rad at wav0) and delta_nL (um)")
    return np.asarray(phase, float) * wav0 / wav if delta_nL is None else 2 * np.pi * np.asarray(delta_nL, float) / wav


def thermo_optic_phase_shifter(wav, phase=None, wav0=1.55, delta_nL=None, loss_dB=0.0):
    ''' Ideal thermo-optic phase shifter.

    Transmission exp(-j phi(wav)) with phi from thermo_optic_phase (phase * wav0 / wav, or 2 pi delta_nL / wav). For a
    heater, delta_nL = (dn_eff/dT) * (temperature rise) * (heated length).

    Parameters
    ----------
    wav : float or array_like
        Wavelength(s), in um
    phase : float or None
        Phase at wavelength wav0, in rad
    wav0 : float
        Wavelength of phase, in um
    delta_nL : float or None
        Index change times the heated length, in um
    loss_dB : float or array_like
        Loss, in dB: one value, or one per wavelength

    Returns
    -------
    T : ndarray of complex
        Shape (n, 1, 1)
    '''
    phi = thermo_optic_phase(wav, phase, wav0, delta_nL)
    return waveguide(phi * np.ones(len(_wavelengths(wav))), loss_dB)


def waveguide(phase, loss_dB=0.0):
    ''' A length of guide with a given phase and loss.

    Parameters
    ----------
    phase : float or array_like
        Phase, in rad, one value per wavelength
    loss_dB : float or array_like
        Loss, in dB

    Returns
    -------
    T : ndarray of complex
        Shape (n, 1, 1): exp(-j phase) times the loss amplitude
    '''
    phase = np.atleast_1d(np.asarray(phase, float))
    amp = _amplitude(loss_dB) * np.ones(len(phase))
    return (amp * np.exp(-1j * phase)).reshape(-1, 1, 1)


def pathway(estimates, number):
    ''' Transfer matrix of a pathway from its estimated phase and loss.

    Parameters
    ----------
    estimates : PathwayEstimates
        Result of simulation.estimate_pathways (an array of wavelengths gives a spectrum)
    number : int
        Pathway number (1, 2, ...)

    Returns
    -------
    T : ndarray of complex
        Shape (n, 1, 1)
    '''
    e = estimates[number]
    return waveguide(e.phase, e.loss_dB)


# --------------------------------------------------------------------------- #
# Connecting blocks
# --------------------------------------------------------------------------- #

def chain(*blocks):
    ''' Blocks in series, in the order the light passes them.

    chain(A, B, C) is the matrix C B A at each wavelength. A block with one wavelength is applied to all.

    Parameters
    ----------
    *blocks : ndarray
        Transfer matrices (n, outputs, inputs); each block's inputs must match the previous one's outputs

    Returns
    -------
    T : ndarray of complex
        The combined matrix
    '''
    return reduce(lambda acc, b: np.matmul(b, acc), blocks[1:], np.asarray(blocks[0]))


def parallel(*blocks):
    ''' Blocks side by side, as the arms of an interferometer.

    Parameters
    ----------
    *blocks : ndarray
        Transfer matrices (n, outputs, inputs)

    Returns
    -------
    T : ndarray of complex
        Block-diagonal matrix, shape (n, sum of outputs, sum of inputs)
    '''
    n = max(np.shape(b)[0] for b in blocks)
    rows, cols = sum(np.shape(b)[1] for b in blocks), sum(np.shape(b)[2] for b in blocks)
    out = np.zeros((n, rows, cols), complex)
    r = c = 0
    for b in blocks:
        _, ro, co = np.shape(b)
        out[:, r:r + ro, c:c + co] = b
        r, c = r + ro, c + co
    return out


def mzi_response(wav, arm_a, arm_b, splitter="y", combiner="mmi", split_in=0.5, split_out=0.5, excess_loss_dB=0.0):
    ''' Transfer matrix of a Mach-Zehnder interferometer: splitter, two arms, combiner.

    Parameters
    ----------
    wav : float or array_like
        Wavelength(s), in um
    arm_a, arm_b : ndarray
        Transfer matrices (n, 1, 1) of the arms, e.g. from pathway (possibly chained with a
        thermo_optic_phase_shifter); arm_a is fed by the splitter's first output
    splitter : str or ndarray
        "y" (1 input, y_splitter), "mmi" (2 inputs, mmi_2x2) or a matrix
    combiner : str or ndarray
        "mmi" (2 outputs, mmi_2x2), "y" (1 output, y_combiner) or a matrix
    split_in, split_out : float
        Power fractions of the splitter and the combiner
    excess_loss_dB : float or array_like
        Loss of the splitter and of the combiner, each, in dB

    Returns
    -------
    T : ndarray of complex
        Shape (n, outputs, inputs)
    '''
    wav = _wavelengths(wav)
    parts = {"y": (lambda: y_splitter(wav, split_in, excess_loss_dB), lambda: y_combiner(wav, split_out, excess_loss_dB)),
             "mmi": (lambda: mmi_2x2(wav, split_in, excess_loss_dB), lambda: mmi_2x2(wav, split_out, excess_loss_dB))}
    first = parts[splitter][0]() if isinstance(splitter, str) else splitter
    last = parts[combiner][1]() if isinstance(combiner, str) else combiner
    return chain(first, parallel(arm_a, arm_b), last)


# --------------------------------------------------------------------------- #
# Reading the result
# --------------------------------------------------------------------------- #

def power(T, input=0):
    ''' Output powers of transfer matrices for light entering one input.

    Parameters
    ----------
    T : ndarray
        Transfer matrices (n, outputs, inputs)
    input : int
        Input port, 0-based

    Returns
    -------
    P : ndarray
        Powers, shape (n_wavelengths, n_outputs)
    '''
    return np.abs(np.asarray(T)[:, :, input]) ** 2


def to_dB(p):
    ''' Power in dB.

    Parameters
    ----------
    p : float or array_like
        Power (linear)

    Returns
    -------
    p_dB : ndarray
        10 log10(p), -inf for zero
    '''
    with np.errstate(divide="ignore"):
        return 10 * np.log10(np.asarray(p, float))


def fsr(wav, phase_difference):
    ''' Local free spectral range of an interferometer from the phase difference of its arms.

    FSR = 2 pi / |d(phase difference) / d(wavelength)|. With the arms' phases from estimate_pathways this includes the
    dispersion of the guides (group index): FSR = wav^2 / (n_g delta_L).

    Parameters
    ----------
    wav : array_like
        Wavelengths, in um
    phase_difference : array_like
        Phase difference of the arms, in rad (unwrapped), one value per wavelength

    Returns
    -------
    fsr : ndarray
        Free spectral range at each wavelength, in um
    '''
    return 2 * np.pi / np.abs(np.gradient(np.asarray(phase_difference, float), np.asarray(wav, float)))