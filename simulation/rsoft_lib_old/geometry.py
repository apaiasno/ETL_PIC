''' Geometry: paths (circular and Euler bends, side-steps, waves, delay arms) and widths (raised-cosine tapers).

A path is given by three arrays x, z, phi: the position across (x, um) and along (z, um) the propagation, and the
tangent angle from +z toward +x (rad). A width is a number, an array along the path, or a function of the path length
s (um). Nothing here knows about RSoft or GDS: rsoft_lib.circuit turns paths and widths into an RSoft circuit
(Circuit.add_path, paths_to_circuit), and rsoft_lib.gds writes them to GDS directly (save_gds).

Contents
--------
Path utilities
    bend_curvature, parallel_path, path_list, eval_width
Circular bends
    sbend_lengths, sidestep_offset, sidestep_straight, sidestep_angle, circular_sidestep
Euler bends
    euler_sbend, euler_sidestep, euler_ramp_length, euler_sbend_from_ramp, euler_sbend_fixed_ramp
Structures
    delay_arm_parameters, delay_arm, euler_wave
Widths
    raised_cosine, cosine_tapers

Names starting with an underscore are helpers of the function that follows them.
'''


import warnings

import numpy as np
from scipy.optimize import brentq


# --------------------------------------------------------------------------- #
# Path utilities
# --------------------------------------------------------------------------- #


def bend_curvature(x, z, phi):
    ''' Path length and signed curvature along a path.

    Parameters
    ----------
    x, z : ndarray
        Path points, in um
    phi : ndarray
        Tangent angle from +z toward +x, in rad

    Returns
    -------
    s : ndarray
        Path length from the start, in um
    curvature : ndarray
        Signed curvature dphi/ds, in 1/um (positive turning toward +x)
    '''
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(z)))])
    return s, np.gradient(phi, s)


def parallel_path(x, z, phi, s):
    ''' Curve parallel to a path at a constant perpendicular distance.

    Parameters
    ----------
    x, z : ndarray
        Path points, in um
    phi : ndarray
        Tangent angle from +z toward +x, in rad
    s : float
        Perpendicular distance, in um; s > 0 is on the +x side where the path heads along +z

    Returns
    -------
    x, z, phi : ndarray
        The parallel curve (same tangent angles)
    '''
    return x + s * np.cos(phi), z - s * np.sin(phi), phi


def path_list(x, z, phi, width):
    ''' Paths as a list with one (x, z, phi, width) entry per path, from the arguments of save_gds and paths_to_circuit.

    Parameters
    ----------
    x, z : ndarray or list
        One path (1D arrays), several (a 2D array with one row per path, NaN-padded at the end if they differ in length),
        or a list of 1D arrays, in um
    phi : ndarray, list or None
        Tangent angles, in rad (None: computed from x and z)
    width : float, sequence, ndarray or callable
        One value, one per path, one per point, a function of the path length s (um), or a list with one of these per path

    Returns
    -------
    paths : list of tuple
        (x, z, phi, width) per path, each an array over its points (padding removed)

    Raises
    ------
    ValueError
        Mismatched numbers of paths or points, NaN inside a path, a path with fewer than 2 points, missing phi values,
        or a width that is not positive or of the wrong length
    '''
    def rows(a):
        if isinstance(a, (list, tuple)):
            if len(a) and np.ndim(a[0]) == 0:                      # a single path given as a plain list
                return [np.asarray(a, float)]
            return [np.asarray(r, float) for r in a]
        a = np.asarray(a, float)
        return [a] if a.ndim == 1 else list(a)                     # 1D: one path; 2D: one path per row

    xs, zs = rows(x), rows(z)
    ps = rows(phi) if phi is not None else [None] * len(xs)
    n = len(xs)
    if not (len(zs) == len(ps) == n):
        raise ValueError(f"x, z and phi must have the same number of paths (got {n}, {len(zs)}, {len(ps)})")
    if isinstance(width, (list, tuple)) and n == 1 and len(width) == len(xs[0]) and all(np.ndim(v) == 0 for v in width):
        widths = [np.asarray(width, float)]                        # one path with a width at every point, given as a list
    elif isinstance(width, (list, tuple)):                         # one entry per path, each a number or an array over the points
        widths = list(width)
    elif np.ndim(width) == 0:
        widths = [width] * n
    elif np.ndim(width) == 2:
        widths = list(width)
    elif n == 1 and len(width) == len(xs[0]):                      # one path with a width at every point
        widths = [np.asarray(width, float)]
    else:
        widths = list(np.asarray(width, float))                    # one number per path
    if len(widths) != n:
        raise ValueError(f"width has {len(widths)} entries for {n} paths")
    out = []
    for k, (px, pz, pphi, w) in enumerate(zip(xs, zs, ps, widths)):
        if pphi is None:                                            # the tangent angle from z, from the path itself
            pphi = np.full_like(px, np.nan)
        if not (px.shape == pz.shape == pphi.shape) or px.ndim != 1:
            raise ValueError(f"path {k}: x, z and phi must be 1D arrays of the same length")
        ok = np.isfinite(px) & np.isfinite(pz)
        m = int(ok.sum())
        if not ok[:m].all():
            raise ValueError(f"path {k}: NaN values are only allowed at the end of a row (padding)")
        px, pz, pphi = px[:m], pz[:m], pphi[:m]
        if m < 2:
            raise ValueError(f"path {k} has fewer than 2 points")
        if not np.isfinite(pphi).all():
            if np.isfinite(pphi).any():
                raise ValueError(f"path {k}: phi has missing values")
            pphi = np.arctan2(np.gradient(px), np.gradient(pz))
        if callable(w):                                             # a function of the path length s (um) from the start of the path
            w = eval_width(w, np.r_[0.0, np.cumsum(np.hypot(np.diff(px), np.diff(pz)))])
        w = np.full(m, float(w)) if np.ndim(w) == 0 else np.asarray(w, float)[:m]
        if w.shape != px.shape or not (w > 0).all():
            raise ValueError(f"path {k}: the width must be positive, a single value or one value per point")
        out.append((px, pz, pphi, w))
    return out


def eval_width(f, s):
    ''' Widths of a width function at the given path lengths.

    Parameters
    ----------
    f : callable
        Width as a function of the path length, in um; may be vectorized or take a single number
    s : ndarray
        Path lengths, in um

    Returns
    -------
    w : ndarray
        Width at every s, in um
    '''
    try:
        w = np.asarray(f(s), float)
        if w.shape == s.shape:
            return w
        if w.ndim == 0:
            return np.full(s.shape, float(w))
    except Exception:
        pass
    return np.array([float(f(v)) for v in s])


# --------------------------------------------------------------------------- #
# Circular S-bends
# --------------------------------------------------------------------------- #


def sbend_lengths(R, d, junction_offset=0.0, straight_offset=0.0):
    ''' Lengths and angle of a circular S-bend made of two tangent arcs of radius R.

    The arcs cover d_arc = d + junction_offset - 2 straight_offset, where junction_offset is the step between the two
    arcs and straight_offset the bend-to-straight shift at each end; with junction_offset = 2 straight_offset, d_arc = d.

    Parameters
    ----------
    R : float or ndarray
        Arc radius, in um
    d : float or ndarray
        Lateral offset between the two straights, in um
    junction_offset : float
        Step between the two arcs, in um
    straight_offset : float
        Bend-to-straight shift at each end, in um

    Returns
    -------
    arc_length : float or ndarray
        Path length of the two arcs, 2 R theta, in um
    z_length : float or ndarray
        Longitudinal extent, 2 R sin(theta) = sqrt(4 R d_arc - d_arc^2), in um
    theta : float or ndarray
        Angle turned by each arc, in rad

    Raises
    ------
    ValueError
        d_arc > 4 R
    '''
    R = np.asarray(R, dtype=float)
    d_arc = np.asarray(d, dtype=float) + junction_offset - 2 * straight_offset
    if np.any(d_arc > 4 * R):
        raise ValueError("Arc offset must satisfy d_arc <= 4R for two tangent arcs.")
    theta = np.arccos(1 - d_arc / (2 * R))
    return 2 * R * theta, 2 * R * np.sin(theta), theta


def _arc_shift(radius, a0, a1):
    ''' Displacement of a circular arc between two headings.

    Parameters
    ----------
    radius : float
        Arc radius, in um
    a0, a1 : float
        Initial and final heading, in rad from +z toward +x

    Returns
    -------
    dx, dz : float
        Displacement from start to end, in um
    '''
    if abs(a1 - a0) < 1e-15:
        return 0.0, 0.0
    s = 1.0 if a1 > a0 else -1.0
    return s * radius * (np.cos(a0) - np.cos(a1)), s * radius * (np.sin(a1) - np.sin(a0))


def sidestep_offset(radius, angle_deg, straight, junction_offset=0.0, start_angle=0.0, end_angle=0.0, radius2=None):
    ''' Lateral displacement of a circular side-step.

    An arc of radius from start_angle to angle_deg, a straight at angle_deg, and an arc of radius2 from angle_deg to
    end_angle, plus 2 junction_offset. With the default angles: 2 R (1 - cos a) + L sin a + 2 junction_offset.

    Parameters
    ----------
    radius : float
        Radius of the first arc, in um
    angle_deg : float
        Heading of the straight, in degrees from +z toward the step
    straight : float
        Length of the straight, in um
    junction_offset : float
        Offset applied at each end, in um
    start_angle, end_angle : float
        Headings at the start and the end, in degrees
    radius2 : float or None
        Radius of the second arc, in um (None: radius)

    Returns
    -------
    offset : float
        Lateral displacement, in um
    '''
    a, a0, a1 = np.radians(angle_deg), np.radians(start_angle), np.radians(end_angle)
    r2 = radius if radius2 is None else radius2
    return _arc_shift(radius, a0, a)[0] + straight * np.sin(a) + _arc_shift(r2, a, a1)[0] + 2 * junction_offset


def sidestep_straight(radius, offset, angle_deg, junction_offset=0.0, start_angle=0.0, end_angle=0.0, radius2=None):
    ''' Length of the tilted straight that gives a circular side-step a lateral displacement.

    Parameters
    ----------
    radius : float
        Radius of the first arc, in um
    offset : float
        Lateral displacement wanted, in um
    angle_deg : float
        Heading of the straight, in degrees from +z toward the step
    junction_offset : float
        Offset applied at each end, in um
    start_angle, end_angle : float
        Headings at the start and the end, in degrees
    radius2 : float or None
        Radius of the second arc, in um (None: radius)

    Returns
    -------
    straight : float
        Length of the straight, in um (negative if the arcs alone already pass the offset)
    '''
    a = np.radians(angle_deg)
    return (offset - sidestep_offset(radius, angle_deg, 0.0, junction_offset, start_angle, end_angle, radius2)) / np.sin(a)


def _solve_sidestep_angle(displacement, offset, start_angle, end_angle):
    ''' Heading of a side-step's straight (degrees) that gives a lateral displacement, searched up to 90 degrees.

    Parameters
    ----------
    displacement : callable
        Lateral displacement (um) as a function of the straight's heading (degrees)
    offset : float
        Lateral displacement wanted, in um
    start_angle, end_angle : float
        Headings at the start and the end, in degrees (the search starts above both)

    Returns
    -------
    angle_deg : float
        The heading, in degrees

    Raises
    ------
    ValueError
        The offset needs a heading of more than 90 degrees
    '''
    lo, hi = max(start_angle, end_angle, 0.0) + 1e-6, 90.0
    f = lambda a: displacement(a) - offset
    if f(hi) < 0:
        raise ValueError(f"An offset of {offset:g} um needs a straight heading more than 90 degrees from z "
                         f"(at 90 degrees the side-step reaches {displacement(hi):.3f} um); give angle_deg instead")
    if f(lo) > 0:
        raise ValueError(f"An offset of {offset:g} um is below what the side-step reaches at its smallest heading "
                         f"({displacement(lo):.3f} um)")
    return float(brentq(f, lo, hi, xtol=1e-10))


def circular_sidestep(R, angle_deg=None, offset=None, straight=None, ds=1.0, x0=0.0, direction=1, return_params=False,
                      start_angle=0.0, end_angle=0.0, R2=None):
    ''' Circular side-step: an arc, a straight, and an arc, between any start and end headings.

    An arc of radius R from start_angle to angle_deg, a straight at angle_deg, and an arc of radius R2 from angle_deg to
    end_angle; the counterpart of euler_sidestep, with the same arguments and outputs. params["pieces"] gives the same
    side-step as exact Circuit.add_route pieces, to be drawn from the start point at heading direction * start_angle
    (with offset_wavelength for bend offsets).

    Parameters
    ----------
    R : float
        Radius of the first arc, in um
    angle_deg : float or None
        Heading of the straight, in degrees from +z toward the step; None: solved so that the side-step reaches offset
        with the given straight (a pure S-bend if straight is 0 or None)
    offset : float or None
        Lateral displacement from start to end, in um
    straight : float or None
        Length of the straight, in um. With angle_deg given, give exactly one of offset (the straight is then solved)
        and straight; without angle_deg, the straight to use (None: 0)
    ds : float
        Sampling step, in um
    x0 : float
        x of the start point, in um
    direction : int
        1: step toward +x, -1: toward -x (mirrors x and the angles)
    return_params : bool
        Also return the parameters dict
    start_angle, end_angle : float
        Headings at the start and the end, in degrees
    R2 : float or None
        Radius of the second arc, in um (None: R)

    Returns
    -------
    x, z, phi : ndarray
        The path, starting at (x0, 0), sampled every ds
    params : dict
        Only with return_params=True: straight, offset, bend_offset and bend_z (arc 1), bend2_offset and bend2_z (arc 2),
        z_length, path_length (um), angle_deg, start_angle, end_angle (degrees), bend1_end and bend2_start (indices of the
        straight's ends), pieces (add_route pieces)

    Raises
    ------
    ValueError
        No angle_deg and no offset; with angle_deg, both or neither of offset and straight, angle_deg = 0 with offset,
        or an offset the arcs alone already pass; without angle_deg, an offset that needs a heading beyond 90 degrees
    '''
    R2 = R if R2 is None else R2
    if angle_deg is None:                                             # solve the heading for the offset, with the given straight
        if offset is None:
            raise ValueError("Give angle_deg, or offset to solve for angle_deg")
        L = 0.0 if straight is None else float(straight)
        b0, b1 = np.radians(start_angle), np.radians(end_angle)
        angle_deg = _solve_sidestep_angle(
            lambda a: _arc_shift(R, b0, np.radians(a))[0] + L * np.sin(np.radians(a)) + _arc_shift(R2, np.radians(a), b1)[0],
            abs(offset), start_angle, end_angle)
        offset, straight = None, L
    if (offset is None) == (straight is None):
        raise ValueError("With angle_deg, give exactly one of offset and straight")
    theta, a0, a1 = np.radians(angle_deg), np.radians(start_angle), np.radians(end_angle)
    (d1x, d1z), (d2x, d2z) = _arc_shift(R, a0, theta), _arc_shift(R2, theta, a1)
    if straight is None:
        if abs(np.sin(theta)) < 1e-12:
            raise ValueError("With angle_deg = 0 the straight does not move the guide sideways: give straight instead of offset")
        straight = (abs(offset) - d1x - d2x) / np.sin(theta)
        if straight < -1e-9:
            raise ValueError(f"An offset of {abs(offset):g} um is below what the two arcs alone reach ({d1x + d2x:.3f} um for "
                             f"{start_angle:g} -> {angle_deg:g} -> {end_angle:g} deg, R {R:g} um); use a smaller angle")
        straight = max(straight, 0.0)

    def arc(radius, b0, b1, px, pz):
        n = max(int(np.ceil(radius * abs(b1 - b0) / ds)), 1) if abs(b1 - b0) > 1e-15 else 0
        ph = np.linspace(b0, b1, n + 1)
        s = 1.0 if b1 >= b0 else -1.0
        return px + s * radius * (np.cos(b0) - np.cos(ph)), pz + s * radius * (np.sin(ph) - np.sin(b0)), ph

    x1, z1, p1 = arc(R, a0, theta, 0.0, 0.0)
    m = int(np.ceil(straight / ds)) if straight > 0 else 0
    t = np.linspace(0, straight, m + 1)[1:]
    sx, sz = x1[-1] + t * np.sin(theta), z1[-1] + t * np.cos(theta)
    X2, Z2 = x1[-1] + straight * np.sin(theta), z1[-1] + straight * np.cos(theta)
    x2, z2, p2 = arc(R2, theta, a1, X2, Z2)
    x = np.concatenate([x1, sx, x2[1:]])
    z = np.concatenate([z1, sz, z2[1:]])
    phi = np.concatenate([p1, np.full(m, theta), p2[1:]])
    k = len(x1) - 1
    s = 1.0 if direction >= 0 else -1.0
    x, phi = x0 + s * x, s * phi
    if not return_params:
        return x, z, phi
    pieces = []
    if abs(angle_deg - start_angle) > 1e-12:
        pieces.append(("arc", R, s * (angle_deg - start_angle)))
    if straight > 0:
        pieces.append(("line", straight))
    if abs(end_angle - angle_deg) > 1e-12:
        pieces.append(("arc", R2, s * (end_angle - angle_deg)))
    seg = np.hypot(np.diff(x), np.diff(z)).sum()
    return x, z, phi, dict(straight=float(straight), offset=float(X2 + d2x), bend_offset=float(d1x), bend_z=float(d1z),
                           bend2_offset=float(d2x), bend2_z=float(d2z), z_length=float(Z2 + d2z), path_length=float(seg),
                           angle_deg=float(angle_deg), start_angle=float(start_angle), end_angle=float(end_angle),
                           bend1_end=int(k), bend2_start=int(k + m), pieces=pieces)


def sidestep_angle(radius, offset, straight, junction_offset=0.0):
    ''' Arc angle that gives a circular side-step a lateral displacement, for a given straight.

    The smallest positive solution of 2 R (1 - cos a) + L sin a = offset - 2 junction_offset (arcs starting and ending
    along z).

    Parameters
    ----------
    radius : float
        Arc radius, in um
    offset : float
        Lateral displacement wanted, in um
    straight : float
        Length of the straight, in um
    junction_offset : float
        Offset applied at each end, in um

    Returns
    -------
    angle : float
        Arc angle, in degrees

    Raises
    ------
    ValueError
        No angle gives this offset
    '''
    A, d = 2 * radius, offset - 2 * junction_offset
    r = np.hypot(straight, A)
    x = (d - A) / r
    if abs(x) > 1:
        raise ValueError("No angle gives this offset with these radius and straight values.")
    return float(np.degrees(np.arctan2(A, straight) + np.arcsin(x)))


# --------------------------------------------------------------------------- #
# Euler S-bends
# --------------------------------------------------------------------------- #


def _euler_path(R_min, L_c, sa, n):
    ''' Centre line of a partial-Euler S-bend.

    Each half ramps the curvature from 0 to 1/R_min over a clothoid of length L_c, holds it over a circular plateau of
    length sa, and ramps it back to 0 over another clothoid of length L_c; the second half mirrors the first.

    Parameters
    ----------
    R_min : float
        Minimum radius, in um
    L_c : float
        Length of each clothoid ramp, in um
    sa : float
        Length of the plateau of each half, in um
    n : int
        Number of intervals

    Returns
    -------
    x, z, phi : ndarray
        The path at n + 1 points (um, um, rad)
    '''
    Lh = 2 * L_c + sa                          # path length of one half
    theta = (L_c + sa) / R_min                 # turn angle of one half
    s = np.linspace(0, 2 * Lh, n + 1)
    u = np.where(s <= Lh, s, s - Lh)
    if L_c > 0:
        ph = np.where(u < L_c, u**2 / (2 * L_c * R_min),
             np.where(u <= L_c + sa, L_c / (2 * R_min) + (u - L_c) / R_min,
                      theta - (Lh - u)**2 / (2 * L_c * R_min)))
    else:
        ph = u / R_min
    phi = np.where(s <= Lh, ph, theta - ph)
    x = np.concatenate([[0], np.cumsum((np.sin(phi[1:]) + np.sin(phi[:-1])) / 2 * np.diff(s))])
    z = np.concatenate([[0], np.cumsum((np.cos(phi[1:]) + np.cos(phi[:-1])) / 2 * np.diff(s))])
    return x, z, phi


def _euler_theta(d, R_min, p):
    ''' Turn angle of one half of a partial-Euler S-bend with a given lateral offset.

    Parameters
    ----------
    d : float
        Lateral offset, in um
    R_min : float
        Minimum radius, in um
    p : float
        Euler fraction

    Returns
    -------
    theta : float
        Turn angle of one half, in rad
    '''
    return brentq(lambda t: _euler_path(R_min, p * t * R_min, (1 - p) * t * R_min, 20000)[0][-1] - abs(d),
                  1e-9, np.pi / 2 - 1e-6)


def euler_sbend(d, R_min, p=1.0, ds=1.0):
    ''' Partial-Euler S-bend with a given lateral offset and minimum radius.

    Each half ramps the curvature up over a clothoid, holds 1/R_min, and ramps it down; p is the share of the turn made in
    the ramps.

    Parameters
    ----------
    d : float
        Lateral offset, in um (sign: direction)
    R_min : float
        Minimum radius, in um
    p : float
        Euler fraction: 0 circular arcs, 1 full Euler
    ds : float
        Sampling step, in um

    Returns
    -------
    x, z, phi : ndarray
        The path, starting at (0, 0) along z
    '''
    theta = _euler_theta(d, R_min, p)
    n = max(int(np.ceil(2 * (1 + p) * theta * R_min / ds)), 2)
    x, z, phi = _euler_path(R_min, p * theta * R_min, (1 - p) * theta * R_min, n)
    return np.sign(d) * x, z, np.sign(d) * phi


def _euler_bend(R_min, p, phi0, phi1, ds):
    ''' One partial-Euler bend from one heading to another, starting at (0, 0).

    The curvature ramps from 0 to 1/R_min over a clothoid, holds, and ramps back to 0: the half of the Euler S-bend that
    turns by |phi1 - phi0|.

    Parameters
    ----------
    R_min : float
        Minimum radius, in um
    p : float
        Euler fraction
    phi0, phi1 : float
        Initial and final heading, in rad from +z toward +x
    ds : float
        Sampling step, in um

    Returns
    -------
    x, z, phi : ndarray
        The bend; a single point if phi1 == phi0
    '''
    t = abs(phi1 - phi0)
    if t < 1e-12:
        return np.zeros(1), np.zeros(1), np.full(1, phi0)
    n = max(int(np.ceil(2 * (1 + p) * t * R_min / ds)), 2)
    n += n % 2
    xs, zs, ps = _euler_path(R_min, p * t * R_min, (1 - p) * t * R_min, n)
    k = n // 2
    hx, hz, hp = xs[:k + 1], zs[:k + 1], ps[:k + 1]                 # heading 0 -> t, turning toward +x
    if phi1 < phi0:                                                 # turning toward -x: the mirror image
        hx, hp = -hx, -hp
    c, s = np.cos(phi0), np.sin(phi0)                               # rotate so that it starts at heading phi0
    return hx * c + hz * s, -hx * s + hz * c, hp + phi0


def euler_sidestep(R_min, angle_deg=None, p=0.5, offset=None, straight=None, ds=1.0, x0=0.0, direction=1, return_params=False,
                   start_angle=0.0, end_angle=0.0):
    ''' Euler side-step: an Euler bend, a straight, and an Euler bend, between any start and end headings.

    Bend 1 turns from start_angle to angle_deg, the straight runs at angle_deg, and bend 2 turns from angle_deg to
    end_angle. Each bend is half of the partial-Euler S-bend of minimum radius R_min and Euler fraction p for its own turn,
    so for given angles the bends are the same for every offset and the curvature is continuous everywhere, including at
    both ends of the straight. With the default angles the guide starts and ends along z and the bends are mirror images.
    At p = 0.5, half of each bend's turn is made at R_min, over (1 - p) theta R_min of path.

    Parameters
    ----------
    R_min : float
        Minimum radius of the bends, in um
    angle_deg : float or None
        Heading of the straight, in degrees from +z toward the step; None: solved so that the side-step reaches offset
        with the given straight (a pure Euler S-bend if straight is 0 or None)
    p : float
        Euler fraction: share of each bend's turn made in the clothoid ramps
    offset : float or None
        Lateral displacement from start to end, in um
    straight : float or None
        Length of the straight, in um. With angle_deg given, give exactly one of offset (the straight is then solved)
        and straight; without angle_deg, the straight to use (None: 0)
    ds : float
        Sampling step, in um
    x0 : float
        x of the start point, in um
    direction : int
        1: step toward +x, -1: toward -x (mirrors x and the angles)
    return_params : bool
        Also return the parameters dict
    start_angle, end_angle : float
        Headings at the start and the end, in degrees

    Returns
    -------
    x, z, phi : ndarray
        The path, starting at (x0, 0), sampled every ds
    params : dict
        Only with return_params=True: straight, offset, bend_offset and bend_z (bend 1), bend2_offset and bend2_z (bend 2),
        z_length, path_length (um), angle_deg, start_angle, end_angle (degrees), bend1_end and bend2_start (indices: bend 1
        is [:bend1_end + 1], bend 2 [bend2_start:])

    Raises
    ------
    ValueError
        No angle_deg and no offset; with angle_deg, both or neither of offset and straight, angle_deg = 0 with offset,
        or an offset the bends alone already pass; without angle_deg, an offset that needs a heading beyond 90 degrees
    '''
    if angle_deg is None:                                             # solve the heading for the offset, with the given straight
        if offset is None:
            raise ValueError("Give angle_deg, or offset to solve for angle_deg")
        L = 0.0 if straight is None else float(straight)
        b0, b1 = np.radians(start_angle), np.radians(end_angle)
        shift = lambda a: (_euler_bend(R_min, p, b0, np.radians(a), ds)[0][-1] + L * np.sin(np.radians(a))
                           + _euler_bend(R_min, p, np.radians(a), b1, ds)[0][-1])
        angle_deg = _solve_sidestep_angle(shift, abs(offset), start_angle, end_angle)
        offset, straight = None, L
    if (offset is None) == (straight is None):
        raise ValueError("With angle_deg, give exactly one of offset and straight")
    theta, a0, a1 = np.radians(angle_deg), np.radians(start_angle), np.radians(end_angle)
    b1x, b1z, b1p = _euler_bend(R_min, p, a0, theta, ds)
    b2x, b2z, b2p = _euler_bend(R_min, p, theta, a1, ds)
    if straight is None:
        if abs(np.sin(theta)) < 1e-12:
            raise ValueError("With angle_deg = 0 the straight does not move the guide sideways: give straight instead of offset")
        straight = (abs(offset) - b1x[-1] - b2x[-1]) / np.sin(theta)
        if straight < -1e-9:
            raise ValueError(f"An offset of {abs(offset):g} um is below what the two Euler bends alone reach "
                             f"({b1x[-1] + b2x[-1]:.3f} um for {start_angle:g} -> {angle_deg:g} -> {end_angle:g} deg, R_min {R_min:g} um, "
                             f"p {p:g}); use a smaller angle")
        straight = max(straight, 0.0)
    m = int(np.ceil(straight / ds)) if straight > 0 else 0
    t = np.linspace(0, straight, m + 1)[1:]
    sx, sz = b1x[-1] + t * np.sin(theta), b1z[-1] + t * np.cos(theta)
    X2, Z2 = b1x[-1] + straight * np.sin(theta), b1z[-1] + straight * np.cos(theta)    # where bend 2 starts
    x = np.concatenate([b1x, sx, (X2 + b2x)[1:]])
    z = np.concatenate([b1z, sz, (Z2 + b2z)[1:]])
    phi = np.concatenate([b1p, np.full(m, theta), b2p[1:]])
    k = len(b1x) - 1
    s = 1.0 if direction >= 0 else -1.0
    x, phi = x0 + s * x, s * phi
    if not return_params:
        return x, z, phi
    seg = np.hypot(np.diff(x), np.diff(z)).sum()
    return x, z, phi, dict(straight=float(straight), offset=float(X2 + b2x[-1]), bend_offset=float(b1x[-1]), bend_z=float(b1z[-1]),
                           bend2_offset=float(b2x[-1]), bend2_z=float(b2z[-1]), z_length=float(Z2 + b2z[-1]), path_length=float(seg),
                           angle_deg=float(angle_deg), start_angle=float(start_angle), end_angle=float(end_angle),
                           bend1_end=int(k), bend2_start=int(k + m))


def euler_ramp_length(d_ref, R_min, p=1.0):
    ''' Length of each curvature ramp (clothoid) of a reference Euler S-bend.

    Parameters
    ----------
    d_ref : float
        Lateral offset of the reference S-bend, in um
    R_min : float
        Minimum radius, in um
    p : float
        Euler fraction

    Returns
    -------
    L_c : float
        Ramp length, in um
    '''
    return p * _euler_theta(d_ref, R_min, p) * R_min


def euler_sbend_from_ramp(d, R_min, L_c, ds=1.0, allow_lower_peak=True, return_params=False):
    ''' S-bend with a given offset, peak curvature 1/R_min and curvature ramps of length L_c.

    The curvature ramps up at the rate 1/(L_c R_min); for offsets that need it, a plateau at 1/R_min is added between
    the ramps and its length is solved for the offset. L_c = 0 gives circular arcs. Below the smallest offset reachable
    with these ramps and no plateau, the bend keeps the ramp rate but turns around earlier, so its peak curvature is lower
    (its minimum radius larger), with a warning; or raises, with allow_lower_peak=False.

    Parameters
    ----------
    d : float
        Lateral offset, in um (sign: direction)
    R_min : float
        Minimum radius (at full peak curvature), in um
    L_c : float
        Ramp length, in um
    ds : float
        Sampling step, in um
    allow_lower_peak : bool
        Allow a lower peak curvature for small offsets
    return_params : bool
        Also return the parameters dict

    Returns
    -------
    x, z, phi : ndarray
        The path, as euler_sbend
    params : dict
        Only with return_params=True: the bend as a partial-Euler bend: R_min (radius actually reached), p, L_c, plateau
        (per half), in um

    Raises
    ------
    ValueError
        The offset needs more than a 90 degree turn per half, or is too small and allow_lower_peak=False

    Warns
    -----
    UserWarning
        The offset is too small for full peak curvature (gives the radius reached)
    '''
    d_min = _euler_path(R_min, L_c, 0.0, 20000)[0][-1]
    if abs(d) < d_min:
        if not allow_lower_peak:
            raise ValueError(f"Offset {abs(d):g} um is below the smallest reachable with ramps of {L_c:.1f} um "
                             f"at R_min = {R_min:g} um ({d_min:.3f} um).")
        # same ramp rate k = 1/(L_c*R_min), no plateau, ramps shortened to L < L_c (peak radius = L_c*R_min/L)
        offset = lambda L: _euler_path(L_c * R_min / L, L, 0.0, 20000)[0][-1]
        L = brentq(lambda L: offset(L) - abs(d), 1e-6 * L_c, L_c)
        R_peak = L_c * R_min / L
        warnings.warn(f"Offset {abs(d):g} um is below {d_min:.1f} um, the smallest reachable with the reference "
                      f"curvature profile at full peak curvature. Using the same curvature ramp rate with a lower "
                      f"peak curvature: minimum radius {R_peak:.0f} um instead of {R_min:g} um.")
        n = max(int(np.ceil(4 * L / ds)), 2)
        x, z, phi = _euler_path(R_peak, L, 0.0, n)
        out = (np.sign(d) * x, z, np.sign(d) * phi)
        return out + (dict(R_min=R_peak, p=1.0, L_c=L, plateau=0.0),) if return_params else out
    sa_max = np.pi / 2 * R_min - L_c
    if sa_max <= 0 or _euler_path(R_min, L_c, sa_max, 20000)[0][-1] < abs(d):
        raise ValueError(f"Offset {abs(d):g} um needs more than a 90 degree turn per half at R_min = {R_min:g} um.")
    sa = brentq(lambda a: _euler_path(R_min, L_c, a, 20000)[0][-1] - abs(d), 0.0, sa_max)
    n = max(int(np.ceil(2 * (2 * L_c + sa) / ds)), 2)
    x, z, phi = _euler_path(R_min, L_c, sa, n)
    out = (np.sign(d) * x, z, np.sign(d) * phi)
    p_eff = L_c / (L_c + sa) if L_c + sa > 0 else 0.0
    return out + (dict(R_min=R_min, p=p_eff, L_c=L_c, plateau=sa),) if return_params else out


def euler_sbend_fixed_ramp(d, d_ref, R_min, p=1.0, ds=1.0, allow_lower_peak=True, return_params=False):
    ''' S-bend with a given offset and the same curvature profile as a reference Euler S-bend.

    The reference is euler_sbend(d_ref, R_min, p). The new bend has the same peak curvature and the same curvature ramps;
    only the plateau between the ramps changes to reach the offset d, so d = d_ref reproduces the reference. Smaller
    offsets are handled as in euler_sbend_from_ramp.

    Parameters
    ----------
    d : float
        Lateral offset, in um
    d_ref : float
        Lateral offset of the reference S-bend, in um
    R_min : float
        Minimum radius, in um
    p : float
        Euler fraction of the reference
    ds : float
        Sampling step, in um
    allow_lower_peak : bool
        Allow a lower peak curvature for small offsets
    return_params : bool
        Also return the parameters dict

    Returns
    -------
    x, z, phi : ndarray
        The path, as euler_sbend
    params : dict
        Only with return_params=True: see euler_sbend_from_ramp
    '''
    return euler_sbend_from_ramp(d, R_min, euler_ramp_length(d_ref, R_min, p), ds, allow_lower_peak, return_params)


# --------------------------------------------------------------------------- #
# Structures made of S-bends
# --------------------------------------------------------------------------- #


def delay_arm_parameters(z_length, deltaL, R, end_straight=None):
    ''' Numbers that define a delay arm (see delay_arm).

    The S-bend angle follows from deltaL = 4 R (theta - sin theta).

    Parameters
    ----------
    z_length : float
        z-length of the arm, in um
    deltaL : float
        Extra path length, in um
    R : float
        Arc radius, in um
    end_straight : float or None
        Length of the first and last straight, in um (None: a quarter of what the S-bends leave)

    Returns
    -------
    params : dict
        theta (arc angle, rad), L_end (first and last straight), L_mid (middle straight) and bump_height, in um

    Raises
    ------
    ValueError
        deltaL negative or too large for R, z_length too short, or end_straight too long

    Warns
    -----
    UserWarning
        The middle straight is shorter than 15 % of z_length
    '''
    if deltaL < 0:
        raise ValueError("deltaL must be >= 0")
    if deltaL / (4 * R) > np.pi / 2 - 1:
        raise ValueError(f"deltaL is too large for R = {R:g}: the arcs would turn by more than 90 degrees "
                         f"(the largest deltaL is {4 * R * (np.pi / 2 - 1):.1f})")
    theta = brentq(lambda t: t - np.sin(t) - deltaL / (4 * R), 0.0, np.pi / 2) if deltaL > 0 else 0.0
    remaining = float(z_length - 4 * R * np.sin(theta))
    if remaining < 0:
        raise ValueError(f"z_length is too short: the two S-bends need {4 * R * np.sin(theta):.1f} um")
    L_end = remaining / 4 if end_straight is None else end_straight
    L_mid = remaining - 2 * L_end
    if L_mid < 0:
        raise ValueError(f"end_straight is too long: the straights add up to {remaining:.1f} um")
    if L_mid < 0.15 * z_length:
        warnings.warn(f"The middle straight is only {L_mid:.1f} um long: the two S-bends already take {4 * R * np.sin(theta):.1f} um "
                      f"of the {z_length:g} um z-length (theta = {np.degrees(theta):.1f} deg, offset {2 * R * (1 - np.cos(theta)):.1f} um). "
                      f"A longer z_length or a smaller R leaves more room.")
    return dict(theta=float(theta), L_end=float(L_end), L_mid=float(L_mid), bump_height=float(2 * R * (1 - np.cos(theta))))


def delay_arm(z_length, deltaL, R, end_straight=None, ds=1.0, x0=0.0, direction=1, plot=False, return_params=False):
    ''' Waveguide with a bump that makes it deltaL longer than a straight over the same z-length.

    Straight, S-bend out (two arcs of radius R), straight, the same S-bend back, straight. Each arc turns by theta, with
    deltaL = 4 R (theta - sin theta); the bump height is 2 R (1 - cos theta).

    Parameters
    ----------
    z_length : float
        z-length of the arm, from z = 0, in um
    deltaL : float
        Path length minus z_length, in um
    R : float
        Arc radius, in um
    end_straight : float or None
        Length of the first and last straight, in um (None: a quarter of what the S-bends leave, so the middle straight
        gets half)
    ds : float
        Sampling step, in um
    x0 : float
        x of the straight parts, in um
    direction : int
        1: bump toward +x, -1: toward -x
    plot : bool
        Draw the path
    return_params : bool
        Also return the parameters dict

    Returns
    -------
    x, z, phi : ndarray
        The path
    params : dict
        Only with return_params=True: theta_deg, bump_height, L_end, L_mid and path_length (um)
    '''
    p = delay_arm_parameters(z_length, deltaL, R, end_straight)
    theta, L_end, L_mid = p["theta"], p["L_end"], p["L_mid"]
    sign = 1.0 if direction >= 0 else -1.0

    # build the path piece by piece: (curvature, length), with curvature 0 for the straights
    arc = R * theta
    pieces = [(0.0, L_end), (sign / R, arc), (-sign / R, arc), (0.0, L_mid), (-sign / R, arc), (sign / R, arc), (0.0, L_end)]
    x, z, phi = [x0], [0.0], [0.0]
    for kappa, length in pieces:
        if length <= 0:
            continue
        s = np.linspace(0, length, max(int(np.ceil(length / ds)), 1) + 1)[1:]
        xs, zs, p0 = x[-1], z[-1], phi[-1]
        if kappa == 0:
            x += list(xs + s * np.sin(p0))
            z += list(zs + s * np.cos(p0))
            phi += [p0] * len(s)
        else:
            p = p0 + kappa * s
            x += list(xs + (np.cos(p0) - np.cos(p)) / kappa)
            z += list(zs + (np.sin(p) - np.sin(p0)) / kappa)
            phi += list(p)
    x, z, phi = np.array(x), np.array(z), np.array(phi)
    if plot:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 3))
        plt.plot(z, x)
        plt.xlabel("z (um)")
        plt.ylabel("x (um)")
        plt.title(f"theta = {np.degrees(theta):.1f} deg, offset = {2 * R * (1 - np.cos(theta)):.1f} um, "
                  f"straights {L_end:.0f} / {L_mid:.0f} / {L_end:.0f} um")
        plt.show()
    if return_params:
        info = dict(theta_deg=float(np.degrees(theta)), bump_height=float(2 * R * (1 - np.cos(theta))),
                    L_end=float(L_end), L_mid=float(L_mid), path_length=float(np.sum(np.hypot(np.diff(x), np.diff(z)))))
        return x, z, phi, info
    return x, z, phi


def euler_wave(n_periods, step, R_min, p=0.5, z_length=None, straight=0.0, ds=1.0, x0=0.0, direction=1, plot=False,
               return_params=False):
    ''' Serpentine path of alternating Euler S-bends between an initial and a final straight.

    Straight | n_periods x (S-bend out, S-bend back) | straight. The wave steps away on one side of the straights (between
    x0 and x0 + direction * step), and everything joins with continuous curvature.

    Parameters
    ----------
    n_periods : int
        Number of periods (two S-bends each)
    step : float
        Lateral offset of each S-bend (the amplitude of the wave), in um
    R_min : float
        Minimum radius, in um
    p : float
        Euler fraction of each S-bend
    z_length : float or None
        Total z-length, in um; the two straights are equal and fill what the S-bends leave (None: each is `straight`)
    straight : float
        Length of each straight when z_length is None, in um
    ds : float
        Sampling step, in um
    x0 : float
        x of the straights, in um
    direction : int
        1: step away toward +x, -1: toward -x
    plot : bool
        Draw the path
    return_params : bool
        Also return the parameters dict

    Returns
    -------
    x, z, phi : ndarray
        The path
    params : dict
        Only with return_params=True: z_length, path_length, deltaL (path_length - z_length), straight (each), sbend_z
        (z-length of one S-bend) and min_radius, in um

    Raises
    ------
    ValueError
        z_length too short for the S-bends
    '''
    sign = 1.0 if direction >= 0 else -1.0
    away, back = euler_sbend(sign * step, R_min, p, ds), euler_sbend(-sign * step, R_min, p, ds)
    sbend_z = float(away[1][-1])
    if z_length is not None:
        straight = (z_length - 2 * n_periods * sbend_z) / 2
        if straight < -1e-9:
            raise ValueError(f"z_length is too short: the {2 * n_periods} S-bends need {2 * n_periods * sbend_z:.1f} um")
        straight = max(straight, 0.0)
    x, z, phi = [x0], [0.0], [0.0]

    def add_straight(length):
        if length > 0:
            n = max(int(np.ceil(length / ds)), 1)
            s = np.linspace(0, length, n + 1)[1:]
            x.extend([x[-1]] * n)
            z.extend(list(z[-1] + s))
            phi.extend([0.0] * n)

    def add_sbend(sb):
        sx, sz, sp = sb
        x.extend(list(x[-1] + sx[1:]))
        z.extend(list(z[-1] + sz[1:]))
        phi.extend(list(sp[1:]))

    add_straight(straight)
    for _ in range(n_periods):
        add_sbend(away)
        add_sbend(back)
    add_straight(straight)
    x, z, phi = np.array(x), np.array(z), np.array(phi)
    s, curvature = bend_curvature(x, z, phi)
    info = dict(z_length=float(z[-1]), path_length=float(s[-1]), deltaL=float(s[-1] - z[-1]), straight=float(straight),
                sbend_z=sbend_z, min_radius=float(1 / np.max(np.abs(curvature))))
    if plot:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 3))
        plt.plot(z, x)
        plt.xlabel("z (um)")
        plt.ylabel("x (um)")
        plt.title(f"{n_periods} periods, step {step:g} um, R_min {R_min:g} um: z-length {info['z_length']:.0f} um, "
                  f"straights {straight:.0f} um, deltaL {info['deltaL']:.2f} um")
        plt.show()
    return (x, z, phi, info) if return_params else (x, z, phi)


# --------------------------------------------------------------------------- #
# Widths
# --------------------------------------------------------------------------- #


def raised_cosine(s, s0, s1, w0, w1):
    ''' Width of a raised-cosine taper at given path lengths.

    w0 + (w1 - w0) (0.5 - 0.5 cos(pi u)), u = (s - s0) / (s1 - s0) clipped to [0, 1]: w0 before s0, w1 after s1.

    Parameters
    ----------
    s : float or ndarray
        Path length(s), in um
    s0, s1 : float
        Start and end of the taper, in um
    w0, w1 : float
        Widths before and after the taper, in um

    Returns
    -------
    w : float or ndarray
        Width at s, in um
    '''
    u = np.clip((np.asarray(s, float) - s0) / (s1 - s0), 0.0, 1.0)
    return w0 + (w1 - w0) * (0.5 - 0.5 * np.cos(np.pi * u))


def cosine_tapers(*tapers, width=3.4):
    ''' Width function made of raised-cosine tapers.

    Each taper (s0, s1, w1) goes from the width reached so far (width at the start) to w1 between s0 and s1, constant in
    between. Example: cosine_tapers((1000, 1500, 5.0), (3000, 3500, 3.4)) widens from 3.4 to 5 um over s = 1000 to 1500
    and narrows back over 3000 to 3500. Use it as the width of Circuit.add_path, paths_to_circuit or save_gds; a taper on
    one straight piece becomes one segment with a user taper in the RSoft file.

    Parameters
    ----------
    *tapers : tuple of float
        (s0, s1, w1) per taper: start and end path length and the width reached, in um
    width : float
        Width before the first taper, in um

    Returns
    -------
    f : callable
        Width as a function of the path length s (um), vectorized

    Raises
    ------
    ValueError
        Overlapping tapers, or a taper with s1 <= s0
    '''
    tapers = sorted(tapers)
    for a, b in zip(tapers[:-1], tapers[1:]):
        if a[1] > b[0]:
            raise ValueError(f"The tapers {a[:2]} and {b[:2]} overlap")
    if any(t[1] <= t[0] for t in tapers):
        raise ValueError("Every taper needs s1 > s0")

    def f(s):
        s = np.asarray(s, float)
        w, previous = np.full(s.shape, float(width)), float(width)
        for s0, s1, w1 in tapers:
            w = np.where(s >= s0, raised_cosine(s, s0, s1, previous, w1), w)
            previous = float(w1)
        return w
    return f