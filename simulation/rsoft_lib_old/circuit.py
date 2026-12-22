''' RSoft circuits: structures as RSoft CAD (.ind) files, exportable to GDS with RSoft's own export.

A circuit is a list of RSoft segments (straight lines, tapers and circular arcs) and pathways through them, with a
launch field and power and phase monitors per pathway. Paths and widths can come from rsoft_lib.geometry (add_path,
paths_to_circuit fit them with lines and arcs) or be built piece by piece (add_route). The file is written with the
symbols, materials and numerical settings of a BeamPROP run and read back with RSoft's own parser. rsoft_lib.gds has
an independent GDS reader and writer.

Contents
--------
Global parameters
    DEFAULT_MODE_FILE, MAX_PATHWAY_SEGMENTS, materials, PROFILES (user-taper expressions)
File text
    _material_block, _segment_text, _ind_text, _write_ind
Arcs
    arc_end_point, fit_path (x, z, phi -> lines and free arcs)
APD tables
    read_apd_tables, apd_pieces (achromatic-phase-delay designs as route pieces)
Circuit
    Segment, Pathway (the records), Circuit: line, arc, free_arc, add_path, add_pathway, segment, pathway,
    pathway_segments, path_length, extent, write, export, plot; builders add_route, add_sidestep, add_sbend,
    add_delay_arm, add_apd, add_mmi, add_tapered_arm
Any path
    paths_to_circuit (x, z, phi, width -> a circuit with one pathway per path)
Devices
    mzi (an unbalanced Mach-Zehnder with MMIs), radiation_witness (the first P-03 layouts)
Run helpers
    pathway_file_symbols (the symbols to set per run), ind2gds (RSoft's GDS export)
'''


import re
import subprocess
import warnings
from pathlib import Path

import numpy as np

from . import _env
from .geometry import delay_arm_parameters, euler_sbend, eval_width, parallel_path, path_list, sbend_lengths


# --------------------------------------------------------------------------- #
# Global parameters
# --------------------------------------------------------------------------- #
# Defaults of the RSoft files (Circuit.write, gds_to_ind). Edit them here, or override them in the call.
# Launch field and monitor file given to every pathway (a mode file from the neff table), and the most segments RSoft
# accepts in one pathway
DEFAULT_MODE_FILE = r"D:\DATA\ETL_PIC\simulation\rsoft_lib\StraightWaveguide_neff_table\StraightWaveguide_Wav1p550_Width3p400_ex.m00"
MAX_PATHWAY_SEGMENTS = 200                       # RSoft rejects a pathway with more segments ("Maximum pathway length exceeded")
# Materials: the cladding is the library material, the core has its refractive index times CORE_INDEX_FACTOR
CLADDING_MATERIAL = "SiO2"                          # background material (cladding)
CORE_MATERIAL = "DopedSiO2"                         # default material (core)
CORE_INDEX_FACTOR = "Contrast"                      # core index = CORE_INDEX_FACTOR x library index (Contrast is a symbol)
MATERIAL_NK_FILE = r"<rsoftmat>\\SiO2_nk.dat"       # refractive index library file (n, k versus wavelength)
# Everything else in a material block (dispersion, electro-, thermo- and stress-optic data of the SiO2 library entry)
MATERIAL_TEMPLATE = """material {number}
\tname = {name}
\torigin = Path=/RSoft/Dielectrics/SiO2 Date=03/25/2022 Time=10:00
\tcomment = Lambda_Min=0.2, Lambda_Max=3.37, Src=J.Opt.Soc.Am/Vol-55/pp-1205
\toptical
\t\tni = {scale}userimag("{nk_file}",free_space_wavelength)
\t\tnr = {scale}userreal("{nk_file}",free_space_wavelength)
\tend optical
\tepsinf = 1
\tnum_dsp = 3
\tdelta_1 = 5873.621094
\ta_1 = 1
\tb_1 = 0
\tc_1 = 8437.094835
\tdelta_2 = 1191.892625
\ta_2 = 1
\tb_2 = 0
\tc_2 = 2921.716498
\tdelta_3 = 0.3622641
\ta_3 = 1
\tb_3 = 0
\tc_3 = 0.4036462
\telectro_optic
\t\teps_xx = 3.8
\t\teps_yy = 3.8
\t\teps_zz = 3.8
\tend electro_optic
\tthermo_optic
\t\tkappa_xx = 1.38*1e-6
\t\tkappa_yy = 1.38*1e-6
\t\tkappa_zz = 1.38*1e-6
\t\tr = 1e-05
\tend thermo_optic
\tstress_optic
\t\tE = 76.7
\t\talpha = 5.4e-07
\t\tnu = 0.186
\t\tp1 = 0.16
\t\tp2 = 0.27
\tend stress_optic
\tsemiconductor
\t\telem_matfile = Oxide.mat
\t\treg_regtype = oxide
\tend semiconductor
end material
"""
# User taper profiles: f(z) goes from 0 to 1 along a segment (z from 0 to 1, the cosine in degrees), and the width is
# begin.width + (end.width - begin.width) * f(z). "cosine" is the raised cosine of your Taper.ind example.
PROFILES = {"cosine": "0.5 - 0.5*cos(180*z)"}


# --------------------------------------------------------------------------- #
# File text
# --------------------------------------------------------------------------- #


def _material_block(number, name, index_factor=None):
    ''' Material block of the .ind file.

    Parameters
    ----------
    number : int
        Material number in the file
    name : str
        Material name
    index_factor : str or None
        Factor applied to the library index (the core: CORE_INDEX_FACTOR); None for the library index itself

    Returns
    -------
    text : str
        The material block, from MATERIAL_TEMPLATE with MATERIAL_NK_FILE as the index library
    '''
    return MATERIAL_TEMPLATE.format(number=number, name=name, nk_file=MATERIAL_NK_FILE,
                                    scale=f"{index_factor}*" if index_factor else "")


def _segment_text(n, kind, A, B, wa, wb, width, extended=False, user_taper=None, free_arc=None):
    ''' Text of one RSoft segment.

    Widths are written only where they differ from the default width symbol. A width change is a user taper if user_taper
    is given, otherwise linear.

    Parameters
    ----------
    n : int
        Segment number
    kind : str
        "line" or "arc"
    A, B : tuple of float
        Begin and end points (x, z), in um
    wa, wb : float
        Widths at A and B, in um
    width : float
        The file's default width, in um
    extended : bool
        Write extended = 1 (width measured across the segment)
    user_taper : int or None
        Number k of a user_taper block (width_taper = TAPER_USER_k)
    free_arc : tuple or None
        (radius, initial heading, final heading) of an arc written as ARC_FREE (degrees from +z toward +x); None writes an
        arc tangent to z at A (ARC_IANGLE, arc_iangle = 0)

    Returns
    -------
    text : str
        The segment block
    '''
    lines = [f"segment {n}"]
    if extended:
        lines.append("\textended = 1")
    if kind == "arc" and free_arc is not None:               # (radius, initial heading, final heading): A is where it starts, B where it ends
        lines += ["\tposition_taper = TAPER_ARC", "\tarc_type = ARC_FREE", f"\tarc_radius = {free_arc[0]:.10g}",
                  f"\tarc_iangle = {free_arc[1]:.10g}", f"\tarc_fangle = {free_arc[2]:.10g}"]
    elif kind == "arc":
        lines += ["\tposition_taper = TAPER_ARC", "\tarc_type = ARC_IANGLE", "\tarc_iangle = 0"]
    lines += [f"\tbegin.x = {A[0]:.6f}", f"\tbegin.z = {A[1]:.6f}", f"\tend.x = {B[0]:.6f}", f"\tend.z = {B[1]:.6f}"]
    if user_taper is not None:
        lines.append(f"\twidth_taper = TAPER_USER_{user_taper}")
    if user_taper is not None or abs(wa - width) > 1e-3 or abs(wb - width) > 1e-3:
        if user_taper is None and abs(wa - wb) > 1e-3:
            lines.append("\twidth_taper = TAPER_LINEAR")
        lines += [f"\tbegin.width = {wa:.6f}", f"\tend.width = {wb:.6f}"]
    lines.append("end segment\n")
    return "\n".join(lines)


def _ind_text(segments, pathways, launch_x, xmin, xmax, width, height, Padding, PML_width, Contrast, Grid_Size, Grid_Edge, Step_z,
              pade_order, wavelength, core_material, cladding_material, write_materials, launch_files, monitor_files,
              launch_pathways=None, user_tapers=()):
    ''' Text of a BeamPROP .ind file.

    Symbols, materials, user tapers, segments, pathways, monitors (a power and a phase monitor per pathway) and launch
    fields. The numerical settings become symbols, so a run can change them (run_scan, run_sim).

    Parameters
    ----------
    segments : list of str
        Text of every segment (_segment_text)
    pathways : list of list of int
        Segment numbers of every pathway
    launch_x : list of float
        x of the start of every pathway (where its launch field goes), in um
    xmin, xmax : float
        x extent of the circuit including widths, in um (the domain is this extent plus Padding)
    width, height : float
        Default waveguide width and height, in um
    Padding, PML_width, Contrast, Grid_Size, Grid_Edge, Step_z, pade_order, wavelength
        Numerical settings and the core index contrast (see Circuit.write)
    core_material, cladding_material : str
        Material names
    write_materials : bool
        Include the material blocks
    launch_files, monitor_files : list of str
        Mode file of every pathway, written as Launch_filename_k and Monitor_filename_k
    launch_pathways : list of int or None
        Pathways (from 1) that get a launch field (None: all)
    user_tapers : sequence of str
        Text of the user_taper blocks

    Returns
    -------
    text : str
        The whole file, with LF line ends
    '''
    n = len(pathways)
    esc = lambda s: str(s).replace("\\", "\\\\")
    symbols = {
        "Contrast": Contrast, "Grid_Edge": Grid_Edge, "Grid_Size": Grid_Size, "PML_width": PML_width, "Padding": Padding,
        "Step_z": Step_z, "Circuit_xmin": f"{xmin:.6f}", "Circuit_xmax": f"{xmax:.6f}",
        "alpha": 0, "background_alpha": "nimag($background_material)", "background_index": "nreal($background_material)",
        "background_material": cladding_material, "bc_type": "BC_PML",
        "boundary_max": "Circuit_xmax+Padding", "boundary_max_y": "(height/2+Padding)",
        "boundary_min": "Circuit_xmin-Padding", "boundary_min_y": "-(height/2+Padding)",
        "cad_aspectratio_y": 1, "default_material": core_material, "delta": 0.1, "dimension": 3, "eim": 0,
        "free_space_wavelength": wavelength, "grid_edge_factor_x": "Grid_Edge", "grid_edge_factor_y": "Grid_Edge",
        "grid_nonuniform": 1, "grid_size": "Grid_Size", "grid_size_y": "Grid_Size", "height": height,
        "k0": "(2*pi)/free_space_wavelength", "launch_align_file": 1, "launch_file": "$Launch_filename_1",
        "launch_file_explicit": 1, "launch_normalization": 2, "launch_position": 0, "launch_position_y": 0,
        "launch_tilt": 1, "launch_type": "LAUNCH_FILE", "monitor_file_explicit": 1, "pade_order": pade_order,
        "pade_order_warning_3d": 0, "pml_width_x": "PML_width", "pml_width_y": "PML_width", "sim_tool": "ST_BEAMPROP",
        "slice_display_mode": "DISPLAY_CONTOURMAPXZ", "slice_output_format": "OUTPUT_AMP_PHASE", "step_size": "Step_z",
        "structure": "STRUCT_CHANNEL", "vector": 1, "width": f"{width:.6f}".rstrip("0").rstrip("."),
    }
    for k in range(n):
        symbols[f"Launch_filename_{k + 1}"] = esc(launch_files[k])
        symbols[f"Monitor_filename_{k + 1}"] = esc(monitor_files[k])
    text = "\n" + "\n".join(f"{k} = {v}" for k, v in sorted(symbols.items())) + "\n\n\n"
    if write_materials:
        text += _material_block(1, core_material, CORE_INDEX_FACTOR) + "\n" + _material_block(2, cladding_material) + "\n\n"
    for block in user_tapers:
        text += block + "\n\n"
    text += "\n".join(segments) + "\n"
    for k, numbers in enumerate(pathways, start=1):
        text += f"pathway {k}\n" + "".join(f"\t{s}\n" for s in numbers) + "end pathway\n\n"
    text += "\n"
    for k in range(1, n + 1):
        for j, kind in enumerate(("POWER", "PHASE")):
            text += (f"monitor {2 * k - 1 + j}\n\tpathway = {k}\n\tmonitor_type = MONITOR_FILE_{kind}\n\tmonitor_tilt = 1\n"
                     f"\tmonitor_component = COMPONENT_BOTH\n\tmonitor_file = $Monitor_filename_{k}\nend monitor\n\n")
    text += "\n"
    launched = range(1, n + 1) if launch_pathways is None else launch_pathways
    for number, k in enumerate(launched, start=1):        # launch_position is the lateral position (x) of the field: the start of its pathway
        text += (f"launch_field {number}\n\tlaunch_pathway = {k}\n\tlaunch_type = LAUNCH_FILE\n\tlaunch_tilt = 1\n"
                 f"\tlaunch_normalization = 2\n\tlaunch_align_file = 1\n\tlaunch_position = {launch_x[k - 1]:.6f}\n"
                 f"\tlaunch_position_y = 0\n\tlaunch_file = $Launch_filename_{k}\nend launch_field\n\n")
    return text


def _write_ind(ind_path, text, validate=True):
    ''' Write an .ind file and check it with RSoft's own parser.

    The file is written with CRLF line ends. If validate and RSoft's Python tools are installed, it is read back with
    rstools.RSoftCircuit.read (1 = read, 0 = failed), so a syntax error or a limit such as the pathway length shows up in
    Python rather than when the file is opened in the CAD.

    Parameters
    ----------
    ind_path : str or Path
        File to write
    text : str
        File text (_ind_text)
    validate : bool
        Read the file back with RSoft's parser

    Raises
    ------
    RuntimeError
        RSoft's parser could not read the file
    '''
    with open(ind_path, "w", newline="") as f:
        f.write(text.replace("\n", "\r\n"))
    if validate and _env.RSoftCircuit is not None and not _env.RSoftCircuit().read(str(ind_path)):
        raise RuntimeError(f"RSoft could not read {ind_path} (RSoftCircuit.read returned 0): the file has a syntax error or exceeds a limit, "
                           f"for example a pathway with more than {MAX_PATHWAY_SEGMENTS} segments. Open it in RSoft CAD for the message, "
                           f"or pass validate=False to skip this check.")


# --------------------------------------------------------------------------- #
# Arcs
# --------------------------------------------------------------------------- #


def arc_end_point(begin, radius, iangle, fangle):
    ''' End point of an RSoft free arc (arc_type = ARC_FREE).

    The arc starts at begin with heading iangle and ends with heading fangle, on a circle of the given radius; it turns
    toward +x when fangle > iangle and toward -x otherwise. Checked against the polygons RSoft exports for three arcs.

    Parameters
    ----------
    begin : tuple of float
        Start point (x, z), in um
    radius : float
        Arc radius, in um
    iangle, fangle : float
        Initial and final heading, in degrees from +z toward +x

    Returns
    -------
    end : ndarray
        End point (x, z), in um
    '''
    p0, p1 = np.radians(iangle), np.radians(fangle)
    sign = np.sign(fangle - iangle)
    return np.asarray(begin, float) + sign * radius * np.array([np.cos(p0) - np.cos(p1), np.sin(p1) - np.sin(p0)])


def fit_path(x, z, phi=None, tol=5e-3, min_run=5):
    ''' Straight lines and circular arcs (RSoft free arcs) that follow a path.

    Constant-curvature stretches (circular arcs, the plateau of an Euler bend) and straight stretches become exact
    primitives. A stretch whose curvature changes (the clothoid ramps of an Euler bend) is approximated by arcs that follow
    the heading of the path: each starts at a point of the path with the heading there, ends with the heading at its last
    point, and is as long as the path stays within tol of it.

    Parameters
    ----------
    x, z : ndarray
        Path points, in um
    phi : ndarray or None
        Tangent angle from +z toward +x, in rad (None: computed from x and z)
    tol : float
        Largest distance between the path and the fitted pieces, in um
    min_run : int
        Fewest samples of a constant-curvature stretch

    Returns
    -------
    pieces : list of dict
        kind "line" (begin, end) or "arc" (begin, end, radius, iangle, fangle in degrees), each with i and j (the path
        indices it spans) and deviation (its largest distance from the path, in um)
    '''
    x, z = np.asarray(x, float), np.asarray(z, float)
    P = np.column_stack([x, z])
    N = len(x)
    phi = np.arctan2(np.gradient(x), np.gradient(z)) if phi is None else np.unwrap(np.asarray(phi, float))
    ds = np.hypot(np.diff(x), np.diff(z))
    s = np.r_[0.0, np.cumsum(ds)]
    kappa = np.diff(phi) / ds                                         # curvature of every interval

    def arc_from(i, j):
        """The arc that starts at point i with its heading and turns by the heading change to point j."""
        dphi = phi[j] - phi[i]
        radius = float(np.hypot(*(P[j] - P[i]))) / (2 * np.sin(abs(dphi) / 2))      # from the chord: exact for a circular arc
        end = arc_end_point(P[i], radius, np.degrees(phi[i]), np.degrees(phi[j]))
        sign = np.sign(dphi)
        n0 = np.array([np.cos(phi[i]), -np.sin(phi[i])]) * sign
        center = P[i] + radius * n0
        deviation = np.abs(np.hypot(*(P[i:j + 1] - center).T) - radius).max()
        return radius, end, max(deviation, float(np.hypot(*(end - P[j]))))

    def line_error(i, j):
        d = P[j] - P[i]
        rel = P[i:j + 1] - P[i]
        return np.abs(rel[:, 0] * d[1] - rel[:, 1] * d[0]).max() / np.hypot(*d)

    def piece(i, j):
        if abs(phi[j] - phi[i]) < 1e-9:
            return ("line", i, j, None) if line_error(i, j) <= tol else None
        radius, end, err = arc_from(i, j)
        return ("arc", i, j, radius) if err <= tol else None

    # constant-curvature runs (exact), then arc-spline pieces for the rest
    runs, k = [], 0
    while k < N - 1:
        ref = kappa[k]
        m = k
        while m + 1 < N - 1 and abs(kappa[m + 1] - ref) <= 1e-5 * abs(ref) + 1e-9:
            m += 1
        if m - k + 1 >= min_run:
            runs.append((k, m + 1))                                    # point indices k .. m + 1
            k = m + 1
        else:
            k += 1
    pieces, i = [], 0

    def spline(a, b):                                                  # arcs along the points a .. b whose curvature changes
        out, i = [], a
        while i < b:
            lo, step = i + 1, 1
            while lo + step <= b and piece(i, lo + step) is not None:
                lo += step
                step *= 2
            hi = min(lo + step, b)
            while hi - lo > 1:                                         # the longest ok piece lies between lo and hi
                mid = (lo + hi) // 2
                if piece(i, mid) is not None:
                    lo = mid
                else:
                    hi = mid
            if hi == b and lo < b and piece(i, b) is not None:
                lo = b
            out.append((i, lo))
            i = lo
        return out

    for a, b in runs:
        if a > i:
            pieces += spline(i, a)
        pieces.append((a, b))
        i = b
    if i < N - 1:
        pieces += spline(i, N - 1)
    prims = []
    for a, b in pieces:
        if abs(phi[b] - phi[a]) < 1e-9:
            prims.append(dict(kind="line", begin=P[a], end=P[b], i=a, j=b, deviation=float(line_error(a, b))))
        else:
            radius, end, err = arc_from(a, b)
            prims.append(dict(kind="arc", begin=P[a], end=end, radius=float(radius), iangle=float(np.degrees(phi[a])),
                              fangle=float(np.degrees(phi[b])), i=a, j=b, deviation=float(err)))
    return prims


# --------------------------------------------------------------------------- #
# Circuit
# --------------------------------------------------------------------------- #


_APD_PROFILES = {"raised_cosine": "cosine", "cosine": "cosine", "linear": None}


def read_apd_tables(sections_csv, tapers_csv):
    ''' Read an achromatic-phase-delay design from its two tables.

    Taper i joins section i - 1 and section i; taper 0 starts from the access guide and the last returns to it, so there
    is one more taper than sections. A raised-cosine profile is w0 + (w1 - w0) (0.5 - 0.5 cos(pi s)), the profile of the
    APD phase model and of Circuit.line(profile="cosine").

    Parameters
    ----------
    sections_csv : str
        CSV with columns section, length_um, top_width_um, bottom_width_um
    tapers_csv : str
        CSV with columns boundary, taper_length_um, profile (raised_cosine or linear), top_from_um, top_to_um,
        bot_from_um, bot_to_um

    Returns
    -------
    apd : dict
        sections [(length, top width, bottom width)], tapers [(length, profile)], guide_width (the access guide) and
        length (sections + tapers), in um

    Raises
    ------
    ValueError
        The number of tapers is not one more than the sections, a profile is unknown, or a taper's widths disagree with
        the sections or the access guide
    '''
    import csv

    def rows(path):
        with open(path, newline="") as f:
            return [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]

    secs = sorted(rows(sections_csv), key=lambda r: int(r["section"]))
    taps = sorted(rows(tapers_csv), key=lambda r: int(r["boundary"]))
    sections = [(float(r["length_um"]), float(r["top_width_um"]), float(r["bottom_width_um"])) for r in secs]
    if len(taps) != len(sections) + 1:
        raise ValueError(f"{len(sections)} sections need {len(sections) + 1} tapers, the table has {len(taps)}")
    guide = float(taps[0]["top_from_um"])
    top = [guide] + [s[1] for s in sections] + [guide]
    bot = [guide] + [s[2] for s in sections] + [guide]
    problems, tapers = [], []
    for i, r in enumerate(taps):
        profile = r["profile"].lower()
        if profile not in _APD_PROFILES:
            raise ValueError(f"Taper {i}: unknown profile {r['profile']!r} (raised_cosine or linear)")
        want = (top[i], top[i + 1], bot[i], bot[i + 1])
        got = tuple(float(r[k]) for k in ("top_from_um", "top_to_um", "bot_from_um", "bot_to_um"))
        if any(abs(a - b) > 1e-6 for a, b in zip(want, got)):
            problems.append(f"taper {i}: table {got}, sections give {want}")
        tapers.append((float(r["taper_length_um"]), _APD_PROFILES[profile]))
    if problems:
        raise ValueError("The taper table disagrees with the sections: " + "; ".join(problems))
    return dict(sections=sections, tapers=tapers, guide_width=guide,
                length=float(sum(s[0] for s in sections) + sum(t[0] for t in tapers)))


def apd_pieces(apd, arm, path_offset=0.0):
    ''' One arm of an achromatic phase delay as pieces for Circuit.add_route.

    Taper, section, taper, ..., taper back to the access guide, starting at the access-guide width. Use as
    c.add_route(x, z, heading, apd_pieces(apd, "top"), width=apd["guide_width"]).

    Parameters
    ----------
    apd : dict
        The design (read_apd_tables)
    arm : str
        "top" or "bottom"
    path_offset : float
        Extra access-width guide at the end of this arm, in um (give it to the arm that gets the extra path)

    Returns
    -------
    pieces : list of tuple
        ("taper", length, width, profile) and ("line", length, width) pieces

    Raises
    ------
    ValueError
        arm is not "top" or "bottom"
    '''
    if arm not in ("top", "bottom"):
        raise ValueError('arm is "top" or "bottom"')
    col = 1 if arm == "top" else 2
    widths = [apd["guide_width"]] + [s[col] for s in apd["sections"]] + [apd["guide_width"]]
    pieces = []
    for i, (taper_length, profile) in enumerate(apd["tapers"]):
        if taper_length > 0:
            pieces.append(("taper", taper_length, widths[i + 1], profile))
        if i < len(apd["sections"]):
            pieces.append(("line", apd["sections"][i][0], widths[i + 1]))
    if path_offset > 0:
        pieces.append(("line", path_offset, apd["guide_width"]))
    return pieces


def read_apd_elements(csv_path, tol=1e-4):
    ''' Read an achromatic phase delay given as a list of elements per arm, each arm with its own lengths.

    The file has comment lines starting with "#" (kept as the header), then the columns arm, element, kind, start_um,
    end_um, length_um, width_start_um, width_end_um, taper_profile; one row per element, in order along each arm from
    the input plane. kind is "taper" or "straight"; taper_profile is "raised_cosine" (w0 + (w1 - w0)(1 - cos(pi z/L))/2)
    or "linear" ("-" for straights). Widths are taken as in the file (as simulated, without mask bias).

    Each arm is checked: its elements in order, each starting where the previous one ends, starts at 0, lengths equal to
    end - start, each width starting where the previous one ends, straights at constant width.

    Parameters
    ----------
    csv_path : str
        The element table
    tol : float
        Tolerance of the checks, in um

    Returns
    -------
    apd : dict
        arms (dict "top"/"bottom" -> list of element dicts with kind, start, end, length, w0, w1, profile),
        guide_width (the width at both ends of the arms), length (dict per arm: its total length), header (the
        comment lines, without "#")

    Raises
    ------
    ValueError
        A missing arm, an unknown kind or profile, a gap or overlap between elements, a width jump, a straight that
        changes width, or arms that start or end at different widths
    '''
    import csv as _csv
    header, rows = [], []
    with open(csv_path, newline="") as f:
        lines = [ln for ln in f]
    body = []
    for ln in lines:
        if ln.lstrip().startswith("#"):
            header.append(ln.lstrip()[1:].strip())
        elif ln.strip():
            body.append(ln)
    for r in _csv.DictReader(body):
        rows.append({k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in r.items()})
    arms = {}
    for r in rows:
        arm = r["arm"].lower()
        kind = r["kind"].lower()
        if kind not in ("taper", "straight"):
            raise ValueError(f"{csv_path}: {arm} element {r['element']}: unknown kind {r['kind']!r}")
        prof = r.get("taper_profile", "-").lower()
        if kind == "taper":
            if prof in ("raised_cosine", "cosine"):
                prof = "cosine"
            elif prof in ("linear", "-", ""):
                prof = None
            else:
                raise ValueError(f"{csv_path}: {arm} element {r['element']}: unknown taper profile {r['taper_profile']!r}")
        else:
            prof = None
        arms.setdefault(arm, []).append(dict(element=int(r["element"]), kind=kind, start=float(r["start_um"]),
                                             end=float(r["end_um"]), length=float(r["length_um"]),
                                             w0=float(r["width_start_um"]), w1=float(r["width_end_um"]), profile=prof))
    for name in ("top", "bottom"):
        if name not in arms:
            raise ValueError(f"{csv_path}: no {name} arm")
    for name, els in arms.items():
        els.sort(key=lambda e: e["element"])
        if abs(els[0]["start"]) > tol:
            raise ValueError(f"{csv_path}: the {name} arm starts at {els[0]['start']:g} um, not 0")
        for i, e in enumerate(els):
            if abs(e["end"] - e["start"] - e["length"]) > tol:
                raise ValueError(f"{csv_path}: {name} element {e['element']}: length {e['length']:g} is not end - start")
            if e["kind"] == "straight" and abs(e["w1"] - e["w0"]) > tol:
                raise ValueError(f"{csv_path}: {name} element {e['element']}: a straight changes width")
            if i:
                p = els[i - 1]
                if abs(e["start"] - p["end"]) > tol:
                    raise ValueError(f"{csv_path}: {name} element {e['element']} starts at {e['start']:g} um, "
                                     f"element {p['element']} ends at {p['end']:g} um")
                if abs(e["w0"] - p["w1"]) > tol:
                    raise ValueError(f"{csv_path}: {name} element {e['element']} starts at width {e['w0']:g} um, "
                                     f"element {p['element']} ends at {p['w1']:g} um")
    ends = {(round(els[0]["w0"], 6), round(els[-1]["w1"], 6)) for els in arms.values()}
    widths = {w for pair in ends for w in pair}
    if len(widths) != 1:
        raise ValueError(f"{csv_path}: the arms do not start and end at one access width ({sorted(widths)})")
    return dict(arms=arms, guide_width=widths.pop(), length={k: v[-1]["end"] for k, v in arms.items()}, header=header)


def apd_element_pieces(apd, arm, width_bias=0.0):
    ''' One arm of an element-table APD (read_apd_elements) as pieces for Circuit.add_route.

    Use as c.add_route(x, z, heading, apd_element_pieces(apd, "top"), width=apd["guide_width"] + width_bias).

    Parameters
    ----------
    apd : dict
        The design (read_apd_elements)
    arm : str
        "top" or "bottom"
    width_bias : float
        Added to every width (the mask bias), in um

    Returns
    -------
    pieces : list of tuple
        ("taper", length, width, profile) and ("line", length, width) pieces
    '''
    if arm not in apd["arms"]:
        raise ValueError('arm is "top" or "bottom"')
    pieces = []
    for e in apd["arms"][arm]:
        if e["kind"] == "taper":
            pieces.append(("taper", e["length"], e["w1"] + width_bias, e["profile"]))
        else:
            pieces.append(("line", e["length"], e["w0"] + width_bias))
    return pieces


class _Record(dict):
    ''' A dict whose keys can also be read as attributes: r.start is r["start"].
    '''

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


class Segment(_Record):
    ''' A segment of a Circuit.

    Keys (also attributes): number (its RSoft segment number, from 1), kind ("line" or "arc"), A and B (begin and end
    (x, z) as written, in um; an arc tangent to z at its far end is written backward), wa and wb (widths at A and B, in
    um), extended (written as RSoft's Extended type), taper (user-taper number or None), and for a free arc free =
    (radius, initial heading, final heading).
    '''


class Pathway(_Record):
    ''' A pathway of a Circuit.

    Keys (also attributes): number (its RSoft pathway number, from 1), segments (the segment numbers in route order),
    launch (True if it has a launch field), start and end ((x, z) where the guide begins and ends, as drawn, including bend
    offsets, in um).
    '''


class Circuit:
    ''' Segments and pathways of an RSoft circuit.

    Segments are added with line, arc, free_arc and the builders, and are numbered in the order they are added. A
    pathway is a list of segment numbers; it gets a power and a phase monitor, and a launch field if launch=True.

    Segment types: a z-axis segment keeps its width along x, so a straight tilted by an angle a is only width * cos(a)
    wide across itself, and arcs are distorted at steep headings (at 40 degrees the CAD measured the full width).
    An extended segment measures its width across itself at any heading; RSoft fractures its curves into polygons at the
    CAD's Import/Export Resolution, so set that fine (e.g. 0.001 um).

    Parameters
    ----------
    width : float
        Default waveguide width, in um
    height : float
        Waveguide height, in um
    orientation : str
        "z": only segments created with extended=True are extended; "extended": every segment is (see the orientation
        property)

    Attributes
    ----------
    segments : list of Segment
        Segment number n is segments[n - 1] (or segment(n))
    pathways : list of Pathway
        Pathway number k is pathways[k - 1] (or pathway(k))
    width, height : float
        Default waveguide width and height, in um
    '''

    def __init__(self, width=3.4, height=3.4, orientation="z"):
        self.width, self.height = width, height              # default waveguide width and height (um)
        self.segments = []                                  # Segment records, number = index + 1
        self.pathways = []                                  # Pathway records, number = index + 1
        self._tapers = []                                   # (expression, length) of the user tapers, number = index + 1
        self._orientation = "z"
        self.orientation = orientation

    @property
    def orientation(self):
        ''' Segment type the circuit writes: "extended" or "z".

        "extended": every segment is written as RSoft's Extended type, and setting the orientation to "extended" marks all
        existing segments extended. "z": only segments created with extended=True are; setting it back to "z" leaves existing
        segments as they are. Each segment's extended value is what is written.

        Raises
        ------
        ValueError
            A value other than "extended" or "z" (when set)
        '''
        return self._orientation

    @orientation.setter
    def orientation(self, value):
        if value not in ("extended", "z"):
            raise ValueError("orientation is 'extended' or 'z'")
        self._orientation = value
        if value == "extended":
            for s in self.segments:
                s["extended"] = True

    # ---- segments
    def line(self, begin, end, width=None, profile=None, extended=False):
        ''' Straight segment, with a constant width or a width taper.

        Parameters
        ----------
        begin, end : tuple of float
            Begin and end points (x, z), in um
        width : float, tuple of float or None
            Width, or (width at begin, width at end) for a taper, in um (None: the circuit's width)
        profile : str or None
            How a taper's width changes: None (linear), "cosine" (raised cosine), or an expression in z (0 to 1) that goes
            from 0 to 1; written as a user taper
        extended : bool
            Write it as an extended segment (always so in an "extended" circuit)

        Returns
        -------
        number : int
            Segment number
        '''
        wa, wb = (self.width, self.width) if width is None else (width, width) if np.ndim(width) == 0 else tuple(width)
        taper = None
        if profile is not None and wa != wb:
            expression = PROFILES.get(profile, profile)
            length = float(np.hypot(end[0] - begin[0], end[1] - begin[1]))
            if (expression, length) not in self._tapers:
                self._tapers.append((expression, length))
            taper = self._tapers.index((expression, length)) + 1
        self.segments.append(Segment(number=len(self.segments) + 1, kind="line", A=tuple(map(float, begin)), B=tuple(map(float, end)),
                                     wa=float(wa), wb=float(wb), extended=bool(extended) or self._orientation == "extended", taper=taper))
        return len(self.segments)

    def arc(self, begin, end, width=None, extended=False):
        ''' Circular arc tangent to z at begin (RSoft's arc_iangle = 0).

        An arc tangent to z at its far end is given backward: begin at that end.

        Parameters
        ----------
        begin, end : tuple of float
            Points (x, z), in um; the arc is tangent to z at begin
        width : float or None
            Width, in um (None: the circuit's width)
        extended : bool
            Write it as an extended segment (always so in an "extended" circuit)

        Returns
        -------
        number : int
            Segment number
        '''
        w = self.width if width is None else width
        self.segments.append(Segment(number=len(self.segments) + 1, kind="arc", A=tuple(map(float, begin)), B=tuple(map(float, end)),
                                     wa=float(w), wb=float(w), extended=bool(extended) or self._orientation == "extended", taper=None))
        return len(self.segments)

    def free_arc(self, begin, radius, iangle, fangle, width=None, extended=False):
        ''' Circular arc between two headings, written as ARC_FREE.

        It turns toward +x if fangle > iangle, toward -x otherwise.

        Parameters
        ----------
        begin : tuple of float
            Start point (x, z), in um
        radius : float
            Arc radius, in um
        iangle, fangle : float
            Initial and final heading, in degrees from +z toward +x
        width : float, tuple of float or None
            Width, or (width at begin, width at end), in um (None: the circuit's width)
        extended : bool
            Write it as an extended segment (always so in an "extended" circuit)

        Returns
        -------
        number : int
            Segment number
        end : ndarray
            End point (x, z), in um; start the next piece there to keep the path smooth
        '''
        end = arc_end_point(begin, radius, iangle, fangle)
        wa, wb = (self.width, self.width) if width is None else (width, width) if np.ndim(width) == 0 else tuple(width)
        self.segments.append(Segment(number=len(self.segments) + 1, kind="arc", A=tuple(map(float, begin)), B=tuple(map(float, end)),
                                     wa=float(wa), wb=float(wb), extended=bool(extended) or self._orientation == "extended", taper=None,
                                     free=(float(radius), float(iangle), float(fangle))))
        return len(self.segments), end

    def add_path(self, x, z, phi=None, width=None, tol=5e-3, width_tol=5e-3, extended_ends=False):
        ''' Add a path as straight lines and circular arcs (see fit_path).

        Exact for constant-curvature parts; where the curvature changes, arcs follow the heading of the path to within tol.
        A changing width is followed to within width_tol: a straight piece whose width follows a raised cosine becomes one
        segment with a user taper, otherwise linear tapers (split as needed).

        Parameters
        ----------
        x, z : ndarray
            Path points, in um
        phi : ndarray or None
            Tangent angle from +z toward +x, in rad (None: computed from x and z)
        width : float, ndarray, callable or None
            One width, a width at every point, or a function of the path length s from the start of the path (e.g.
            rlib.cosine_tapers(...)), in um (None: the circuit's width)
        tol : float
            Largest distance between the path and the lines and arcs, in um
        width_tol : float
            Largest width error, in um
        extended_ends : bool
            Write the first and last segments as extended if they are lines

        Returns
        -------
        info : dict
            segments (numbers, in order), n_lines, n_arcs, n_tapers (user tapers), max_gap (largest distance between the end of
            one piece and the start of the next), max_deviation (largest distance between the path and the pieces) and
            max_width_error, in um

        Warns
        -----
        UserWarning
            A width change on an arc (written as a linear taper along the arc; not checked in RSoft)
        '''
        x, z = np.asarray(x, float), np.asarray(z, float)
        # if np.any(np.diff(z) < 0):
        #     raise ValueError("The path turns back toward -z; BeamPROP propagates along +z, so a path must keep increasing in z")
        if width is None:
            w = np.full(len(x), float(self.width))
        elif callable(width):                                          # a function of the path length s
            w = eval_width(width, np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(z)))])
        elif np.ndim(width) == 0:
            w = np.full(len(x), float(width))
        else:
            w = np.asarray(width, float)
        phi_arr = np.arctan2(np.gradient(x), np.gradient(z)) if phi is None else np.unwrap(np.asarray(phi, float))
        # if np.abs(phi_arr).max() > np.pi / 2:
        #     raise ValueError("The path heads more than 90 degrees away from +z")
        pieces = _fit_with_widths(x, z, phi_arr, w, tol, width_tol)
        numbers, n_tapers, arc_taper, werr = [], 0, False, 0.0
        for k, (pr, spec, err) in enumerate(pieces):
            kind, wa, wb = spec
            werr = max(werr, err)
            if pr["kind"] == "line":
                n = self.line(pr["begin"], pr["end"], width=(wa, wb), profile="cosine" if kind == "cosine" else None,
                              extended=extended_ends and k in (0, len(pieces) - 1))
                n_tapers += kind == "cosine"
            else:
                n, _ = self.free_arc(pr["begin"], pr["radius"], pr["iangle"], pr["fangle"], width=(wa, wb))
                arc_taper |= abs(wa - wb) > 1e-3
            numbers.append(n)
        if arc_taper:
            warnings.warn("A width change on an arc is written as a linear taper along the arc; how RSoft interpolates along an arc "
                          "has not been checked.")
        prims = [p for p, _, _ in pieces]
        gap = max((float(np.hypot(*(a["end"] - b["begin"]))) for a, b in zip(prims[:-1], prims[1:])), default=0.0)
        return dict(segments=numbers, n_lines=sum(p["kind"] == "line" for p in prims), n_arcs=sum(p["kind"] == "arc" for p in prims),
                    n_tapers=n_tapers, max_gap=gap, max_deviation=float(max(p["deviation"] for p in prims)), max_width_error=float(werr))

    def add_pathway(self, numbers, launch=False, allow_long=False):
        ''' Add a pathway through the given segments, in order.

        Parameters
        ----------
        numbers : list of int
            Segment numbers, in route order
        launch : bool
            Put a launch field at its start
        allow_long : bool
            Accept more than MAX_PATHWAY_SEGMENTS segments, with a warning (RSoft may then reject the file)

        Returns
        -------
        number : int
            Pathway number; the Pathway (with start and end) is self.pathway(number)

        Raises
        ------
        ValueError
            More than MAX_PATHWAY_SEGMENTS segments and allow_long=False (RSoft's limit: "Maximum pathway length exceeded")

        Warns
        -----
        UserWarning
            More than MAX_PATHWAY_SEGMENTS segments and allow_long=True
        '''
        if len(numbers) > MAX_PATHWAY_SEGMENTS and allow_long:
            warnings.warn(f"The pathway has {len(numbers)} segments; RSoft has accepted at most {MAX_PATHWAY_SEGMENTS} in a pathway, "
                          f"so it may reject the file")
        elif len(numbers) > MAX_PATHWAY_SEGMENTS:
            raise ValueError(f"The pathway has {len(numbers)} segments, but RSoft accepts at most {MAX_PATHWAY_SEGMENTS} in a pathway "
                             f"('Maximum pathway length exceeded'). A larger tol in add_path gives fewer arcs.")
        seg = [self.segments[n - 1] for n in numbers]
        start = min((seg[0]["A"], seg[0]["B"]), key=lambda p: p[1])           # pathways run toward +z: the lower-z end of the first
        end = max((seg[-1]["A"], seg[-1]["B"]), key=lambda p: p[1])            # segment, the higher-z end of the last (arcs can be backward)
        self.pathways.append(Pathway(number=len(self.pathways) + 1, segments=list(numbers), launch=bool(launch),
                                     start=tuple(map(float, start)), end=tuple(map(float, end))))
        return len(self.pathways)

    def segment(self, number):
        ''' Segment with this RSoft segment number.

        Parameters
        ----------
        number : int
            Segment number, from 1, as in the pathways and the .ind

        Returns
        -------
        segment : Segment
            self.segments[number - 1]

        Raises
        ------
        IndexError
            No such segment
        '''
        if not 1 <= number <= len(self.segments):
            raise IndexError(f"No segment {number}: the circuit has segments 1-{len(self.segments)}")
        return self.segments[number - 1]

    def pathway(self, number):
        ''' Pathway with this RSoft pathway number.

        Parameters
        ----------
        number : int
            Pathway number, from 1

        Returns
        -------
        pathway : Pathway
            self.pathways[number - 1]

        Raises
        ------
        IndexError
            No such pathway
        '''
        if not 1 <= number <= len(self.pathways):
            raise IndexError(f"No pathway {number}: the circuit has pathways 1-{len(self.pathways)}")
        return self.pathways[number - 1]

    def pathway_segments(self, number):
        ''' Segments of a pathway, in route order.

        Parameters
        ----------
        number : int
            Pathway number, from 1

        Returns
        -------
        segments : list of Segment
            Its segments, in route order
        '''
        return [self.segment(n) for n in self.pathway(number).segments]

    def path_length(self, numbers):
        ''' Length along a list of segments.

        Straight lengths plus arc lengths (radius times the angle swept), as drawn.

        Parameters
        ----------
        numbers : list of int
            Segment numbers

        Returns
        -------
        length : float
            Length, in um
        '''
        total = 0.0
        for n in numbers:
            s = self.segments[n - 1]
            A, B = np.array(s["A"]), np.array(s["B"])
            if s["kind"] == "line":
                total += float(np.hypot(*(B - A)))
            elif s.get("free"):
                total += s["free"][0] * np.radians(abs(s["free"][2] - s["free"][1]))
            else:                                              # an arc that is tangent to z at A
                rho = ((B - A) ** 2).sum() / (2 * (B[0] - A[0]))
                ra, rb = np.array([-rho, 0.0]), np.array([B[0] - A[0] - rho, B[1] - A[1]])
                total += abs(rho) * float(np.arctan2(abs(ra[0] * rb[1] - ra[1] * rb[0]), ra @ rb))
        return float(total)

    def extent(self):
        ''' Smallest and largest x of the circuit, including the widths.

        Returns
        -------
        xmin, xmax : float
            x extent, in um
        '''
        lo = min(min(self._outline(s, 60)[0][:, 0]) - max(s["wa"], s["wb"]) / 2 for s in self.segments)
        hi = max(max(self._outline(s, 60)[0][:, 0]) + max(s["wa"], s["wb"]) / 2 for s in self.segments)
        return lo, hi

    # ---- the file
    def write(self, ind_path, launch_files=None, monitor_files=None, default_file=DEFAULT_MODE_FILE, height=None, Padding=20.0,
              PML_width=5.0, Contrast=1.02, Grid_Size=0.1, Grid_Edge=0.5, Step_z=0.2, pade_order=4, wavelength=1.55,
              core_material=None, cladding_material=None, write_materials=True, validate=True):
        ''' Write the BeamPROP .ind file.

        Every pathway gets the symbols Launch_filename_k and Monitor_filename_k, a power and a phase monitor, and a launch
        field if it was added with launch=True. The numerical settings are written as symbols.

        Parameters
        ----------
        ind_path : str or Path
            File to write
        launch_files, monitor_files : list of str or None
            Mode file of every pathway (None: default_file for all)
        default_file : str
            Mode file used when launch_files / monitor_files are not given
        height : float or None
            Waveguide height, in um (None: the circuit's height)
        Padding : float
            Space between the circuit and the edges of the domain in x and y, in um
        PML_width : float
            Width of the PML, in um
        Contrast : float
            Core index / cladding index (the core material's index factor)
        Grid_Size, Grid_Edge : float
            Grid step (um) and the grid-edge factor of the nonuniform grid
        Step_z : float
            Propagation step, in um
        pade_order : int
            Pade order of BeamPROP's wide-angle propagation
        wavelength : float
            Free-space wavelength, in um
        core_material, cladding_material : str or None
            Material names (None: CORE_MATERIAL, CLADDING_MATERIAL)
        write_materials : bool
            Include the material blocks
        validate : bool
            Read the file back with RSoft's parser and raise if it fails

        Returns
        -------
        info : dict
            pathways (segments, start_x, launch of each), xmin and xmax (um), n_segments, n_user_tapers

        Raises
        ------
        ValueError
            No pathway, or launch_files / monitor_files not one per pathway
        RuntimeError
            RSoft's parser could not read the file (validate=True)
        '''
        if not self.pathways:
            raise ValueError("The circuit has no pathway: add one with add_pathway")
        n = len(self.pathways)
        launch_files = list(launch_files) if launch_files else [default_file] * n
        monitor_files = list(monitor_files) if monitor_files else [default_file] * n
        if len(launch_files) != n or len(monitor_files) != n:
            raise ValueError(f"{n} pathways, so launch_files and monitor_files need {n} entries each")
        texts = [_segment_text(k, s["kind"], s["A"], s["B"], s["wa"], s["wb"], self.width, s["extended"], s["taper"], s.get("free"))
                 for k, s in enumerate(self.segments, start=1)]
        blocks = [f"user_taper {k}\n\ttype = UF_EXPRESSION\n\texpression = {expression}\n\txpoints = {length:.6g}/Step_z\nend user_taper"
                  for k, (expression, length) in enumerate(self._tapers, start=1)]
        starts = [p["start"][0] for p in self.pathways]                    # launch x: where each pathway begins
        xmin, xmax = self.extent()
        text = _ind_text(texts, [p["segments"] for p in self.pathways], starts, xmin, xmax, self.width,
                         self.height if height is None else height, Padding, PML_width, Contrast, Grid_Size, Grid_Edge, Step_z,
                         pade_order, wavelength, core_material or CORE_MATERIAL, cladding_material or CLADDING_MATERIAL,
                         write_materials, launch_files, monitor_files,
                         launch_pathways=[k for k, p in enumerate(self.pathways, start=1) if p["launch"]], user_tapers=blocks)
        _write_ind(ind_path, text, validate)
        self._domain = dict(padding=float(Padding), pml_width=float(PML_width))
        return dict(pathways=[dict(segments=p["segments"], start_x=x, launch=p["launch"]) for p, x in zip(self.pathways, starts)],
                    xmin=float(xmin), xmax=float(xmax), n_segments=len(self.segments), n_user_tapers=len(self._tapers))

    def export(self, ind_path, gds_path=None, layer=1, resolution=0.001, **write_options):
        ''' Write the .ind file and export it to GDS with RSoft's ind2gds.

        RSoft converts every object to polygons; by default it clips the export to the simulation domain. If RSoft's parser
        rejects the .ind file and a pathway has more than MAX_PATHWAY_SEGMENTS segments (RSoft's limit), the .ind file is
        deleted and the GDS is written with write_gds instead (the library's own writer, from the circuit's geometry), since
        ind2gds would read the same rejected file; a warning says so. Any other rejection is raised.

        Parameters
        ----------
        ind_path : str or Path
            .ind file to write
        gds_path : str, Path or None
            GDS file (None: next to the .ind file, same name)
        layer : int
            GDS layer (that RSoft's layer 0 is mapped to)
        resolution : float or None
            Largest distance between a polygon edge and the true curve, in um (None: the CAD preference; 1 nm for write_gds)
        **write_options
            Passed to write

        Returns
        -------
        info : dict
            The info of write, plus gds (the GDS path) and ind (the .ind path); if the .ind file was rejected for its
            pathway length: ind None, gds, gds_writer "rsoft_lib" and long_pathways (the pathway numbers over the limit)

        Raises
        ------
        RuntimeError
            RSoft rejected the .ind file for another reason, or ind2gds produced no file

        Warns
        -----
        UserWarning
            The .ind file was rejected for its pathway length and only the GDS was written
        '''
        gds_path = Path(gds_path) if gds_path else Path(ind_path).with_suffix(".gds")
        try:
            info = self.write(ind_path, **write_options)
        except RuntimeError:
            long = [p.number for p in self.pathways if len(p.segments) > MAX_PATHWAY_SEGMENTS]
            if not long:
                raise
            Path(ind_path).unlink(missing_ok=True)
            self.write_gds(gds_path, layer=layer, resolution=resolution or 0.001)
            warnings.warn(f"RSoft rejected {Path(ind_path).name}: pathway(s) {long} have more than {MAX_PATHWAY_SEGMENTS} segments. "
                          f"The .ind file was deleted and only the GDS was written, with rsoft_lib's own GDS writer.")
            return dict(ind=None, gds=str(gds_path), gds_writer="rsoft_lib", long_pathways=long)
        info["ind"] = str(ind_path)
        info["gds"] = str(ind2gds(ind_path, gds_path, layer=layer, resolution=resolution))
        return info

    def write_gds(self, gds_path, layer=1, resolution=0.001, cell_name="CIRCUIT", max_chord_turn=None):
        ''' Write the circuit's waveguides to GDS with rsoft_lib's own writer (save_gds), without RSoft.

        Segments that join end to end (along each pathway first, then any left over) are written as one waveguide outline,
        so that a run of short arc segments becomes one smooth polygon edge. Ends that miss each other by less than 2 nm (as
        fitted arcs do) are closed; consecutive segments of a pathway that are further apart, up to 5 um (a bend-offset step),
        are joined with a jog, so that each guide is one outline with no gaps for the GDS grid to open. Every segment is
        written once. An outline longer than GDSII's polygon limit is written as polygons that share their boundary vertices. Arcs are sampled so that the polygon stays within `resolution` of the
        true curve and no chord turns by more than max_chord_turn, with at least one point at every segment boundary; user
        tapers with 64 points.

        Parameters
        ----------
        gds_path : str or Path
            GDS file to write
        layer : int
            GDS layer
        resolution : float
            Largest distance between a polygon edge and the true arc, in um
        cell_name : str
            Name of the GDS cell
        max_chord_turn : float or None
            Largest turn covered by one chord of an arc, in degrees (None: set by resolution alone)

        Returns
        -------
        info : dict
            n_outlines (waveguide outlines written); max_chord_turn_deg (the largest turn covered by one chord of an arc, in
            degrees; 0 without arcs); max_chord_sagitta (the largest gap between an exact chord and its arc edge, in um);
            max_grid_rounding (the largest distance by which the 1 nm GDS grid moved a vertex, in um); max_chord_deviation
            (their sum: an upper bound on the distance between the written outline of an arc and the true arc edge, in um)
        '''
        from .gds import save_gds
        snap_tol = 2e-3                 # ends closer than this (um) are the same point: the joint is closed
        step_tol = 5.0                  # consecutive pieces of one pathway this close (um) join with a jog (a bend-offset step)
        order = [(n, k, i) for k, p in enumerate(self.pathways) for i, n in enumerate(p.segments)]
        order += [(s.number, None, None) for s in self.segments]
        done, chains = set(), []
        for n, k, i in order:
            if n in done:
                continue
            done.add(n)
            s = self.segment(n)
            ends = (np.array(s.A), np.array(s.B))
            chain = chains[-1] if chains else None
            if chain is not None and chain["open"]:
                follows = k is not None and chain["where"] == (k, i - 1)     # the next piece of the same pathway
                tol = step_tol if follows else snap_tol
                last = chain["end"]
                d = [np.hypot(*(e - last)) for e in ends]
                if min(d) < tol:
                    chain["segs"].append((n, d[1] < d[0], min(d) >= snap_tol))   # reversed if its B end joins; a step if apart
                    chain["end"] = ends[0] if d[1] < d[0] else ends[1]
                    chain["where"] = (k, i)
                    continue
                if len(chain["segs"]) == 1:                                  # the chain's first segment may run the other way
                    first = self.segment(chain["segs"][0][0])
                    other = np.array(first.A)
                    d = [np.hypot(*(e - other)) for e in ends]
                    if min(d) < tol:
                        chain["segs"][0] = (chain["segs"][0][0], True, False)
                        chain["segs"].append((n, d[1] < d[0], min(d) >= snap_tol))
                        chain["end"] = ends[0] if d[1] < d[0] else ends[1]
                        chain["where"] = (k, i)
                        continue
            chains.append(dict(segs=[(n, False, False)], end=ends[1], open=True, where=(k, i)))
        xs, zs, ps, ws = [], [], [], []
        stats = dict(turn=0.0, sagitta=0.0)
        for chain in chains:
            X, Z, P, W = [], [], [], []
            for n, rev, step in chain["segs"]:
                s = self.segment(n)
                if s.kind == "arc":
                    if s.get("free"):
                        radius, turn = s.free[0], np.radians(abs(s.free[2] - s.free[1]))
                    else:
                        A, B = np.array(s.A), np.array(s.B)
                        radius = abs(((B - A) ** 2).sum() / (2 * (B[0] - A[0])))
                        turn = self.path_length([n]) / radius
                    step = np.sqrt(8 * resolution / radius)                    # angle per chord within the resolution
                    if max_chord_turn:
                        step = min(step, np.radians(max_chord_turn))
                    m = max(int(np.ceil(turn / step)), 1) + 1
                    chord_turn = turn / (m - 1)
                    outer = radius + max(s.wa, s.wb) / 2                       # the outer edge has the largest chord gap
                    stats["turn"] = max(stats["turn"], np.degrees(chord_turn))
                    stats["sagitta"] = max(stats["sagitta"], outer * (1 - np.cos(chord_turn / 2)))
                else:
                    m = 64 if s.taper is not None else 2
                pts, w, _ = self._outline(s, m)
                if rev:
                    pts, w = pts[::-1], w[::-1]
                tangent = np.diff(pts, axis=0)
                heading = np.arctan2(tangent[:, 0], tangent[:, 1])
                phi = np.r_[heading[0], (heading[:-1] + heading[1:]) / 2, heading[-1]] if m > 2 else np.r_[heading, heading]
                if s.kind == "arc":                                          # exact tangents of the arc
                    if s.get("free"):
                        h = np.radians(np.linspace(s.free[1], s.free[2], m))
                        phi = h[::-1] if rev else h
                start = 1 if X and not step else 0                          # a closed joint shares its point; a step keeps both (a jog)
                X += list(pts[start:, 0]); Z += list(pts[start:, 1]); P += list(phi[start:]); W += list(w[start:])
            xs.append(np.array(X)); zs.append(np.array(Z)); ps.append(np.array(P)); ws.append(np.array(W))
        written = save_gds(gds_path, xs, zs, ps, ws, layer=layer, cell_name=cell_name)
        rounding = written["max_rounding"]
        return dict(n_outlines=len(chains), max_chord_turn_deg=float(stats["turn"]), max_chord_sagitta=float(stats["sagitta"]),
                    max_grid_rounding=float(rounding), max_chord_deviation=float(stats["sagitta"] + rounding) if stats["turn"] else 0.0)

    def plot(self, equal=False, xlim=None, ylim=None, labels=None, legend=True, domain=True, padding=None, pml_width=None,
             figsize=None, notes=None):
        ''' Draw the circuit (x across, z up).

        Each pathway in its own colour; segments shared by pathways, or in none, gray.

        Parameters
        ----------
        equal : bool
            Equal axes: true to scale, but a long structure becomes thin
        xlim, ylim : tuple of float or None
            Axis limits (min, max), in um, to zoom in
        labels : list of str or None
            Name of each pathway, in pathway order (default "pathway 1", "pathway 2", ...)
        legend : bool
            Draw the legend
        domain : bool
            Draw the BeamPROP simulation domain (circuit extent +- padding in x, the circuit in z) with the PML bands, and set
            the axes to it
        padding, pml_width : float or None
            Domain padding and PML width, in um (None: the values of the last write / export of this circuit, else 20 and 5)
        figsize : tuple of float or None
            Figure size in inches (None: (7, 8), or (5, 9) with equal=True)
        notes : list or None
            Annotations: (x, z, text) or (x, z, text, (dx, dy)). Each point (x, z), in um, is marked with its number, and
            the numbered texts are listed beside the plot; a negative dx puts the number on the left of its point
        '''
        import matplotlib.pyplot as plt
        from matplotlib.colors import to_rgb
        member = {}
        for k, p in enumerate(self.pathways):
            for s in p["segments"]:
                member.setdefault(s, set()).add(k)
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        fig, ax = plt.subplots(figsize=figsize or ((5, 9) if equal else (7, 8)))
        for number, s in enumerate(self.segments, start=1):
            cc, w, nrm = self._outline(s)
            left, right = cc + nrm * w[:, None] / 2, cc - nrm * w[:, None] / 2
            who = member.get(number, set())
            color = "0.55" if len(who) != 1 else colors[next(iter(who)) % len(colors)]
            light = tuple(0.5 + 0.5 * v for v in to_rgb(color))          # the colour at 50% on white, opaque so that neighbouring fills leave no seam
            poly = np.vstack([left, right[::-1]])
            # snap=False: matplotlib would otherwise snap a vertical straight to the pixel grid but not the arcs next to it,
            # which draws a one-pixel step at the joint
            ax.fill(poly[:, 0], poly[:, 1], facecolor=light, edgecolor=light, lw=0.5, zorder=1, snap=False)
            ax.plot(left[:, 0], left[:, 1], color=color, lw=0.6, zorder=2, snap=False)   # the two edges only: no cap across the joint
            ax.plot(right[:, 0], right[:, 1], color=color, lw=0.6, zorder=2, snap=False)
        if domain and self.segments:
            from matplotlib.patches import Rectangle
            last = getattr(self, "_domain", {})
            pad = last.get("padding", 20.0) if padding is None else padding
            pml = last.get("pml_width", 5.0) if pml_width is None else pml_width
            x0, x1 = self.extent()
            zs = np.concatenate([self._outline(s, 60)[0][:, 1] for s in self.segments])
            bx0, bx1, z0, z1 = x0 - pad, x1 + pad, float(zs.min()), float(zs.max())
            ax.add_patch(Rectangle((bx0, z0), bx1 - bx0, z1 - z0, fill=False, edgecolor="0.3", lw=1.0, ls="--", zorder=3))
            for xa in (bx0, bx1 - pml):
                ax.add_patch(Rectangle((xa, z0), pml, z1 - z0, facecolor="0.85", edgecolor="none", zorder=0))
            mx, mz = 0.02 * (bx1 - bx0), 0.02 * (z1 - z0)
            ax.set_xlim(bx0 - mx, bx1 + mx)
            ax.set_ylim(z0 - mz, z1 + mz)
        if legend and self.pathways:
            from matplotlib.lines import Line2D
            names = list(labels) if labels is not None else []
            names += [f"pathway {k}" for k in range(len(names) + 1, len(self.pathways) + 1)]
            handles = [Line2D([], [], color=colors[k % len(colors)], lw=3, label=f"{k + 1}: {names[k]}" if labels is not None else names[k])
                       for k in range(len(self.pathways))]
            if any(len(member.get(n, ())) != 1 for n in range(1, len(self.segments) + 1)):
                handles.append(Line2D([], [], color="0.55", lw=3, label="shared or in no pathway"))
            if domain and self.segments:
                from matplotlib.patches import Patch
                handles.append(Line2D([], [], color="0.3", lw=1.0, ls="--", label=f"simulation domain (padding {pad:g} um)"))
                handles.append(Patch(facecolor="0.85", label=f"PML ({pml:g} um)"))
            ax.legend(handles=handles, loc="best", fontsize=9)
        if equal:
            ax.set_aspect("equal")
        if xlim is not None:
            ax.set_xlim(*xlim)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.set_xlabel("x (um)")
        ax.set_ylabel("z (um)")
        if notes:                                                        # numbered points, and their descriptions beside the plot
            lines = []
            for k, note in enumerate(notes, start=1):
                x_note, z_note, text = note[:3]
                side = -1 if len(note) > 3 and note[3][0] < 0 else 1
                ax.plot([x_note], [z_note], "o", color="0.15", ms=3, zorder=6)
                ax.annotate(str(k), xy=(x_note, z_note), xytext=(5 * side, 4), textcoords="offset points", fontsize=8,
                            ha="left" if side > 0 else "right", va="bottom", zorder=6,
                            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="0.5", lw=0.5))
                lines.append(f"{k:>2}  " + str(text).replace("\n", "\n     "))
            fig.subplots_adjust(right=0.62)
            block = ax.text(1.03, 1.0, "\n".join(lines), transform=ax.transAxes, va="top", ha="left", fontsize=8, family="monospace",
                            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="0.7"))
            fig.canvas.draw()                                            # widen the figure if the list does not fit, keeping the plot's size
            overflow = block.get_window_extent(fig.canvas.get_renderer()).x1 - fig.bbox.width + 10
            if overflow > 0:
                w, h = fig.get_size_inches()
                extra = overflow / fig.dpi
                left_in, right_in = fig.subplotpars.left * w, fig.subplotpars.right * w
                fig.set_size_inches(w + extra, h)
                fig.subplots_adjust(left=left_in / (w + extra), right=right_in / (w + extra))
        ax.set_title(f"{len(self.segments)} segments, {len(self.pathways)} pathways")
        plt.show()

    def _outline(self, s, n=400):
        ''' Centre line, widths and normals of a segment, for plotting.

        Parameters
        ----------
        s : Segment
            The segment
        n : int
            Number of points

        Returns
        -------
        centre : ndarray
            Points (n, 2) of the centre line, (x, z), in um, from A to B
        widths : ndarray
            Width (n,) at those points, in um, following the segment's taper profile
        normals : ndarray
            Unit normals (n, 2)
        '''
        A, B = np.array(s["A"]), np.array(s["B"])
        t = np.linspace(0, 1, n)
        if s["kind"] == "line":
            c = A + t[:, None] * (B - A)
            d = (B - A) / np.hypot(*(B - A))
            nrm = np.tile([d[1], -d[0]], (n, 1))
        else:
            if s.get("free"):
                radius, i0, i1 = s["free"]
                p0, p1, sign = np.radians(i0), np.radians(i1), np.sign(i1 - i0)
                ph = p0 + t * (p1 - p0)
                c = A + sign * radius * np.column_stack([np.cos(p0) - np.cos(ph), np.sin(ph) - np.sin(p0)])
                C = A + sign * radius * np.array([np.cos(p0), -np.sin(p0)])
            else:
                dx = B[0] - A[0]
                rho = ((B - A) ** 2).sum() / (2 * dx)
                C = np.array([A[0] + rho, A[1]])
                a0, a1 = np.arctan2(A[0] - C[0], A[1] - C[1]), np.arctan2(B[0] - C[0], B[1] - C[1])
                d = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
                a = a0 + t * d
                c = C + abs(rho) * np.column_stack([np.sin(a), np.cos(a)])
            nrm = (c - C) / np.hypot(*(c - C).T)[:, None]            # the radial direction, exact
        f = t
        if s["taper"] is not None:
            expression = self._tapers[s["taper"] - 1][0]
            f = eval(expression, {"__builtins__": {}}, {"cos": lambda d: np.cos(np.radians(d)), "sin": lambda d: np.sin(np.radians(d)),
                                                        "pi": np.pi, "z": t})
        return c, s["wa"] + (s["wb"] - s["wa"]) * f, nrm

    # ---- builders
    def add_mmi(self, z, x=0.0, slab_width=17.0, slab_length=682.0, taper_width=5.0, taper_gap=7.0, taper_length=100.0):
        ''' 2x2 MMI, as in your MMI circuits.

        Two input tapers (guide width to taper_width), the slab centred on x, and two output tapers back to the guide width.
        The ports are at x -/+ (taper_gap + taper_width) / 2.

        Parameters
        ----------
        z : float
            Start of the input tapers, in um
        x : float
            Centre of the MMI, in um
        slab_width, slab_length : float
            Slab size, in um
        taper_width : float
            Width of the tapers at the slab, in um
        taper_gap : float
            Gap between the two tapers at the slab, in um
        taper_length : float
            Length of each taper, in um

        Returns
        -------
        info : dict
            Segment numbers in_left, in_right, slab, out_left, out_right; z_out (end of the MMI), x_left and x_right (port
            positions), in um
        '''
        pitch = (taper_gap + taper_width) / 2
        z_slab, z_end = z + taper_length, z + taper_length + slab_length
        out = {}
        for side, name in ((-1, "left"), (1, "right")):
            out[f"in_{name}"] = self.line((x + side * pitch, z), (x + side * pitch, z_slab), width=(self.width, taper_width))
        out["slab"] = self.line((x, z_slab), (x, z_end), width=slab_width)
        for side, name in ((-1, "left"), (1, "right")):
            out[f"out_{name}"] = self.line((x + side * pitch, z_end), (x + side * pitch, z_end + taper_length), width=(taper_width, self.width))
        out.update(z_out=z_end + taper_length, x_left=x - pitch, x_right=x + pitch)
        return out

    def add_delay_arm(self, x, z, z_length, deltaL, R, direction=1, end_straight=None):
        ''' Delay arm: straight, S-bend out, straight, S-bend back, straight.

        The S-bends are two circular arcs of radius R each; the arm is deltaL longer than a straight of the same z-length.

        Parameters
        ----------
        x, z : float
            Start point, in um
        z_length : float
            z-length of the arm, in um
        deltaL : float
            Extra path length, in um
        R : float
            Arc radius, in um
        direction : int
            1: bump toward +x, -1: toward -x
        end_straight : float or None
            Length of the first and last straight, in um (None: a quarter of what the S-bends leave)

        Returns
        -------
        info : dict
            segments (numbers, route order), theta_deg (angle of each arc), bump_height, path_length, L_end and L_mid
            (straight lengths), in um
        '''
        p = delay_arm_parameters(z_length, deltaL, R, end_straight)
        theta, L_end, L_mid = p["theta"], p["L_end"], p["L_mid"]
        d = 1.0 if direction >= 0 else -1.0
        dx_half, dz_half = d * R * (1 - np.cos(theta)), R * np.sin(theta)          # one arc
        h = 2 * dx_half
        numbers, cx, cz = [], x, z

        def straight(length, cx, cz):
            if length > 1e-9:
                numbers.append(self.line((cx, cz), (cx, cz + length)))
                return cz + length
            return cz

        cz = straight(L_end, cx, cz)
        if theta > 0:
            numbers.append(self.arc((cx, cz), (cx + dx_half, cz + dz_half)))                       # out, heading 0 -> theta
            numbers.append(self.arc((cx + h, cz + 2 * dz_half), (cx + dx_half, cz + dz_half)))     # out, theta -> 0 (written backward)
            cx, cz = cx + h, cz + 2 * dz_half
        cz = straight(L_mid, cx, cz)
        if theta > 0:
            numbers.append(self.arc((cx, cz), (cx - dx_half, cz + dz_half)))                       # back, heading 0 -> -theta
            numbers.append(self.arc((cx - h, cz + 2 * dz_half), (cx - dx_half, cz + dz_half)))     # back, -theta -> 0 (written backward)
            cx, cz = cx - h, cz + 2 * dz_half
        cz = straight(L_end, cx, cz)
        return dict(segments=numbers, theta_deg=float(np.degrees(theta)), bump_height=float(abs(h)), path_length=float(z_length + deltaL),
                    L_end=float(L_end), L_mid=float(L_mid))

    def add_sbend(self, x, z, offset, R, straight_offset=0.0, junction_offset=None, direction=1, entry_offset=None, exit_offset=None):
        ''' Circular S-bend of two arcs of radius R.

        Moves the guide sideways by offset from the straight before it (at x, ending at z) to the straight after it (at
        x + offset for direction=1, x - offset for -1). The bend-to-straight shifts move the arcs along x (as in the P-02
        files); at the tilted junction an x-shift moves the guide sideways by less than its length (add_route offsets the arcs
        concentrically instead).

        Parameters
        ----------
        x, z : float
            Position of the straight before it and where it ends, in um
        offset : float
            Lateral offset between the straights, in um
        R : float
            Arc radius, in um
        straight_offset : float
            Bend-to-straight shift at each end, in um (toward the side of the first turn)
        junction_offset : float or None
            Step between the two arcs, in um (None: 2 * straight_offset)
        direction : int
            1: toward +x, -1: toward -x
        entry_offset, exit_offset : float or None
            The shifts at the two ends separately (None: straight_offset); the arcs then cover
            offset + junction_offset - entry_offset - exit_offset

        Returns
        -------
        info : dict
            segments (route order), z_end (where the straight after it begins), x_end, z_length, theta_deg (angle of each arc)
            and path_length (the arcs only), in um
        '''
        jo = 2 * straight_offset if junction_offset is None else junction_offset
        entry = straight_offset if entry_offset is None else entry_offset
        leave = straight_offset if exit_offset is None else exit_offset
        d_arc = offset + jo - entry - leave
        arc_length, z_length, theta = sbend_lengths(R, d_arc)
        s = 1.0 if direction >= 0 else -1.0
        start = (x + s * entry, z)                                                     # arc 1 begins (heading 0)
        junction = (start[0] + s * d_arc / 2, z + z_length / 2)                        # arc 1 ends
        junction2 = (junction[0] - s * jo, junction[1])                                # arc 2 ends there, a junction_offset away
        finish = (x + s * (offset - leave), z + z_length)                              # arc 2 begins (heading 0), written backward
        numbers = [self.arc(start, junction), self.arc(finish, junction2)]
        return dict(segments=numbers, z_end=float(z + z_length), x_end=float(x + s * offset), z_length=float(z_length),
                    theta_deg=float(np.degrees(theta)), path_length=float(arc_length))

    def add_route(self, x, z, heading, pieces, offset_wavelength=None, width=None, max_turn=None, offset_style="concentric"):
        ''' Guide built piece by piece from a start point and heading.

        Pieces join smoothly along a continuous nominal path. Straights and tapers lie on that path; arcs are free arcs.
        Every piece is written as an extended segment, so its width is measured across the guide at any heading.
        With offset_wavelength, every arc is drawn on the circle concentric with its nominal arc and closer to its centre by
        abs(straight_offset(radius, offset_wavelength)); the guide then steps by exactly that offset perpendicular to itself
        where an arc meets a straight, and by the sum (opposite turns) or difference (same turn) of the offsets where two arcs
        meet, at any heading.

        Parameters
        ----------
        x, z : float
            Start point, in um
        heading : float
            Start heading, in degrees from +z toward +x
        pieces : list of tuple
            In order along the guide:
            ("line", length) a straight at the current width;
            ("line", length, w) a straight of width w (w becomes the current width);
            ("taper", length, w[, profile]) a straight whose width goes from the current width to w (profile "cosine" by
            default, None for linear, or an expression in z' from 0 to 1);
            ("arc", radius, turn) an arc at the current width, turn in degrees (positive toward +x)
        offset_wavelength : float or None
            Wavelength of the bend-to-straight offsets, in um (None: no offsets)
        offset_style : str
            How the offsets are drawn (the steps at the joints are the same either way). "concentric": every arc is drawn on the
            circle concentric with its nominal arc, its offset closer to the centre (drawn radius R - offset), and the guide
            follows the nominal path elsewhere. "shift": every arc keeps its radius R; it starts its offset to the side of where
            the guide before it ends (toward its centre), and the guide after it starts its offset to the side again (away from
            the centre), so each arc moves the rest of the route by up to two offsets from the nominal path
        width : float or None
            Width at the start, in um (None: the circuit's width)
        max_turn : float or None
            Split every arc into equal arc segments that each turn by at most this many degrees (None: one segment per
            arc); the curve is the same, only the number of segments changes

        Returns
        -------
        info : dict
            segments (route order), x_end, z_end and heading_end (the nominal end), width_end, path_length and arc_length
            (nominal), in um and degrees; offsets ({radius: offset} used)

        Raises
        ------
        ValueError
            An unknown piece
        '''
        offsets = {}
        if offset_wavelength is not None:
            from .bend_modes import straight_offset
        px, pz, phi = float(x), float(z), float(heading)
        w = float(self.width if width is None else width)
        numbers, path_length, arc_length = [], 0.0, 0.0
        for piece in pieces:
            kind = piece[0]
            t = np.radians(phi)
            if kind in ("line", "taper"):
                L = float(piece[1])
                end = (px + L * np.sin(t), pz + L * np.cos(t))
                if kind == "line":
                    if len(piece) > 2:
                        w = float(piece[2])
                    numbers.append(self.line((px, pz), end, width=w, extended=True))      # width across the segment, at any tilt
                else:
                    w1 = float(piece[2])
                    profile = piece[3] if len(piece) > 3 else "cosine"
                    numbers.append(self.line((px, pz), end, width=(w, w1), profile=profile, extended=True))
                    w = w1
                px, pz = end
                path_length += L
            elif kind == "arc":
                R, turn = float(piece[1]), float(piece[2])
                sign = 1.0 if turn > 0 else -1.0
                center = (px + sign * R * np.cos(t), pz - sign * R * np.sin(t))         # on the side the arc turns to
                phi1 = phi + turn
                t1 = np.radians(phi1)
                if offset_wavelength is not None and R not in offsets:
                    offsets[R] = abs(straight_offset(R, offset_wavelength))
                delta = offsets.get(R, 0.0)
                if offset_style == "shift":                                              # radius R, the start moved toward the center
                    inward = (sign * np.cos(t), -sign * np.sin(t))
                    begin = (px + delta * inward[0], pz + delta * inward[1])
                    center = (begin[0] + sign * R * np.cos(t), begin[1] - sign * R * np.sin(t))
                    r = R
                elif offset_style == "concentric":
                    r = R - delta                                                        # the guide's radius: closer to the center
                    begin = (center[0] - sign * r * np.cos(t), center[1] + sign * r * np.sin(t))
                else:
                    raise ValueError('offset_style is "concentric" or "shift"')
                parts = 1 if not max_turn else max(int(np.ceil(abs(turn) / max_turn - 1e-9)), 1)
                for j in range(parts):                                                   # equal sub-arcs of the same circle
                    h0, h1 = phi + turn * j / parts, phi + turn * (j + 1) / parts
                    n, begin = self.free_arc(begin, r, h0, h1, width=w, extended=True)
                    numbers.append(n)
                px, pz, phi = center[0] - sign * R * np.cos(t1), center[1] + sign * R * np.sin(t1), phi1
                if offset_style == "shift":                                              # the next piece starts away from the center
                    px, pz = px - delta * sign * np.cos(t1), pz + delta * sign * np.sin(t1)
                path_length += R * abs(np.radians(turn))
                arc_length += R * abs(np.radians(turn))
            else:
                raise ValueError(f"Unknown piece {piece!r}: use ('line', length[, width]), ('taper', length, width[, profile]) "
                                 f"or ('arc', radius, turn_degrees)")
        return dict(segments=numbers, x_end=float(px), z_end=float(pz), heading_end=float(phi), width_end=w,
                    path_length=float(path_length), arc_length=float(arc_length), offsets=offsets)

    def add_sidestep(self, x, z, R, angle_deg, straight, R2=None, shifts=None, direction=1, offsets=None):
        ''' Circular side-step: an arc, a tilted straight, and an arc back to z.

        The first arc (radius R) turns by angle_deg, the straight is tilted by that angle, and the second arc (radius R2)
        turns back; lateral displacement R (1 - cos a) + straight sin a + R2 (1 - cos a). For other start and end headings
        use geometry.circular_sidestep with add_route.

        Parameters
        ----------
        x, z : float
            Start point, in um (heading along z)
        R : float
            Radius of the first arc, in um
        angle_deg : float
            Angle of each arc, in degrees
        straight : float
            Length of the tilted straight, in um
        R2 : float or None
            Radius of the second arc, in um (None: R)
        shifts : tuple of float or None
            (s0, s1, s2, s3): x-shifts at the four joints (before -> arc 1, arc 1 -> straight, straight -> arc 2, arc 2 ->
            after), in um, positive toward the step, as in an .ind with "rel end segment" offsets; at the tilted joints an
            x-shift of s moves the guide sideways by only s cos(angle)
        direction : int
            1: toward +x, -1: toward -x
        offsets : tuple of float or None
            (s1, s2): bend-to-straight offsets of the two arcs, in um; each arc is drawn concentric with its nominal arc and s
            closer to its centre, so the guide steps by exactly s perpendicular to itself at both ends of each arc

        Returns
        -------
        info : dict
            segments (route order), x_end and z_end (where the guide after it begins) and path_length, in um

        Raises
        ------
        ValueError
            Both offsets and shifts given
        '''
        if offsets is not None and shifts is not None:
            raise ValueError("Give offsets or shifts, not both")
        R2 = R if R2 is None else R2
        a, s = np.radians(angle_deg), (1.0 if direction >= 0 else -1.0)
        if offsets is not None:
            s1, s2 = offsets
            n1 = (x + s * R * (1 - np.cos(a)), z + R * np.sin(a))                       # nominal end of arc 1
            n2 = (n1[0] + s * straight * np.sin(a), n1[1] + straight * np.cos(a))         # nominal end of the straight
            n3 = (n2[0] + s * R2 * (1 - np.cos(a)), n2[1] + R2 * np.sin(a))              # nominal end of arc 2
            c1, r1 = (x + s * R, z), R - s1                                               # arc 1: same center, s1 closer to it
            c2, r2 = (n3[0] - s * R2, n3[1]), R2 - s2                                     # arc 2: same center, s2 closer to it
            g1 = (c1[0] - s * r1, c1[1])
            g2 = (c1[0] - s * r1 * np.cos(a), c1[1] + r1 * np.sin(a))
            g4 = (c2[0] + s * r2, c2[1])
            g3 = (c2[0] + s * r2 * np.cos(a), c2[1] - r2 * np.sin(a))
            numbers = [self.arc(g1, g2, extended=True), self.line(n1, n2, extended=True), self.arc(g4, g3, extended=True)]   # 2nd arc backward
            return dict(segments=numbers, x_end=float(n3[0]), z_end=float(n3[1]), path_length=float(r1 * a + straight + r2 * a))
        sh0, sh1, sh2, sh3 = shifts if shifts is not None else (0.0, 0.0, 0.0, 0.0)
        p1 = (x + s * sh0, z)
        p2 = (p1[0] + s * R * (1 - np.cos(a)), p1[1] + R * np.sin(a))
        p3 = (p2[0] + s * sh1, p2[1])
        p4 = (p3[0] + s * straight * np.sin(a), p3[1] + straight * np.cos(a))
        p5 = (p4[0] + s * sh2, p4[1])
        p6 = (p5[0] + s * R2 * (1 - np.cos(a)), p5[1] + R2 * np.sin(a))
        p7 = (p6[0] + s * sh3, p6[1])
        numbers = [self.arc(p1, p2), self.line(p3, p4), self.arc(p6, p5)]               # the second arc is written backward
        return dict(segments=numbers, x_end=float(p7[0]), z_end=float(p7[1]), path_length=float(R * a + straight + R2 * a))

    def add_apd(self, x_top, x_bottom, z, apd, path_offset=0.0):
        ''' Both arms of an achromatic phase delay, straight along z.

        Each arm is add_route(x, z, 0, apd_pieces(apd, arm), width=apd["guide_width"]) and its own chain of segments, so
        give each its own pathway. To place or route an arm on its own, use apd_pieces with add_route directly.

        Parameters
        ----------
        x_top, x_bottom : float
            x of the top and bottom arms, in um
        z : float
            Start, in um
        apd : dict
            The design (read_apd_tables)
        path_offset : float
            Extra access-width guide at the end of the top arm (> 0) or the bottom arm (< 0), in um; each arm stays
            continuous, so the arms then end path_offset apart

        Returns
        -------
        info : dict
            top and bottom (each the add_route result, with x) and length (the APD length without the offset, in um)
        '''
        out = {}
        for name, x, dL in (("top", x_top, max(path_offset, 0.0)), ("bottom", x_bottom, max(-path_offset, 0.0))):
            r = self.add_route(x, z, 0.0, apd_pieces(apd, name, dL), width=apd["guide_width"])
            out[name] = dict(r, x=float(x))
        out["length"] = apd["length"]
        return out

    def add_tapered_arm(self, x, z, z_length, taper_width, taper_length, hold_length=0.0, start=None, profile="cosine"):
        ''' Straight arm with a width change.

        Guide width, a taper up to taper_width, hold_length at taper_width, a taper back down, guide width again.

        Parameters
        ----------
        x, z : float
            Start point, in um
        z_length : float
            Length of the arm, in um
        taper_width : float
            Width in the middle, in um
        taper_length : float
            Length of each taper, in um
        hold_length : float
            Length at taper_width, in um
        start : float or None
            Distance from z to the first taper, in um (None: the block centred in the arm)
        profile : str or None
            "cosine" (raised cosine, a user taper) or None (linear)

        Returns
        -------
        info : dict
            segments (route order) and path_length, in um

        Raises
        ------
        ValueError
            The tapers do not fit in the arm
        '''
        block = 2 * taper_length + hold_length
        if block > z_length:
            raise ValueError(f"The tapers ({block:g} um) are longer than the arm ({z_length:g} um)")
        start = (z_length - block) / 2 if start is None else start
        if start < 0 or start + block > z_length + 1e-9:
            raise ValueError("The tapers do not fit in the arm")
        w, numbers, cz = self.width, [], z

        def piece(length, width, profile=None):
            nonlocal cz
            if length > 1e-9:
                numbers.append(self.line((x, cz), (x, cz + length), width=width, profile=profile))
                cz += length

        piece(start, w)
        piece(taper_length, (w, taper_width), profile)
        piece(hold_length, taper_width)
        piece(taper_length, (taper_width, w), profile)
        piece(z + z_length - cz, w)
        return dict(segments=numbers, path_length=float(z_length))


# --------------------------------------------------------------------------- #
# Any path
# --------------------------------------------------------------------------- #


def _width_spec(ws, s, kind, width_tol):
    ''' How the widths of one piece are written.

    Parameters
    ----------
    ws : ndarray
        Widths along the piece, in um
    s : ndarray
        Path lengths of those widths, in um
    kind : str
        "line" or "arc" (a raised cosine is only allowed on a line)
    width_tol : float
        Largest width error, in um

    Returns
    -------
    spec : tuple or None
        ("linear", w0, w1) for a constant or linear width, ("cosine", w0, w1) for a raised cosine, None if neither
        follows the widths
    error : float or None
        Largest width error of that spec, in um
    '''
    if np.ptp(ws) <= width_tol:
        m = float(np.mean(ws))
        return ("linear", m, m), float(np.abs(ws - m).max())
    length = s[-1] - s[0]
    if length <= 0:
        return ("linear", float(ws[0]), float(ws[-1])), 0.0
    u = (s - s[0]) / length
    for kind_name, profile in (("linear", u), ("cosine", 0.5 - 0.5 * np.cos(np.pi * u))):
        if kind_name == "cosine" and kind != "line":
            continue
        err = float(np.abs(ws - (ws[0] + (ws[-1] - ws[0]) * profile)).max())
        if err <= width_tol:
            return (kind_name, float(ws[0]), float(ws[-1])), err
    return None, None


def _width_breaks(ws, s, rel=0.005, min_run=5):
    ''' Ends of the tapers within a piece.

    The width counts as flat where its slope is below rel of its steepest slope; runs shorter than min_run samples (an
    abrupt step) are merged into their neighbours.

    Parameters
    ----------
    ws : ndarray
        Widths along the piece, in um
    s : ndarray
        Path lengths of those widths, in um
    rel : float
        Slope threshold, relative to the steepest slope
    min_run : int
        Fewest samples of a flat or tapered run

    Returns
    -------
    breaks : list of int
        Indices (within the piece) where the width goes from flat to changing or back
    '''
    slope = np.abs(np.gradient(ws, s))
    if slope.max() <= 0:
        return []
    changing = slope > rel * slope.max()
    runs, start = [], 0
    for i in range(1, len(ws) + 1):
        if i == len(ws) or changing[i] != changing[start]:
            runs.append([bool(changing[start]), start, i - 1])
            start = i
    while len(runs) > 1:                                          # merge the runs that are too short to be a flat or a tapered part
        lengths = [r[2] - r[1] + 1 for r in runs]
        k = int(np.argmin(lengths))
        if lengths[k] >= min_run:
            break
        nb = 1 if k == 0 else k - 1 if k == len(runs) - 1 or lengths[k - 1] >= lengths[k + 1] else k + 1
        lo, hi = min(k, nb), max(k, nb)
        runs[lo] = [runs[nb][0], runs[lo][1], runs[hi][2]]
        del runs[hi]
        k = 0
        while k < len(runs) - 1:
            if runs[k][0] == runs[k + 1][0]:
                runs[k][2] = runs[k + 1][2]
                del runs[k + 1]
            else:
                k += 1
    return [r[1] for r in runs[1:]]


def _fit_with_widths(x, z, phi, w, tol, width_tol):
    ''' Pieces that follow a path and its widths.

    A piece whose widths are neither linear nor a raised cosine is split at the ends of its tapers, or, if that does not
    help, where the width departs most from a straight line, and fitted again.

    Parameters
    ----------
    x, z : ndarray
        Path points, in um
    phi : ndarray
        Tangent angle, in rad
    w : ndarray
        Width at every point, in um
    tol : float
        Largest distance between the path and the pieces, in um
    width_tol : float
        Largest width error, in um

    Returns
    -------
    pieces : list of tuple
        (primitive of fit_path, width spec of _width_spec, width error)
    '''
    prims = fit_path(x, z, phi, tol)
    s = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(z)))]
    out = []
    for pr in prims:
        i, j = pr["i"], pr["j"]
        spec, err = _width_spec(w[i:j + 1], s[i:j + 1], pr["kind"], width_tol)
        if spec is not None:
            out.append((pr, spec, err))
        elif j - i <= 1:
            out.append((pr, ("linear", float(w[i]), float(w[j])), 0.0))
        else:
            breaks = [i + b for b in _width_breaks(w[i:j + 1], s[i:j + 1])]
            if not breaks:
                u = (s[i:j + 1] - s[i]) / (s[j] - s[i])
                breaks = [i + 1 + int(np.argmax(np.abs(w[i:j + 1] - (w[i] + (w[j] - w[i]) * u))[1:-1]))]
            edges = [i] + breaks + [j]
            for a, b in zip(edges[:-1], edges[1:]):
                out += _fit_with_widths(x[a:b + 1], z[a:b + 1], phi[a:b + 1], w[a:b + 1], tol, width_tol)
    return out


def paths_to_circuit(x, z, phi=None, width=3.4, tol=5e-3, width_tol=5e-3, launch=True, extended_ends=True, height=3.4,
                    orientation="z"):
    ''' Turn paths into an RSoft circuit, one pathway per path.

    The arguments are those of save_gds. Each path is added with Circuit.add_path.

    Parameters
    ----------
    x, z : ndarray or list of ndarray
        One path (1D), several (2D, one row per path, NaN-padded) or a list of 1D arrays, in um
    phi : ndarray, list or None
        Tangent angles, in rad (None: computed)
    width : float, sequence, ndarray or callable
        One value, one per path, one per point, or a function of the path length s, in um
    tol, width_tol : float
        How closely the geometry and the widths are followed, in um (see Circuit.add_path)
    launch : bool or list of int
        True: a launch field on every pathway; False: none; or the pathway numbers (from 1) that get one
    extended_ends : bool
        Write the first and last segment of a path as extended if they are lines
    height : float
        Waveguide height, in um
    orientation : str
        "z" or "extended" (see Circuit)

    Returns
    -------
    circuit : Circuit
        The circuit; circuit.write(ind) or circuit.export(ind, gds) writes the file(s)
    info : list of dict
        The add_path result of every path
    '''
    paths = path_list(x, z, phi, width)
    default_width = float(np.median(np.concatenate([p[3] for p in paths])))
    c = Circuit(default_width, height, orientation)
    launched = range(1, len(paths) + 1) if launch is True else [] if launch is False else list(launch)
    info = []
    for k, (px, pz, pphi, pw) in enumerate(paths, start=1):
        r = c.add_path(px, pz, pphi, pw, tol, width_tol, extended_ends)
        c.add_pathway(r["segments"], launch=k in launched)
        info.append(r)
    return c, info


# --------------------------------------------------------------------------- #
# Reading an .ind file
# --------------------------------------------------------------------------- #


_IND_FUNCS = {"sin": lambda a: np.sin(np.radians(a)), "cos": lambda a: np.cos(np.radians(a)), "tan": lambda a: np.tan(np.radians(a)),
              "asin": lambda v: np.degrees(np.arcsin(v)), "acos": lambda v: np.degrees(np.arccos(v)),
              "atan": lambda v: np.degrees(np.arctan(v)), "sqrt": np.sqrt, "exp": np.exp, "log": np.log, "abs": abs,
              "min": min, "max": max, "pi": np.pi}


class _IndSymbols(dict):
    ''' Symbols of an .ind file, evaluated as numbers when first needed (expressions may use other symbols).
    '''

    def __init__(self, raw):
        super().__init__()
        self.raw, self.busy = raw, set()

    def __missing__(self, name):
        if name in _IND_FUNCS:
            return _IND_FUNCS[name]
        if name not in self.raw:
            raise NameError(f"Unknown symbol {name!r}")
        if name in self.busy:
            raise ValueError(f"The symbol {name!r} refers to itself")
        self.busy.add(name)
        try:
            value = _ind_eval(self.raw[name], self)
        finally:
            self.busy.discard(name)
        self[name] = value
        return value


def _ind_eval(text, symbols):
    ''' Value of an .ind expression: numbers, symbols, + - * / ^ and parentheses, and sin, cos, tan (degrees), sqrt, exp, ...
    '''
    expression = str(text).strip().replace("^", "**")
    try:
        return float(expression)
    except ValueError:
        pass
    try:
        return float(eval(compile(expression, "<ind>", "eval"), {"__builtins__": {}}, symbols))
    except NameError as err:
        raise ValueError(f"Cannot evaluate {text!r}: {err}") from None
    except SyntaxError:
        raise ValueError(f"Cannot evaluate {text!r}: not an arithmetic expression") from None


def _arc_through(A, B, heading):
    ''' Free arc from A with the given heading (degrees) that ends at B: (radius, final heading), or None if B lies straight
    ahead of A.
    '''
    h = np.radians(heading)
    d = np.asarray(B, float) - np.asarray(A, float)
    n = np.array([np.cos(h), -np.sin(h)])                         # normal on the +x side of the heading
    across = float(n @ d)
    if abs(across) < 1e-9:
        return None
    s = np.sign(across)                                           # +1 turns toward +x
    radius = float(d @ d) / (2 * abs(across))
    C = np.asarray(A, float) + s * radius * n
    u, v = np.asarray(A, float) - C, np.asarray(B, float) - C
    sweep = float(np.degrees(np.arctan2(abs(u[0] * v[1] - u[1] * v[0]), u @ v)))
    return radius, heading + s * sweep


def read_ind(ind_path, width=None, height=None):
    ''' Read the segments and pathways of an RSoft .ind file into a Circuit, for example to estimate its pathways.

    Reads files written by Circuit.write and files drawn in RSoft CAD: positions and widths may be expressions in the file's
    symbols, and relative to another segment ("... rel begin segment 3", "... rel end segment 3"). Supported segments: straights,
    with a linear or user width taper (UF_EXPRESSION); arcs of type ARC_IANGLE (any initial angle), ARC_FREE and ARC_SBEND (an
    S-bend of two arcs between two points, both ends along z; it becomes two arcs, so the circuit's segment numbers can differ
    from the file's). Each pathway's segments are put in route order (by z), whatever order the file lists them in; pathways
    with a launch field get launch=True. The y coordinates are ignored. Circuit references (imported GDS or .ind layouts) are
    not read: their guides are missing, a pathway left without segments stays empty, and both are reported with a warning.

    Parameters
    ----------
    ind_path : str or Path
        The .ind file
    width : float or None
        Default waveguide width, in um (None: the file's width symbol)
    height : float or None
        Waveguide height, in um (None: the file's height symbol, else width)

    Returns
    -------
    circuit : Circuit
        The segments and pathways; circuit.source_segments maps each segment number of the file to the circuit's
        segment numbers, and circuit.circuit_references lists the circuit references that were not read, as
        (object number, file)

    Raises
    ------
    ValueError
        An expression that cannot be evaluated, a relative position that refers to itself in a loop, or a segment type that
        is not supported

    Warns
    -----
    UserWarning
        Circuit references that were not read, and pathways without segments
    '''
    text = Path(ind_path).read_text(errors="replace").replace("\r\n", "\n")
    lines = text.split("\n")
    raw, i = {}, 0
    block = re.compile(r"^(segment|pathway|user_taper|launch_field|material|monitor|circuit_reference)\s+(\d+)\s*$")
    while i < len(lines) and not block.match(lines[i]):
        m = re.match(r"^\s*([A-Za-z_$][\w$]*)\s*=\s*(.*?)\s*$", lines[i].split("#")[0])
        if m:
            raw[m.group(1)] = m.group(2)
        i += 1
    symbols = _IndSymbols(raw)
    segments, pathways, tapers, launched, references = {}, {}, {}, set(), []
    while i < len(lines):
        m = block.match(lines[i])
        if not m:
            i += 1
            continue
        kind, number = m.group(1), int(m.group(2))
        body = []
        i += 1
        while i < len(lines) and not lines[i].startswith("end " + kind):
            body.append(lines[i].strip())
            i += 1
        props = dict(re.match(r"^(\S+)\s*=\s*(.*?)\s*$", b).groups() for b in body if re.match(r"^\S+\s*=", b))
        if kind == "segment":
            segments[number] = props
        elif kind == "pathway":
            pathways[number] = [int(b) for b in body if b.isdigit()]
        elif kind == "user_taper":
            tapers[number] = props.get("expression")
        elif kind == "launch_field" and "launch_pathway" in props:
            launched.add(int(_ind_eval(props["launch_pathway"], symbols)))
        elif kind == "circuit_reference":
            references.append((number, props.get("indfile", "?")))
    w0 = float(width if width is not None else _ind_eval(raw.get("width", 3.4), symbols))
    h0 = float(height if height is not None else _ind_eval(raw["height"], symbols) if "height" in raw else w0)

    positions, busy = {}, set()

    def coord(n, end, axis):                                      # begin/end x/z of segment n, resolving "rel" references
        key = (n, end, axis)
        if key in positions:
            return positions[key]
        if key in busy:
            raise ValueError(f"Segment {n}: its {'end' if end else 'begin'}.{axis} refers back to itself")
        busy.add(key)
        value = segments[n].get(f"{'end' if end else 'begin'}.{axis}", "0")
        rel = re.match(r"^(.*?)\s+rel\s+(begin|end)\s+segment\s+(\d+)\s*$", value)
        if rel:
            other = int(rel.group(3))
            if other not in segments:
                raise ValueError(f"Segment {n} is positioned relative to segment {other}, which the file does not have")
            result = _ind_eval(rel.group(1), symbols) + coord(other, rel.group(2) == "end", axis)
        else:
            result = _ind_eval(value, symbols)
        busy.discard(key)
        positions[key] = result
        return result

    c = Circuit(w0, h0, "z")
    mapping = {}
    for n in sorted(segments):
        p = segments[n]
        A = (coord(n, False, "x"), coord(n, False, "z"))
        B = (coord(n, True, "x"), coord(n, True, "z"))
        wa = _ind_eval(p["begin.width"], symbols) if "begin.width" in p else w0
        wb = _ind_eval(p["end.width"], symbols) if "end.width" in p else wa
        extended = p.get("extended", "0").strip() == "1"
        if p.get("position_taper", "").upper() == "TAPER_ARC":
            arc_type = p.get("arc_type", "ARC_IANGLE").upper()
            if arc_type == "ARC_FREE":
                number, _ = c.free_arc(A, _ind_eval(p["arc_radius"], symbols), _ind_eval(p.get("arc_iangle", "0"), symbols),
                                       _ind_eval(p["arc_fangle"], symbols), width=(wa, wb), extended=extended)
                mapping[n] = [number]
            elif arc_type == "ARC_IANGLE":
                iangle = _ind_eval(p.get("arc_iangle", "0"), symbols)
                if abs(iangle) < 1e-12:
                    mapping[n] = [c.arc(A, B, width=wa, extended=extended)]
                else:
                    arc = _arc_through(A, B, iangle)
                    mapping[n] = [c.line(A, B, width=(wa, wb), extended=extended)] if arc is None else \
                        [c.free_arc(A, arc[0], iangle, arc[1], width=(wa, wb), extended=extended)[0]]
            elif arc_type == "ARC_SBEND":
                M = ((A[0] + B[0]) / 2, (A[1] + B[1]) / 2)
                if abs(B[0] - A[0]) < 1e-12:
                    mapping[n] = [c.line(A, B, width=wa, extended=extended)]
                else:
                    mapping[n] = [c.arc(A, M, width=wa, extended=extended), c.arc(B, M, width=wb, extended=extended)]
            else:
                raise ValueError(f"Segment {n}: arc type {arc_type} is not supported (ARC_IANGLE, ARC_FREE, ARC_SBEND)")
        else:
            taper = p.get("width_taper", "TAPER_LINEAR").upper()
            profile = None
            if taper.startswith("TAPER_USER_"):
                k = int(taper.rsplit("_", 1)[1])
                if tapers.get(k) is None:
                    raise ValueError(f"Segment {n}: user taper {k} has no expression in the file")
                profile = tapers[k]
            elif taper not in ("TAPER_LINEAR", "TAPER_NONE"):
                raise ValueError(f"Segment {n}: width taper {taper} is not supported")
            mapping[n] = [c.line(A, B, width=(wa, wb), profile=profile, extended=extended)]
    if references:
        warnings.warn(f"{Path(ind_path).name}: circuit references (imported layouts) are not read: "
                      + ", ".join(f"object {n} ({f})" for n, f in references) + "; the guides they draw are missing from the circuit")
    for k in range(1, max(pathways, default=0) + 1):
        numbers = [m for n in pathways.get(k, []) if n in mapping for m in mapping[n]]
        # route order: by where each segment starts and ends in z (a file may list a pathway's segments in any order)
        numbers.sort(key=lambda m: (min(c.segment(m).A[1], c.segment(m).B[1]), max(c.segment(m).A[1], c.segment(m).B[1])))
        if numbers:
            c.add_pathway(numbers, launch=k in launched)
        else:                                                     # keep the file's pathway numbers: an empty pathway
            c.pathways.append(Pathway(number=k, segments=[], launch=k in launched, start=None, end=None))
            warnings.warn(f"{Path(ind_path).name}: pathway {k} has no segments"
                          + (" (its guide may be drawn by a circuit reference)" if references else ""))
    c.source_segments = mapping
    c.circuit_references = references
    return c


# --------------------------------------------------------------------------- #
# mzi
# --------------------------------------------------------------------------- #


def mzi(z_length, deltaL, R, arm_taper_width, arm_taper_length, arm_hold_length=0.0, arm_taper_start=None, bump_end_straight=None,
        launch="bump", mmi=None, lead_length=100.0, output_length=300.0, bump_side=-1, width=3.4, height=3.4, profile="cosine",
        orientation="z"):
    ''' Unbalanced Mach-Zehnder: a 2x2 MMI, two arms of the same z-length, a second 2x2 MMI.

    One arm is a bump delay arm (deltaL longer, S-bends of radius R); the other is straight with a width taper. Pathway 1
    follows the bump arm and pathway 2 the tapered arm, each from its input guide to its output guide.

    Parameters
    ----------
    z_length : float
        z-length of the arms between the MMIs, in um
    deltaL : float
        Extra path length of the bump arm, in um
    R : float
        Radius of the bump's arcs, in um
    arm_taper_width, arm_taper_length, arm_hold_length : float
        Width change of the tapered arm: width (um), taper length and hold length (um)
    arm_taper_start : float or None
        Start of the taper block in the arm, in um (None: centred)
    bump_end_straight : float or None
        Straights at the ends of the bump arm, in um (see add_delay_arm)
    launch : str
        "bump" (pathway 1), "taper" (pathway 2) or "both"
    mmi : dict or None
        Overrides of the MMI parameters (slab_width, slab_length, taper_width, taper_gap, taper_length)
    lead_length, output_length : float
        Straights before the first MMI and after the second, in um
    bump_side : int
        -1: the bump arm on the -x side, bumping toward -x; 1: the +x side
    width, height : float
        Waveguide width and height, in um
    profile : str or None
        Profile of the arm's tapers ("cosine" or None)
    orientation : str
        "z" or "extended" (see Circuit)

    Returns
    -------
    circuit : Circuit
        The circuit
    info : dict
        bump and taper (the arm builders' results), z_arms, z_total, port_pitch, x_bump_arm, x_tapered_arm and deltaL
    '''
    c = Circuit(width, height, orientation)
    m = dict(slab_width=17.0, slab_length=682.0, taper_width=5.0, taper_gap=7.0, taper_length=100.0)
    m.update(mmi or {})
    pitch = (m["taper_gap"] + m["taper_width"]) / 2
    xb, xt = bump_side * pitch, -bump_side * pitch
    lead_in = {s: c.line((s * pitch, 0.0), (s * pitch, lead_length), extended=True) for s in (-1, 1)}
    mmi1 = c.add_mmi(lead_length, **m)
    z1 = mmi1["z_out"]
    bump = c.add_delay_arm(xb, z1, z_length, deltaL, R, direction=bump_side, end_straight=bump_end_straight)
    taper = c.add_tapered_arm(xt, z1, z_length, arm_taper_width, arm_taper_length, arm_hold_length, arm_taper_start, profile)
    mmi2 = c.add_mmi(z1 + z_length, **m)
    z3 = mmi2["z_out"]
    lead_out = {s: c.line((s * pitch, z3), (s * pitch, z3 + output_length), extended=True) for s in (-1, 1)}

    def route(side, arm):
        name = "left" if side < 0 else "right"
        return ([lead_in[side], mmi1[f"in_{name}"], mmi1["slab"], mmi1[f"out_{name}"]] + arm["segments"]
                + [mmi2[f"in_{name}"], mmi2["slab"], mmi2[f"out_{name}"], lead_out[side]])

    c.add_pathway(route(bump_side, bump), launch=launch in ("bump", "both"))
    c.add_pathway(route(-bump_side, taper), launch=launch in ("taper", "both"))
    info = dict(bump=bump, taper=taper, z_arms=(z1, z1 + z_length), z_total=z3 + output_length, port_pitch=pitch,
                x_bump_arm=xb, x_tapered_arm=xt, deltaL=deltaL)
    return c, info


def radiation_witness(kind="circular", bend_radius=1400.0, bend_angle=30.0, bend_straight=100.0, bend_offset=3360.0, euler_p=0.5,
                      straight_offset=0.0, junction_offset=None, input_length=100.0, witness_offset=100.0, witness_return=400.0,
                      witness_radius=1400.0, witness_straight=1000.0, detector_offsets=(-100.0, -15.0, 300.0), detector_length=1000.0,
                      width=3.4, height=3.4, launch=True, tol=5e-3, orientation="z"):
    ''' The first P-03 radiation-witness layouts (kept for reference; the current P-03 scripts build their pathways with add_route).

    A main guide with a bend, a witness guide to its -x side that returns in a circular S-bend, and three straight
    detector guides next to the main guide's output. Pathways: 1 the main guide, 2 the witness, 3-5 the detectors.

    Parameters
    ----------
    kind : str
        "circular" (arc, tilted straight, arc: P-03a), "euler" (a partial-Euler S-bend: P-03b) or "reference" (straight)
    bend_radius, bend_angle, bend_straight : float
        Circular bend: radius (um), angle (deg), tilted straight (um)
    bend_offset, euler_p : float
        Euler S-bend: lateral offset (um) and Euler fraction (minimum radius bend_radius)
    straight_offset, junction_offset : float
        Bend offsets, applied as in the original P-03 files (x-shifts)
    input_length : float
        Straight before the bend, in um
    witness_offset, witness_return, witness_radius, witness_straight : float
        Witness: distance from the main guide, return S-bend offset and radius, straight after it, in um
    detector_offsets : tuple of float
        x of the detectors relative to the main guide's output, in um
    detector_length : float
        Length of the detectors, in um
    width, height : float
        Waveguide width and height, in um
    launch : bool
        Launch field on the main guide
    tol : float
        Accuracy of the arcs fitted to the Euler paths, in um
    orientation : str
        "z" or "extended" (see Circuit)

    Returns
    -------
    circuit : Circuit
        The circuit
    info : dict
        Geometry: x_out, z_out, z_end, path lengths and, for "euler", the fit accuracy

    Raises
    ------
    ValueError
        An unknown kind
    '''
    if kind not in ("circular", "euler", "reference"):
        raise ValueError('kind must be "circular", "euler" or "reference"')
    c = Circuit(width, height, orientation)
    so = straight_offset
    lead = c.line((0.0, 0.0), (0.0, input_length), extended=True)
    z0 = float(input_length)
    main, wit, info = [lead], [], {}
    sb_args = dict(entry_offset=0.0, exit_offset=0.0, junction_offset=0.0)           # the witness S-bend: no offsets, as in P-03a and P-03ref
    if kind == "circular":
        a = witness_offset
        m = c.add_sidestep(0.0, z0, bend_radius, bend_angle, bend_straight, shifts=(so, -so, -so, so))
        # the witness: arcs of radius bend_radius + a and bend_radius - a, the shifts as in your P-03a file (its second
        # straight-to-arc shift has the opposite sign to the main guide's, so the witness does not return to the nominal x by so)
        w = c.add_sidestep(-a, z0, bend_radius + a, bend_angle, bend_straight, R2=bend_radius - a, shifts=(so, -so, so, 0.0))
        x_out, z_out = m["x_end"], m["z_end"]
        x_w, z_w = w["x_end"], w["z_end"]
        main += m["segments"]
        wit += w["segments"]
        info.update(bend_path_length=m["path_length"], witness_bend_path_length=w["path_length"])
    elif kind == "euler":
        x, z, phi = euler_sbend(bend_offset, bend_radius, euler_p)
        pm = c.add_path(x, z + z0, phi, tol=tol)
        xw, zw, _ = parallel_path(x, z, phi, -witness_offset)
        pw = c.add_path(xw, zw + z0, phi, tol=tol)
        x_out, z_out = float(x[-1]), float(z[-1] + z0)
        x_w, z_w = float(xw[-1]), float(zw[-1] + z0)
        main += pm["segments"]
        wit += pw["segments"]
        jo = 2 * so if junction_offset is None else junction_offset
        sb_args = dict(entry_offset=0.0, exit_offset=so, junction_offset=jo)         # P-03b: the straight after the S-bend is shifted by so
        info.update(euler_z_length=float(z[-1]), euler_max_deviation=max(pm["max_deviation"], pw["max_deviation"]),
                    euler_segments=(len(pm["segments"]), len(pw["segments"])))
    else:
        x_out, z_out = 0.0, z0
        x_w, z_w = -witness_offset, z0
    # the witness S-bend and straight; the main guide's straight after its bend has the same z-length, so both end at z_end
    offset = witness_return - sb_args["junction_offset"] + sb_args["entry_offset"] + sb_args["exit_offset"]
    sb = c.add_sbend(x_w, z_w, offset, witness_radius, direction=-1, **sb_args)
    wit += sb["segments"]
    wit.append(c.line((sb["x_end"], sb["z_end"]), (sb["x_end"], sb["z_end"] + witness_straight), extended=True))
    z_end = z_out + sb["z_length"] + witness_straight
    main.append(c.line((x_out, z_out), (x_out, z_end), extended=True))
    c.add_pathway(main, launch=launch)
    c.add_pathway(wit, launch=False)
    for dx in detector_offsets:
        c.add_pathway([c.line((x_out + dx, z_end - detector_length), (x_out + dx, z_end), extended=True)], launch=False)
    info.update(kind=kind, x_out=float(x_out), z_out=float(z_out), z_end=float(z_end), witness_sbend_z_length=sb["z_length"],
                main_path_length=c.path_length(main), witness_path_length=c.path_length(wit))
    return c, info


# --------------------------------------------------------------------------- #
# Run helpers
# --------------------------------------------------------------------------- #


def pathway_file_symbols(pathways, launch=None, monitor=None):
    ''' Launch and monitor file symbols of a circuit file, for a run.

    Parameters
    ----------
    pathways : str, Path, int or list
        The .ind file (the number of pathways is read from its Launch_filename_k symbols), the number of pathways, or
        the list info["pathways"] of Circuit.write
    launch, monitor : str, list, callable or None
        One file name for every pathway, one per pathway (in order), or a function of the pathway number k; None leaves
        those symbols as they are

    Returns
    -------
    symbols : dict
        {Launch_filename_k: ..., Monitor_filename_k: ...}

    Raises
    ------
    ValueError
        The file has no Launch_filename_k symbols, or a list does not have one name per pathway
    '''
    if isinstance(pathways, (str, Path)):
        found = [int(k) for k in re.findall(r"^Launch_filename_(\d+) =", Path(pathways).read_text(errors="replace"), re.M)]
        if not found:
            raise ValueError(f"{pathways} has no Launch_filename_<k> symbols; was it written by gds_to_ind?")
        n = max(found)
    else:
        n = pathways if isinstance(pathways, int) else len(pathways)
    out = {}
    for name, spec in (("Launch_filename", launch), ("Monitor_filename", monitor)):
        if spec is None:
            continue
        if not (isinstance(spec, str) or callable(spec)) and len(spec) != n:
            raise ValueError(f"{name}: {len(spec)} file names for {n} pathways")
        for k in range(1, n + 1):
            out[f"{name}_{k}"] = spec(k) if callable(spec) else spec if isinstance(spec, str) else spec[k - 1]
    return out


def ind2gds(ind_path, gds_path=None, layer=None, resolution=None, cwd=None):
    ''' Export an .ind file to GDS with RSoft's ind2gds utility.

    ind2gds looks for files the circuit refers to (such as an imported .gds) relative to its working directory, which is
    the folder of the .ind file unless cwd is given.

    Parameters
    ----------
    ind_path : str or Path
        .ind file
    gds_path : str, Path or None
        GDS file (None: next to the .ind file, same name)
    layer : int or None
        GDS layer that RSoft's layer 0 is mapped to (None: unchanged)
    resolution : float or None
        Largest distance between a polygon edge and the true curve, in um (None: the CAD preference)
    cwd : str, Path or None
        Working directory of ind2gds

    Returns
    -------
    gds_path : Path
        The GDS file

    Raises
    ------
    FileNotFoundError
        The .ind file does not exist
    NotADirectoryError
        cwd does not exist
    RuntimeError
        ind2gds produced no file
    '''
    ind_path = Path(ind_path).resolve()
    if not ind_path.is_file():
        raise FileNotFoundError(f"The .ind file does not exist: {ind_path}")
    cwd = Path(cwd).resolve() if cwd else ind_path.parent
    if not cwd.is_dir():
        raise NotADirectoryError(f"The working directory does not exist: {cwd}")
    gds_path = Path(gds_path).resolve() if gds_path else ind_path.with_suffix(".gds")
    gds_path.parent.mkdir(parents=True, exist_ok=True)
    command = ["ind2gds", f"-o={gds_path}"]
    if layer is not None:
        command.append(f"-l{layer}")
    if resolution is not None:
        command.append(f"-r{resolution}")
    result = subprocess.run(command + [str(ind_path)], cwd=cwd, capture_output=True, text=True)
    if not gds_path.exists():
        raise RuntimeError(f"ind2gds produced no file: {result.stdout} {result.stderr}")
    return gds_path