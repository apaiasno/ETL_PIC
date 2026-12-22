''' Settings and paths shared by the NullingPIC Gen2 device scripts (P-00, P-02, P-03, P-05, ...).

Every device is written, simulated and analyzed with the settings below, so change a numerical setting here once
rather than in each script. The straight reference (P-00/P-01) normalizes the other devices only if it is run with the
same settings. Use from a device script as

    from rsoft_lib.device_setup import SIM, WAVELENGTHS, WIDTH, device_paths, export_device, scan_dir, write_readme

Settings
--------
BASE_DIR : str
    Folder of the device folders
WIDTH : float
    Default guide width (and height) of every device, in um; the launch and monitor mode of export_device is for this
    width
WAFER_WIDTH : float
    Default guide width on the wafer, in um
BIAS : float
    Mask bias, in um: added to the wafer width on the mask
MASK_WIDTH : float
    Default guide width on the mask (WAFER_WIDTH + BIAS), in um
DESIGN_WAVELENGTH : float
    Wavelength written into the .ind files, in um (a scan sets the wavelength of each run)
WAVELENGTHS : list of float
    Default BeamPROP wavelength scan, in um; each must be in the straight mode library
SIM : dict
    Numerical settings of every BeamPROP run (Circuit.write options: Grid_Size, Grid_Edge, Step_z, pade_order,
    Padding, PML_width); Step_z and pade_order as chosen in the S-bend convergence study
MAX_CHORD_TURN : float
    Largest turn covered by one chord of an arc in the exported GDS, in degrees
'''
import os

import numpy as np

from .modes import mode_field

BASE_DIR = r"D:\DATA\ETL_PIC\simulation\NullingPIC_Gen2_sims"

WIDTH = 3.4                                   # um, default guide width (and height) of every device
WAFER_WIDTH = WIDTH                           # um, default guide width on wafer
BIAS = 0.7                                    # um, mask bias scaling
MASK_WIDTH = WAFER_WIDTH + BIAS               # um, default guide width on mask
DESIGN_WAVELENGTH = 1.55                      # um, the wavelength written into the .ind files
WAVELENGTHS = [1.45, 1.50, 1.55, 1.60, 1.65]  # um, the BeamPROP scan; each must be in the straight mode library

# Numerical settings of every BeamPROP run (Circuit.write options). Step_z and pade_order as chosen in the S-bend convergence study.
SIM = dict(Grid_Size=0.1, Grid_Edge=0.5, Step_z=0.05, pade_order=2, Padding=20.0, PML_width=5.0)

# Largest turn covered by one chord of an arc in the exported GDS (degrees)
MAX_CHORD_TURN = 0.05


def device_paths(filename_root, device_name=None):
    ''' Folder and file names of one device.

    The outputs of each scan go to scan_dir(paths, ...).

    Parameters
    ----------
    filename_root : str
        Device folder: a name under BASE_DIR, or a full path (os.path.join then ignores BASE_DIR, so
        device_paths(device_dir, name) uses device_dir as it is)
    device_name : str or None
        File name of this device or variant, without extension (None: the same as filename_root)

    Returns
    -------
    paths : dict
        name (the device name), working_dir (its folder), ind and gds (its .ind and .gds files)
    '''
    name = device_name or filename_root
    working_dir = os.path.join(BASE_DIR, filename_root)
    return dict(name=name, working_dir=working_dir, ind=os.path.join(working_dir, f"{name}.ind"),
                gds=os.path.join(working_dir, f"{name}.gds"))


def export_device(c, paths, layer=1, gds_paths=None, max_chord_turn=None, **overrides):
    ''' Write a device's .ind file and GDS with the shared settings.

    The .ind gets the numerical settings of SIM, the wavelength DESIGN_WAVELENGTH and, on every pathway, the mode of
    that wavelength (modes.mode_field for WIDTH) as launch and monitor file; RSoft's parser checks it (Circuit.export).
    The GDS is then written with rsoft_lib's own writer (Circuit.write_gds), which keeps every chord within 1 nm of its
    arc and covers at most MAX_CHORD_TURN degrees of turn, instead of RSoft's ind2gds, which draws every arc as 32
    chords whatever its angle. If RSoft rejects the .ind for a pathway over its segment limit, only the GDS is written.
    Prints the largest turn covered by one chord of the GDS. A scan (run_scan, scan_wavelengths) then sets the
    wavelength and the mode files of each run.

    Parameters
    ----------
    c : Circuit
        The device's circuit
    paths : dict
        Its names (device_paths); the folder is created if needed
    layer : int
        GDS layer of the waveguides
    gds_paths : list of tuple or None
        Draw the GDS from these exact center lines instead of the circuit's segments: one (x, z, phi) or (x, z, phi, w) per
        guide, finely sampled (e.g. every 0.2 um), each written as one outline of the circuit's width, or of the widths w
        (um, wafer or mask as the circuit; the .ind keeps its segments).
        Use it for curves the .ind can only approximate, such as Euler bends fitted with arcs
    max_chord_turn : float or None
        Largest turn covered by one chord in the GDS, in degrees (None: MAX_CHORD_TURN)
    **overrides
        Settings that replace those of SIM for this device only, e.g. Step_z=0.05

    Returns
    -------
    info : dict
        The info of Circuit.export (pathways, x extent, number of segments, ind and gds paths), plus the GDS writer's
        n_outlines, max_chord_turn_deg, max_chord_sagitta, max_grid_rounding and max_chord_deviation (um; see
        Circuit.write_gds)
    '''
    os.makedirs(paths["working_dir"], exist_ok=True)
    mode = mode_field(DESIGN_WAVELENGTH, WIDTH)[0]
    n = len(c.pathways)
    info = c.export(paths["ind"], paths["gds"], layer=layer, wavelength=DESIGN_WAVELENGTH,
                    launch_files=[mode] * n, monitor_files=[mode] * n, **{**SIM, **overrides})
    chord = MAX_CHORD_TURN if max_chord_turn is None else max_chord_turn
    if gds_paths is not None:                                     # the GDS from the exact center lines
        from .gds import save_gds, resample_path
        X, Z, P, W, turns, devs = [], [], [], [], [], []
        for path in gds_paths:
            x, z, phi = path[:3]
            w = path[3] if len(path) > 3 else None
            keep, r = resample_path(x, z, phi, max_turn=chord, tol=1e-3, w=w)     # chords and tapers within 1 nm of the curve
            X.append(np.asarray(x)[keep]); Z.append(np.asarray(z)[keep]); P.append(np.asarray(phi)[keep])
            W.append(np.full(len(keep), c.width) if w is None else np.asarray(w, float)[keep])
            turns.append(r["max_turn_deg"]); devs.append(r["max_deviation"])
        written = save_gds(paths["gds"], X, Z, P, W, layer=layer)
        info.update(n_outlines=len(X), max_chord_turn_deg=max(turns), max_chord_sagitta=max(devs),
                    max_grid_rounding=written["max_rounding"], max_chord_deviation=max(devs) + written["max_rounding"],
                    gds_vertices=[2 * len(v) + 1 for v in X])
        print(f"GDS {os.path.basename(paths['gds'])}: drawn from the exact center lines, {len(X)} outlines of "
              f"{', '.join(str(v) for v in info['gds_vertices'])} vertices; largest turn covered by one chord "
              f"{info['max_chord_turn_deg']:.4f} deg; center lines within {info['max_chord_deviation'] * 1e3:.2f} nm of the true curves "
              f"({info['max_chord_sagitta'] * 1e3:.2f} nm chord gap + {info['max_grid_rounding'] * 1e3:.2f} nm from the 1 nm GDS grid)")
        return info
    info.update(c.write_gds(paths["gds"], layer=layer, max_chord_turn=chord))                # replaces RSoft's 32-chord arcs
    if info["max_chord_turn_deg"] > 0:
        print(f"GDS {os.path.basename(paths['gds'])}: largest turn covered by one chord {info['max_chord_turn_deg']:.4f} deg; "
              f"arc edges within {info['max_chord_deviation'] * 1e3:.2f} nm of the true arcs "
              f"({info['max_chord_sagitta'] * 1e3:.2f} nm chord gap + {info['max_grid_rounding'] * 1e3:.2f} nm from the 1 nm GDS grid)")
    else:
        print(f"GDS {os.path.basename(paths['gds'])}: no arcs")
    return info


def scan_dir(paths, scan):
    ''' Folder for the outputs of one scan of a device.

    Parameters
    ----------
    paths : dict
        The device's names (device_paths)
    scan : str
        Label of the scan, e.g. "Wav" or "Wav_Stepz"

    Returns
    -------
    folder : str
        <working_dir>/<name>_scan_<scan>, e.g. ..._scan_Wav
    '''
    return os.path.join(paths["working_dir"], f"{paths['name']}_scan_{scan}")


def _describe_ind(path):
    ''' One line about an .ind file: pathways, segments, length in z, guide widths and Step_z (or why it could not be read). '''
    import re
    import warnings
    try:
        text = open(path, encoding="latin-1").read()
        step = re.search(r"^\s*Step_z\s*=\s*([^\s]+)", text, re.M)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from .circuit import read_ind
            c = read_ind(path)
        z = [v for s in c.segments for v in (s.A[1], s.B[1])]
        widths = sorted({round(w, 3) for s in c.segments for w in (s.wa, s.wb)})
        w = f"{widths[0]:g} um" if len(widths) == 1 else f"{widths[0]:g}-{widths[-1]:g} um"
        n_p, n_s = len(c.pathways), len(c.segments)
        return (f"{n_p} pathway{'s' * (n_p != 1)}, {n_s} segment{'s' * (n_s != 1)}, z {min(z):.3f} to {max(z):.3f} um, guide width {w}"
                + (f", Step_z {step.group(1)}" if step else ""))
    except Exception as e:                                          # noqa: BLE001 - a README line is not worth a crash
        return f"(not read: {type(e).__name__})"


def _describe_gds(path):
    ''' One line about a GDS file: polygons, layers and extent (or why it could not be read). '''
    try:
        from .gds import read_gds_shapes
        shapes = read_gds_shapes(path)
        if not shapes:
            return "no shapes"
        xy = np.vstack([s["xy"] for s in shapes])
        layers = sorted({(s["layer"], s["datatype"]) for s in shapes})
        return (f"{len(shapes)} polygon{'s' * (len(shapes) != 1)} on layer{'s' if len(layers) > 1 else ''} {', '.join(f'{l}/{d}' for l, d in layers)}, "
                f"x {xy[:, 0].min():.3f} to {xy[:, 0].max():.3f} um, y {xy[:, 1].min():.3f} to {xy[:, 1].max():.3f} um")
    except Exception as e:                                          # noqa: BLE001
        return f"(not read: {type(e).__name__})"


def write_readme(device_dir, title, summary, properties=None, file_notes=None, notes=None, filename="README.md", match=None):
    ''' Write a README describing a device folder: what the device is, its properties, and every file and folder in it.

    Each .ind and .gds is described from its contents (pathways, segments, length, widths, Step_z; polygons, layers,
    extent), and recognized by its name: "_unscaled" files have the wafer width, "_scaled" ones the mask width. Folders
    (scan outputs) are listed with their number of runs (.mon files). The shared settings (widths, SIM, the GDS chord limit)
    are listed at the end.

    Parameters
    ----------
    device_dir : str
        The device folder
    title : str
        Heading of the README (e.g. the device name)
    summary : str
        What the device is and what it measures (a paragraph)
    properties : list of str or None
        Bullet points of the device's properties (e.g. arm lengths and delta L)
    file_notes : dict or None
        Extra descriptions, keyed by file or folder name, or by a part of names (e.g. "_scan_" or "elements.csv")
    notes : list of str or None
        Further bullet points (e.g. what Enablence adds)
    filename : str
        Name of the README in device_dir
    match : str or None
        List only the files and folders whose name contains this (for devices that share a folder, e.g. "P-03a")

    Returns
    -------
    path : str
        The README's path
    '''
    import datetime
    file_notes = file_notes or {}

    def extra(name):
        hits = [v for k, v in file_notes.items() if k == name or k in name]
        return (" " + " ".join(hits)) if hits else ""

    lines = [f"# {title}", "", summary.strip(), ""]
    if properties:
        lines += ["## Properties", ""] + [f"- {p}" for p in properties] + [""]
    if notes:
        lines += ["## Notes", ""] + [f"- {n}" for n in notes] + [""]
    lines += ["## Files", ""]
    entries = sorted(os.listdir(device_dir)) if os.path.isdir(device_dir) else []
    for name in entries:
        path = os.path.join(device_dir, name)
        if name == filename or name.startswith((".", "__")) or name.lower().startswith("readme"):
            continue
        if match and match not in name:
            continue
        if os.path.isdir(path):
            files = os.listdir(path)
            runs = sum(f.endswith(".mon") for f in files)
            tables = [f for f in files if f.endswith(".csv")]
            lines.append(f"- `{name}/`: folder of {len(files)} files" + (f", {runs} BeamPROP runs (.mon)" if runs else "")
                         + (f", tables {', '.join(tables)}" if tables else "") + "." + extra(name))
            continue
        stem, ext = os.path.splitext(name)
        tags = stem.split("_")
        scale = (f" Wafer version: widths as fabricated (guides {WAFER_WIDTH:g} um)." if "unscaled" in tags
                 else f" Mask version: every width + {BIAS:g} um bias (guides {MASK_WIDTH:g} um)." if "scaled" in tags else "")
        if ext == ".ind":
            lines.append(f"- `{name}`: RSoft CAD file for BeamPROP: {_describe_ind(path)}.{scale}{extra(name)}")
        elif ext == ".gds":
            lines.append(f"- `{name}`: layout (GDSII, um, 1 nm grid): {_describe_gds(path)}.{scale}{extra(name)}")
        elif ext == ".csv":
            lines.append(f"- `{name}`: table.{extra(name)}")
        elif ext in (".npy",):
            try:
                a = np.load(path)
                lines.append(f"- `{name}`: array {a.shape} ({np.ravel(a)[0]:g} ... {np.ravel(a)[-1]:g}).{extra(name)}")
            except Exception:                                       # noqa: BLE001
                lines.append(f"- `{name}`: array.{extra(name)}")
        else:
            lines.append(f"- `{name}`: {ext[1:] or 'file'} file.{extra(name)}")
    if len(lines) and lines[-1] == "## Files":
        lines.append("(no files yet)")
    lines += ["", "## Shared settings", "",
              f"- Wafer guide width {WAFER_WIDTH:g} um; mask width {MASK_WIDTH:g} um (bias {BIAS:g} um); design wavelength "
              f"{DESIGN_WAVELENGTH:g} um.",
              "- BeamPROP settings written into the .ind files unless stated otherwise: "
              + ", ".join(f"{k} {v:g}" for k, v in SIM.items()) + ".",
              f"- GDS: drawn by rsoft_lib; arcs with chords of at most {MAX_CHORD_TURN:g} deg of turn unless stated otherwise, "
              f"coordinates on a 1 nm grid; each guide one outline (split only at GDSII's 8191-vertex limit, into polygons that "
              f"share their boundary vertices). x is across the chip, y along it.",
              "", f"Generated {datetime.date.today().isoformat()} by rsoft_lib.device_setup.write_readme.", ""]
    out = os.path.join(device_dir, filename)
    os.makedirs(device_dir, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return out


def pathway_summary(c, labels=None):
    ''' One line per pathway of a circuit: its label, start and end points and drawn length, for write_readme.

    Parameters
    ----------
    c : Circuit
        The circuit
    labels : list of str or None
        Name of each pathway, in pathway order (default "pathway 1", ...)

    Returns
    -------
    lines : list of str
    '''
    lines = []
    for k, p in enumerate(c.pathways):
        label = labels[k] if labels and k < len(labels) else f"pathway {p.number}"
        lines.append(f"{label}: from ({p.start[0]:.3f}, {p.start[1]:.3f}) to ({p.end[0]:.3f}, {p.end[1]:.3f}) um, "
                     f"drawn length {c.path_length(p.segments):.3f} um")
    return lines