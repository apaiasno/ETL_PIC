''' Settings and paths shared by the NullingPIC Gen2 device scripts (P-00, P-02, P-03, P-05, ...).

Every device is written, simulated and analysed with the settings below, so change a numerical setting here once
rather than in each script. The straight reference (P-00/P-01) normalizes the other devices only if it is run with the
same settings. Use from a device script as

    from rsoft_lib.device_setup import SIM, WAVELENGTHS, WIDTH, device_paths, export_device, scan_dir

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

from .modes import mode_field

BASE_DIR = r"D:\DATA\ETL_PIC\simulation\NullingPIC_Gen2_sims"

WIDTH = 3.4                                   # um, default guide width (and height) of every device
WAFER_WIDTH = WIDTH                           # um, default guide width on wafer
BIAS = 0.7                                    # um, mask bias scaling
MASK_WIDTH = WAFER_WIDTH + BIAS               # um, default guide width on mask
DESIGN_WAVELENGTH = 1.55                      # um, the wavelength written into the .ind files
WAVELENGTHS = [1.45, 1.50, 1.55, 1.60, 1.65]  # um, the BeamPROP scan; each must be in the straight mode library

# Numerical settings of every BeamPROP run (Circuit.write options). Step_z and pade_order as chosen in the S-bend convergence study.
SIM = dict(Grid_Size=0.1, Grid_Edge=0.5, Step_z=0.1, pade_order=2, Padding=20.0, PML_width=5.0)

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


def export_device(c, paths, layer=1):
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
                    launch_files=[mode] * n, monitor_files=[mode] * n, **SIM)
    info.update(c.write_gds(paths["gds"], layer=layer, max_chord_turn=MAX_CHORD_TURN))     # replaces RSoft's 32-chord arcs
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