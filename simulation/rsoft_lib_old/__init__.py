''' rsoft_lib: RSoft BeamPROP and FemSIM simulations and RSoft CAD circuits from Python.

Import it as

    import rsoft_lib as rlib

The names below are available as rlib.<name> unless noted; transfer and device_setup are used as modules (rlib.transfer.power,
from rsoft_lib.device_setup import SIM, ...). Each module's own docstring describes it in full.

Modules
-------
_env
    RSoftCircuit (RSoft's circuit class; None without RSoft's Python tools); the install path is
    rlib._env.RSOFT_ROOT
utils
    param_str (scan parameters in file names); interp_pchip is rlib.utils.interp_pchip
symbols
    read_all_symbols, read_symbol, export_symbols: the .ind symbol table
monitors
    MonitorData, read_monitor: BeamPROP .mon files
fields
    FieldData, read_fld, read_mode, write_fld, add_fields, regrid, edge_to_peak_ratio: field and mode files
modes
    mode_field, ex_mode_index, classify_modes, MODE_LIB_DIR: the straight-guide mode library;
    straight_neff, StraightModel: n_eff of straight guides vs wavelength and width
bend_modes
    straight_offset, junction_offset, bend_offsets (and te_mode_index, read_te_mode, read_straight_mode,
    best_offset, mirror_x): bend-to-straight and bend-to-bend offsets;
    get_loss, sbend_loss, build_bend_loss_table, load_loss_table, loss_dB_per_cm_from_neff_imag: bend loss;
    bend_neff, BendModel, build_bend_neff_table, load_bend_neff_table: bend n_eff vs radius and wavelength
materials
    n_clad, material_nk, read_nk, find_material_file: refractive index from RSoft's material files
simulation
    run_sim: set symbols, run, clean up; run_scan, scan_wavelengths, read_scan, read_pathways: run a circuit over a
    parameter grid and read its pathway monitors; estimate_pathways, PathwayEstimates, PathwayEstimate: phase and
    loss of the pathways of a circuit from the n_eff tables
transfer
    Ideal transfer matrices (y_splitter, mmi_2x2, thermo_optic_phase_shifter, pathway, chain, parallel,
    mzi_response, power, fsr), as rlib.transfer.<name>; with estimate_pathways, an interference spectrum
device_setup
    Settings and paths shared by the device scripts (BASE_DIR, WIDTH, DESIGN_WAVELENGTH, WAVELENGTHS, SIM,
    device_paths, export_device, scan_dir)
geometry
    Paths and widths: circular and Euler side-steps (circular_sidestep, euler_sidestep, sidestep_straight, ...),
    S-bends (sbend_lengths, euler_sbend, ...), delay_arm, euler_wave, parallel_path, raised_cosine, cosine_tapers
circuit
    Circuit (add_route, add_path, add_apd, write, export, plot, ...), paths_to_circuit, read_apd_tables,
    apd_pieces, read_apd_elements, apd_element_pieces, read_ind (an .ind file as a Circuit), mzi, radiation_witness, fit_path, arc_end_point, pathway_file_symbols,
    ind2gds (RSoft's GDS export)
gds
    Independent GDS tools: save_gds, read_gds_shapes, gds_waveguides, gds_to_ind
'''
from ._env import RSoftCircuit
from .utils import param_str
from .symbols import read_all_symbols, read_symbol, export_symbols
from .monitors import MonitorData, read_monitor
from .fields import (FieldData, read_fld, read_mode, write_fld, add_fields, regrid,
                     edge_to_peak_ratio)
from .modes import MODE_LIB_DIR, ex_mode_index, mode_field, classify_modes, StraightModel, straight_neff
from .bend_modes import (BEND_MODE_DIR, BEND_MODE_ROOT, te_mode_index, read_te_mode,
                         read_straight_mode, best_offset, straight_offset, junction_offset, mirror_x, bend_offsets,
                         BEND_LOSS_CSV, load_loss_table, get_loss, sbend_loss,
                         loss_dB_per_cm_from_neff_imag, build_bend_loss_table,
                         BEND_NEFF_CSV, BendModel, bend_neff, build_bend_neff_table, load_bend_neff_table)
from .materials import n_clad, material_nk, read_nk, find_material_file
from .simulation import run_sim, run_scan, scan_wavelengths, read_pathways, read_scan, estimate_pathways, PathwayEstimate, PathwayEstimates
from . import transfer
from . import device_setup
from .geometry import (sbend_lengths, euler_sbend, euler_sidestep, euler_ramp_length, euler_sbend_from_ramp, euler_sbend_fixed_ramp,
                       bend_curvature, parallel_path, path_list, eval_width, sidestep_offset, sidestep_straight, sidestep_angle, circular_sidestep,
                       delay_arm_parameters, delay_arm, euler_wave, raised_cosine, cosine_tapers)
from .circuit import Circuit, mzi, radiation_witness, read_apd_tables, apd_pieces, read_apd_elements, apd_element_pieces, read_ind, paths_to_circuit, arc_end_point, fit_path, pathway_file_symbols, ind2gds
from .gds import save_gds, read_gds_shapes, gds_waveguides, gds_to_ind

__all__ = [
    "RSoftCircuit", "param_str",
    "read_all_symbols", "read_symbol", "export_symbols",
    "MonitorData", "read_monitor",
    "FieldData", "read_fld", "read_mode", "write_fld", "add_fields", "regrid", "edge_to_peak_ratio",
    "MODE_LIB_DIR", "ex_mode_index", "mode_field", "classify_modes", "StraightModel", "straight_neff",
    "BEND_MODE_DIR", "BEND_MODE_ROOT", "te_mode_index", "read_te_mode", "read_straight_mode", "best_offset",
    "straight_offset", "junction_offset", "mirror_x", "bend_offsets",
    "BEND_LOSS_CSV", "load_loss_table", "get_loss", "sbend_loss", "loss_dB_per_cm_from_neff_imag",
    "build_bend_loss_table", "BEND_NEFF_CSV", "BendModel", "bend_neff", "build_bend_neff_table", "load_bend_neff_table",
    "n_clad", "material_nk", "read_nk", "find_material_file",
    "run_sim", "run_scan", "scan_wavelengths", "read_pathways", "read_scan", "estimate_pathways", "PathwayEstimate", "PathwayEstimates", "transfer", "device_setup",
    "sbend_lengths", "euler_sbend", "euler_sidestep", "euler_ramp_length", "euler_sbend_from_ramp", "euler_sbend_fixed_ramp", "bend_curvature",
    "parallel_path", "path_list", "eval_width", "sidestep_offset", "sidestep_straight", "sidestep_angle", "circular_sidestep", "delay_arm_parameters",
    "delay_arm", "euler_wave", "raised_cosine", "cosine_tapers",
    "Circuit", "mzi", "radiation_witness", "read_apd_tables", "apd_pieces", "read_apd_elements", "apd_element_pieces", "read_ind", "paths_to_circuit", "arc_end_point", "fit_path", "pathway_file_symbols", "ind2gds",
    "save_gds", "read_gds_shapes", "gds_waveguides", "gds_to_ind",
]