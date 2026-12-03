# rsoft_lib

Python tools for designing photonic circuits in RSoft CAD, running BeamPROP and FemSIM from Python, and analysing the results. It is built for low-contrast doped-silica waveguides (3.4 × 3.4 µm, contrast 1.02) around 1.55 µm, and is used by the NullingPIC Gen2 device scripts.

What it does:

- **Builds circuits** as RSoft `.ind` files from Python: straight guides, raised-cosine tapers and circular arcs (with bend-to-straight offsets), Euler bends, side-steps, delay arms, MMIs and achromatic phase delays. Exports them to GDS with RSoft's own export.
- **Runs simulations** with BeamPROP or FemSIM, sets symbols per run, and scans over wavelength or any symbol, with the right launch and monitor mode files for each wavelength.
- **Reads results**: monitor files, field and mode files, symbol tables, material index files.
- **Estimates before simulating**: the phase and loss of every pathway of a circuit from the straight-guide and bend n_eff tables, and the interference spectrum of a circuit from ideal transfer matrices.

Every function has a docstring with its parameters, return values and units: `help(rlib.Circuit.add_route)`, or `help(rlib)` for an overview.

## Requirements

- Python 3.9 or newer with numpy, scipy, pandas and matplotlib.
- RSoft (developed with 2024.09-SP2-3) with its Python tools (`rstools`), for running simulations, checking written files with RSoft's parser, and GDS export. Without RSoft, `rsoft_lib.RSoftCircuit` is `None`, and the rest still works: building and writing circuits, geometry, estimates, and reading files.

## Installation and configuration

Put the `rsoft_lib` folder somewhere on your Python path (for example next to your device scripts), then:

```python
import rsoft_lib as rlib
```

Set these paths for your machine. They are constants near the top of each module:

| Module | Constant | What it is |
|---|---|---|
| `_env.py` | `RSOFT_ROOT` | RSoft install folder (or set the `RSOFT_ROOT` environment variable) |
| `modes.py` | `MODE_LIB_DIR` | Straight-waveguide mode library (FemSIM, per wavelength and width) |
| `bend_modes.py` | `BEND_MODE_DIR`, `BEND_LOSS_CSV`, `BEND_NEFF_CSV` | FemSIM bend scan, and the two tables built from it |
| `circuit.py` | `DEFAULT_MODE_FILE` | Mode file used as launch and monitor field when none is given |
| `device_setup.py` | `BASE_DIR`, `WIDTH`, `DESIGN_WAVELENGTH`, `WAVELENGTHS`, `SIM` | Folder and shared settings of the device scripts |

After replacing module files, delete `rsoft_lib/__pycache__` and restart the Python kernel. The modules import each other, so replace them together.

## Data files

The n_eff estimates, bend offsets and mode files come from two FemSIM scans:

- **Straight guides** (`MODE_LIB_DIR`), one set per wavelength and width:
  `StraightWaveguide_Wav1p550_Width3p400.nef` (n_eff of each mode), `..._ex.m00`, `..._ex.m01` (mode fields).
  The width range of this library limits what the estimates can resolve: widths outside it are clamped to the nearest, with a warning.
- **Bends** (`BEND_MODE_DIR`), one set per wavelength and radius:
  `StraightWaveguide_simulatedBend_Wav1p550_Radius1400p000.mon`, `.nef`, `_ex.m00`, ...

Build the bend n_eff table once from the bend scan, before the first estimate:

```python
rlib.build_bend_neff_table(csv_path=rlib.BEND_NEFF_CSV)
```

Parameter values in file names use `param_str`: 1.55 → `1p550`, 1400 → `1400p000`.

## Quick start

### Build, write and plot a circuit

```python
import numpy as np
import rsoft_lib as rlib

c = rlib.Circuit(width=3.4, orientation="extended")

# a straight, a circular side-step with bend offsets at 1.55 um, a raised-cosine taper, and a straight
r = c.add_route(0.0, 0.0, 0.0, [("line", 100),
                                ("arc", 1400, 20), ("line", 500), ("arc", 1400, -20),
                                ("taper", 250, 2.4), ("line", 100, 2.4), ("taper", 250, 3.4),
                                ("line", 100)],
                offset_wavelength=1.55)
c.add_pathway(r["segments"], launch=True)

c.write("sidestep.ind")                       # or c.export("sidestep.ind", "sidestep.gds")
c.plot(labels=["side-step"])
```

### Euler bends and other sampled paths

Geometry functions return sampled paths `(x, z, phi)`. `add_path` fits them with lines and arcs (exact for straight and circular parts, within `tol` elsewhere):

```python
xe, ze, pe, step = rlib.euler_sidestep(1400.0, 60.0, 0.5, offset=3360.0, return_params=True)
c2 = rlib.Circuit(orientation="extended")
part = c2.add_path(xe, ze + 100.0, pe, tol=1e-3)
lead = c2.line((0.0, 0.0), (0.0, 100.0))
c2.add_pathway([lead, *part["segments"]], launch=True)
print(len(part["segments"]), "segments,", part["max_deviation"] * 1e3, "nm from the curve")
```

### Device scripts

`device_setup` keeps the settings shared by all devices, so every device is written and simulated the same way:

```python
from rsoft_lib.device_setup import SIM, WIDTH, DESIGN_WAVELENGTH, WAVELENGTHS, device_paths, export_device, scan_dir

paths = device_paths(r"D:\...\P-05_UnbalancedMZI", "P-05b_UnbalancedMZI")   # folder and file names
export_device(c, paths)                                                      # .ind with SIM settings, and its GDS
```

### Run a wavelength scan and read it

```python
runs = rlib.run_scan(paths["ind"], scan_dir(paths, "Wav"), paths["name"], {"Wav": WAVELENGTHS}, symbols=SIM)
table, traces = rlib.read_scan(runs)          # power and phase of every pathway at the end, and along z
```

`run_scan` sets the launch and monitor mode files of every pathway for each wavelength, checks that every symbol exists in the `.ind` before running anything, and skips points whose `.mon` file already exists, so an interrupted scan can be resumed.

### Estimate a spectrum before simulating

```python
wl = np.linspace(1.45, 1.65, 2001)
est = rlib.estimate_pathways(c_mzi, wl)       # phase and loss of each pathway from the n_eff tables
T = rlib.transfer.mzi_response(wl, rlib.transfer.pathway(est, 1), rlib.transfer.pathway(est, 2), splitter="y", combiner="mmi")
P = rlib.transfer.power(T)                    # (n_wavelengths, n_outputs)
dphi = est.difference(1, 2)["phase"]          # rad, unwrapped
fsr = rlib.transfer.fsr(wl, dphi)             # um
```

### Estimate the pathways of an existing .ind file

`read_ind` reads any `.ind` file, including ones drawn in RSoft CAD (symbol expressions, `rel begin/end segment` positions, `ARC_IANGLE`, `ARC_FREE` and `ARC_SBEND` arcs, user tapers), into a `Circuit`:

```python
c = rlib.read_ind(r"D:\...\P-03a_RadiationWitness_circular.ind")
est = rlib.estimate_pathways(c, [1.45, 1.50, 1.55, 1.60, 1.65])
print(est)                                    # length, phase, n_eff and loss of every pathway (first wavelength)
print({k: e.loss_dB for k, e in est.items()}) # loss (dB) of every pathway at every wavelength
```

Circuit references (imported GDS layouts) are not read: their guides are missing, with a warning.

## Modules

| Module | Main contents |
|---|---|
| `circuit` | `Circuit` (`add_route`, `add_path`, `add_sidestep`, `add_sbend`, `add_delay_arm`, `add_apd`, `add_mmi`, `write`, `export`, `plot`), `read_ind` (an existing `.ind` file as a `Circuit`), `paths_to_circuit`, `read_apd_tables`, `apd_pieces`, `mzi`, `ind2gds` |
| `geometry` | Sampled paths and widths: `euler_sidestep`, `circular_sidestep`, `euler_sbend`, `delay_arm`, `euler_wave`, `parallel_path`, `sidestep_straight`, `cosine_tapers`, `raised_cosine` |
| `simulation` | `run_sim`, `run_scan`, `scan_wavelengths`, `read_scan`, `read_pathways`, `estimate_pathways` |
| `transfer` | Ideal transfer matrices: `y_splitter`, `mmi_2x2`, `thermo_optic_phase_shifter`, `pathway`, `chain`, `parallel`, `mzi_response`, `power`, `fsr` (use as `rlib.transfer.<name>`) |
| `modes` | Straight-guide mode library: `mode_field`, `straight_neff`, `StraightModel`, `classify_modes` |
| `bend_modes` | Bend offsets (`straight_offset`, `junction_offset`, `bend_offsets`), bend loss (`get_loss`, `sbend_loss`), bend n_eff (`bend_neff`, `BendModel`, `build_bend_neff_table`) |
| `device_setup` | Shared settings and paths of the device scripts (use as a module) |
| `fields` | `FieldData`, `read_fld`, `read_mode`, `write_fld`, `add_fields`, `regrid` |
| `monitors` | `MonitorData`, `read_monitor` |
| `symbols` | `read_all_symbols`, `read_symbol`, `export_symbols` |
| `materials` | `n_clad`, `material_nk` (index from RSoft's material data files) |
| `gds` | Independent GDS tools: `save_gds`, `read_gds_shapes`, `gds_waveguides`, `gds_to_ind` |
| `utils`, `_env` | `param_str`, `parse_param`, `interp_pchip`; `RSOFT_ROOT`, `RSoftCircuit` |

`python -m rsoft_lib <file.fld>` prints the edge-to-peak amplitude ratio of a field file, a quick check that the simulation domain is large enough.

## Conventions

- **Units**: lengths in µm, wavelengths in µm.
- **Axes**: z is the propagation direction, x is lateral. GDS files have x across and y along the propagation.
- **Angles**: headings in degrees from +z toward +x in circuit and side-step arguments; the `phi` arrays of sampled paths are in radians. An arc's turn is positive toward +x.
- **Phase**: `estimate_pathways` and `transfer` use radians. BeamPROP monitors (`read_pathways`, `read_scan`) and field files use degrees, as RSoft writes them.
- **Numbering**: segments and pathways use RSoft's numbers, from 1: `c.segment(n)`, `c.pathway(k)`, `c.pathway_segments(k)`. The lists `c.segments` and `c.pathways` are 0-based.
- **Segment type**: `Circuit(orientation="extended")` writes every segment as RSoft's Extended type, whose width is measured across the guide at any heading. A z-axis segment keeps its width along x, so a tilted straight narrows as cos(angle). Use "extended" for anything with steep headings, and set RSoft CAD's Import/Export Resolution to 0.001 µm so curves are drawn finely.
- **Bend offsets**: `add_route(..., offset_wavelength=...)` draws each arc concentric with its nominal path and closer to its centre by `straight_offset(R, wavelength)`, so the guide steps perpendicular to itself at every arc junction (sum of the offsets between opposite turns, difference between same turns). `junction_offset` gives the full-overlap value of an arc-to-arc step if the first-order rule is not accurate enough.

## Choosing how to build a guide

- **`add_route`** for anything made of straights, tapers and circular arcs: exact, one segment per piece, with bend offsets.
- **`add_path`** for curves that exist only as points (Euler bends, parallel curves, waves): fitted with lines and arcs, with widths given as one value, per point, or as a function of path length (`cosine_tapers`).
- Both return segment numbers, so pieces from each can go in one pathway.

## Limitations and notes

- **Pathway length**: RSoft rejected a pathway at its 201st segment, so the library limits pathways to 200 segments (`MAX_PATHWAY_SEGMENTS`). This is inferred from RSoft's error, not documented. Fit Euler bends with a larger `tol` if a pathway gets too long.
- **Steep headings**: BeamPROP propagates along +z, so it cannot simulate guides at or beyond 90° from z (for example 90° crossings or 90° side-steps). The layout and GDS are still correct.
- **Estimates**: `estimate_pathways` integrates n_eff along each segment's centre line. It leaves out mismatch at junctions, coupling in MMIs, and anything outside the pathway's segments. It assumes the bend n_eff refers to the guide centre. Results are only as good as the width and radius range of the n_eff tables (warnings flag clamped widths and extrapolated radii).
- **Materials**: the index of the core and cladding is read live from RSoft's `SiO2_nk.dat`. The other material constants (dispersion, thermo-optic, stress-optic) are a fixed copy of RSoft's 2022 SiO2 entry in `circuit.MATERIAL_TEMPLATE`. RSoft's Python API in 2024.09 cannot load library materials.
- **Widths on arcs**: a width change along an arc is written as a linear taper along the arc. How RSoft interpolates it has not been checked.
- **Merging Euler segments**: RSoft has no Euler segment type, so Euler bends are fitted with many arcs.