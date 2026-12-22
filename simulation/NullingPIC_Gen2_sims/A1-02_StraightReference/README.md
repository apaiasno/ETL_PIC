# A1-02 straight reference

A single straight guide across the passive chip.

## Properties

- Straight guide, 26000 um long.

## Files

- `A1-02_StraightReference.ipynb`: ipynb file.
- `A1-02_StraightReference_scaled.gds`: layout (GDSII, um, 1 nm grid): 1 polygon on layer 1/0, x -2.050 to 2.050 um, y 0.000 to 26000.000 um. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `A1-02_StraightReference_scaled.ind`: RSoft CAD file for BeamPROP: 1 pathway, 1 segment, z 0.000 to 26000.000 um, guide width 4.1 um, Step_z 0.05. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `A1-02_StraightReference_unscaled.gds`: layout (GDSII, um, 1 nm grid): 1 polygon on layer 1/0, x -1.700 to 1.700 um, y 0.000 to 26000.000 um. Wafer version: widths as fabricated (guides 3.4 um).
- `A1-02_StraightReference_unscaled.ind`: RSoft CAD file for BeamPROP: 1 pathway, 1 segment, z 0.000 to 26000.000 um, guide width 3.4 um, Step_z 0.05. Wafer version: widths as fabricated (guides 3.4 um).

## Shared settings

- Wafer guide width 3.4 um; mask width 4.1 um (bias 0.7 um); design wavelength 1.55 um.
- BeamPROP settings written into the .ind files unless stated otherwise: Grid_Size 0.1, Grid_Edge 0.5, Step_z 0.05, pade_order 2, Padding 20, PML_width 5.
- GDS: drawn by rsoft_lib; arcs with chords of at most 0.05 deg of turn unless stated otherwise, coordinates on a 1 nm grid; each guide one outline (split only at GDSII's 8191-vertex limit, into polygons that share their boundary vertices). x is across the chip, y along it.

Generated 2026-12-21 by rsoft_lib.device_setup.write_readme.
