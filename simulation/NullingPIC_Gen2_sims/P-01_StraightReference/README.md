# P-01 straight reference

Two identical straight guides across the full die, the denominator of every throughput measurement. Their facet ends (input and output spot-size converters) must be the same as those of the devices they normalize.

## Properties

- Two straight guides, 14980 um long (the full die), 100 um apart center to center (x = -50 and +50 um); the spacing is to be set by Enablence.
- Both pathways launched; one monitor each.

## Notes

- Enablence cuts the guides at the facets and adds the same facet treatment (SSCs) as the other devices.

## Files

- `P-01_StraightReference.ipynb`: ipynb file.
- `P-01_StraightReference_scaled.gds`: layout (GDSII, um, 1 nm grid): 2 polygons on layer 1/0, x -52.050 to 52.050 um, y 0.000 to 14980.000 um. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-01_StraightReference_scaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 2 segments, z 0.000 to 14980.000 um, guide width 4.1 um, Step_z 0.05. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-01_StraightReference_unscaled.gds`: layout (GDSII, um, 1 nm grid): 2 polygons on layer 1/0, x -51.700 to 51.700 um, y 0.000 to 14980.000 um. Wafer version: widths as fabricated (guides 3.4 um).
- `P-01_StraightReference_unscaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 2 segments, z 0.000 to 14980.000 um, guide width 3.4 um, Step_z 0.05. Wafer version: widths as fabricated (guides 3.4 um).
- `log.txt`: txt file.
- `obsolete/`: folder of 5 files.

## Shared settings

- Wafer guide width 3.4 um; mask width 4.1 um (bias 0.7 um); design wavelength 1.55 um.
- BeamPROP settings written into the .ind files unless stated otherwise: Grid_Size 0.1, Grid_Edge 0.5, Step_z 0.05, pade_order 2, Padding 20, PML_width 5.
- GDS: drawn by rsoft_lib; arcs with chords of at most 0.05 deg of turn unless stated otherwise, coordinates on a 1 nm grid; each guide one outline (split only at GDSII's 8191-vertex limit, into polygons that share their boundary vertices). x is across the chip, y along it.

Generated 2026-12-21 by rsoft_lib.device_setup.write_readme.
