# A1-03 side-step

A single guide with one Euler side-step (S-bend drop) and no device, across the full die (26000 um): the loss of the vertical route alone.

## Properties

- Side-step: 6000 um across, made of two Euler bends (R_min = 1400 um, p = 0.2), each turning 90 deg and moving the guide 1625.5 um across, with a 2749.0 um straight between them; 3251.0 um long in z.
- Input straight 100 um; output straight 22649.0 um to the output facet at z = 26000 um.
- guide: from (0.000, 0.000) to (6000.000, 26000.000) um, drawn length 30775.944 um

## Notes

- GDS drawn from the exact Euler center line; the .ind files carry the curve fitted with arcs (to 1 nm).
- With 90 deg bends the straight between them runs across the chip (along x), which BeamPROP cannot propagate through: these files are for the layout.
- A routing witness: one guide from fiber 13 that follows the vertical route as the devices do, to a narrow row centered about 7.0 mm below the top edge (between A1-13 and A1-11), then straight to the output facet. There is no device in it.

## Files

- `A1-03_SideStep.gds`: layout (GDSII, um, 1 nm grid): 177 polygons on layer 1/0, x -1.700 to 6001.701 um, y 0.000 to 4165.500 um.
- `A1-03_SideStep.ind`: RSoft CAD file for BeamPROP: 1 pathway, 177 segments, z 0.000 to 4165.500 um, guide width 3.4 um, Step_z 0.1.
- `A1-03_SideStep.ipynb`: ipynb file.
- `A1-03_SideStep_scaled.gds`: layout (GDSII, um, 1 nm grid): 1 polygon on layer 1/0, x -2.050 to 6002.050 um, y 0.000 to 26000.000 um. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `A1-03_SideStep_scaled.ind`: RSoft CAD file for BeamPROP: 1 pathway, 101 segments, z 0.000 to 26000.000 um, guide width 4.1 um, Step_z 0.05. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `A1-03_SideStep_unscaled.gds`: layout (GDSII, um, 1 nm grid): 1 polygon on layer 1/0, x -1.700 to 6001.700 um, y 0.000 to 26000.000 um. Wafer version: widths as fabricated (guides 3.4 um).
- `A1-03_SideStep_unscaled.ind`: RSoft CAD file for BeamPROP: 1 pathway, 101 segments, z 0.000 to 26000.000 um, guide width 3.4 um, Step_z 0.05. Wafer version: widths as fabricated (guides 3.4 um).

## Shared settings

- Wafer guide width 3.4 um; mask width 4.1 um (bias 0.7 um); design wavelength 1.55 um.
- BeamPROP settings written into the .ind files unless stated otherwise: Grid_Size 0.1, Grid_Edge 0.5, Step_z 0.05, pade_order 2, Padding 20, PML_width 5.
- GDS: drawn by rsoft_lib; arcs with chords of at most 0.05 deg of turn unless stated otherwise, coordinates on a 1 nm grid; each guide one outline (split only at GDSII's 8191-vertex limit, into polygons that share their boundary vertices). x is across the chip, y along it.

Generated 2026-12-21 by rsoft_lib.device_setup.write_readme.
