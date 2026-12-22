# A1-02b and A1-02c: 90-degree crossing witnesses

Two guides from adjacent fibers run straight east past the guides turning down to the device rows; the lower guide then steps down, and the two cross in an X: each turns 45 deg toward the other (Euler bends, R_min = 1400 um, p = 0.2) and 45 deg back, so they cross at 90 deg and leave with their positions swapped. Both continue straight to the output facet at z = 26000 um. The bends add negligible loss, so each device measures the crossing. A1-02b crosses at the full width; in A1-02c each guide is narrowed through the crossing to cut its loss and crosstalk.

## Properties

- A1-02b (fibers 3 and 4, untapered): X 2360.9 um long and 980.0 um tall; the lower guide first steps 853.0 um down; straight between each guide's bends 5.1 um.
- A1-02b upper guide: from (0.000, 0.000) to (980.000, 26000.000) um, drawn length 26283.154 um
- A1-02b lower guide: from (127.000, 0.000) to (0.000, 26000.000) um, drawn length 26511.476 um
- A1-02c (fibers 5 and 6, tapered): X 2795.7 um long and 1414.8 um tall; the lower guide first steps 1287.8 um down; straight between each guide's bends 620.0 um, centered on the crossing: a 300 um cosine taper from 3.4 um down to 1.6 um, 20 um at 1.6 um through the crossing, and a 300 um cosine taper back to 3.4 um; both guides are back to 3.4 um before their bends.
- A1-02c upper guide: from (0.000, 0.000) to (1414.819, 26000.000) um, drawn length 26463.262 um
- A1-02c lower guide: from (127.000, 0.000) to (0.000, 26000.000) um, drawn length 26898.108 um
- Estimated loss per crossing, tapers included: about 0.034 dB untapered (A1-02b), 0.021 dB narrowed to 1.6 um and 0.024 dB narrowed to 2.0 um (A1-02c). The crossing that works best is the one A1-22 will use.
- Widths above are wafer widths; the scaled files add the mask bias to every width, the narrow section included.

## Notes

- 1.6 um is the lithography limit: if Enablence cannot hold a 1.6 um core reliably, use 2.0 um with 200 um tapers. Enablence may substitute their own low-loss crossing (for example, segmented tapers) if they expect it to do better.
- Both crossings sit inside the input cone, which is acceptable for these devices.
- GDS drawn from the exact Euler center lines, with the exact cosine tapers; the .ind files carry the bends fitted with arcs (to 1 nm).

## Files

- `A1-02b_90degCrossingWitness_scaled.gds`: layout (GDSII, um, 1 nm grid): 2 polygons on layer 1/0, x -2.050 to 982.050 um, y 0.000 to 26000.000 um. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `A1-02b_90degCrossingWitness_scaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 188 segments, z 0.000 to 26000.000 um, guide width 4.1 um, Step_z 0.05. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `A1-02b_90degCrossingWitness_unscaled.gds`: layout (GDSII, um, 1 nm grid): 2 polygons on layer 1/0, x -1.700 to 981.700 um, y 0.000 to 26000.000 um. Wafer version: widths as fabricated (guides 3.4 um).
- `A1-02b_90degCrossingWitness_unscaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 188 segments, z 0.000 to 26000.000 um, guide width 3.4 um, Step_z 0.05. Wafer version: widths as fabricated (guides 3.4 um).
- `A1-02c_90degCrossingWitness_tapered_scaled.gds`: layout (GDSII, um, 1 nm grid): 2 polygons on layer 1/0, x -2.050 to 1416.869 um, y 0.000 to 26000.000 um. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `A1-02c_90degCrossingWitness_tapered_scaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 199 segments, z 0.000 to 26000.000 um, guide width 2.3-4.1 um, Step_z 0.05. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `A1-02c_90degCrossingWitness_tapered_unscaled.gds`: layout (GDSII, um, 1 nm grid): 2 polygons on layer 1/0, x -1.700 to 1416.519 um, y 0.000 to 26000.000 um. Wafer version: widths as fabricated (guides 3.4 um).
- `A1-02c_90degCrossingWitness_tapered_unscaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 199 segments, z 0.000 to 26000.000 um, guide width 1.6-3.4 um, Step_z 0.05. Wafer version: widths as fabricated (guides 3.4 um).

## Shared settings

- Wafer guide width 3.4 um; mask width 4.1 um (bias 0.7 um); design wavelength 1.55 um.
- BeamPROP settings written into the .ind files unless stated otherwise: Grid_Size 0.1, Grid_Edge 0.5, Step_z 0.05, pade_order 2, Padding 20, PML_width 5.
- GDS: drawn by rsoft_lib; arcs with chords of at most 0.05 deg of turn unless stated otherwise, coordinates on a 1 nm grid; each guide one outline (split only at GDSII's 8191-vertex limit, into polygons that share their boundary vertices). x is across the chip, y along it.

Generated 2026-12-21 by rsoft_lib.device_setup.write_readme.
