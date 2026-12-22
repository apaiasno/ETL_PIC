# P-07 width MZIs

MZIs with a width section on the straight arm and the identical ΔL = 160 um bump on the other arm. P-07ref has no width section and no tapers.

## Properties

- How to read the lengths: every length is a drawn path length along an arm's center line, between the stitch points where Enablence's splitter and combiner fan-outs attach (the two ends of each arm here). A 'total' is the whole arm; the 'partial' lengths named after it are parts of that total; ΔL is the bump arm's total minus the straight arm's total.
- P-07a: totals 3660.000 um (bump arm) and 3500.000 um (straight arm), ΔL = 160.000 um. Partial lengths of the bump arm: 3127.089 um in the bump's four arcs, and 500 um before the bump holding two 250 um raised-cosine tapers back to back (3.4 -> 3.2 -> 3.4 um). Partial lengths of the straight arm: the width section, 1382 um at 3.2 um wide, between the same two tapers (500 um), and 1618.000 um at 3.4 um. The tapers' phase cancels between the arms, so the device measures the width section alone.
- P-07b: totals 3660.000 um (bump arm) and 3500.000 um (straight arm), ΔL = 160.000 um. Partial lengths of the bump arm: 3127.089 um in the bump's four arcs, and 500 um before the bump holding two 250 um raised-cosine tapers back to back (3.4 -> 3.6 -> 3.4 um). Partial lengths of the straight arm: the width section, 1529 um at 3.6 um wide, between the same two tapers (500 um), and 1471.000 um at 3.4 um. The tapers' phase cancels between the arms, so the device measures the width section alone.
- P-07c: totals 3660.000 um (bump arm) and 3500.000 um (straight arm), ΔL = 160.000 um. Partial lengths of the bump arm: 3127.089 um in the bump's four arcs, and 500 um before the bump holding two 250 um raised-cosine tapers back to back (3.4 -> 4 -> 3.4 um). Partial lengths of the straight arm: the width section, 560 um at 4 um wide, between the same two tapers (500 um), and 2440.000 um at 3.4 um. The tapers' phase cancels between the arms, so the device measures the width section alone.
- P-07ref: totals 3660.000 um (bump arm) and 3500.000 um (straight arm), ΔL = 160.000 um. Partial lengths of the bump arm: 3127.089 um in the bump's four arcs, and 500 um of plain straight before the bump. The straight arm is plain 3.4 um guide (no tapers).
- Bump: R = 1400 um, 3000 um long, excursion 425.3 um, identical in every variant; arms 17 um apart center to center.
- Widths above are wafer widths; the scaled files add the mask bias to every width, the width sections included.

## Notes

- Enablence adds the Y-splitter and the output 2x2 MMI.

## Files

- `P-07_WidthMZI.ipynb`: ipynb file.
- `P-07a_WidthMZI_scaled.gds`: layout (GDSII, um, 1 nm grid): 2 polygons on layer 1/0, x -19.050 to 427.372 um, y 0.000 to 3500.000 um. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-07a_WidthMZI_scaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 12 segments, z 0.000 to 3500.000 um, guide width 3.9-4.1 um, Step_z 0.05. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-07a_WidthMZI_unscaled.gds`: layout (GDSII, um, 1 nm grid): 2 polygons on layer 1/0, x -18.700 to 427.022 um, y 0.000 to 3500.000 um. Wafer version: widths as fabricated (guides 3.4 um).
- `P-07a_WidthMZI_unscaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 12 segments, z 0.000 to 3500.000 um, guide width 3.2-3.4 um, Step_z 0.05. Wafer version: widths as fabricated (guides 3.4 um).
- `P-07b_WidthMZI_scaled.gds`: layout (GDSII, um, 1 nm grid): 2 polygons on layer 1/0, x -19.150 to 427.372 um, y 0.000 to 3500.000 um. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-07b_WidthMZI_scaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 12 segments, z 0.000 to 3500.000 um, guide width 4.1-4.3 um, Step_z 0.05. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-07b_WidthMZI_unscaled.gds`: layout (GDSII, um, 1 nm grid): 2 polygons on layer 1/0, x -18.800 to 427.022 um, y 0.000 to 3500.000 um. Wafer version: widths as fabricated (guides 3.4 um).
- `P-07b_WidthMZI_unscaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 12 segments, z 0.000 to 3500.000 um, guide width 3.4-3.6 um, Step_z 0.05. Wafer version: widths as fabricated (guides 3.4 um).
- `P-07c_WidthMZI_scaled.gds`: layout (GDSII, um, 1 nm grid): 2 polygons on layer 1/0, x -19.350 to 427.372 um, y 0.000 to 3500.000 um. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-07c_WidthMZI_scaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 12 segments, z 0.000 to 3500.000 um, guide width 4.1-4.7 um, Step_z 0.05. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-07c_WidthMZI_unscaled.gds`: layout (GDSII, um, 1 nm grid): 2 polygons on layer 1/0, x -19.000 to 427.022 um, y 0.000 to 3500.000 um. Wafer version: widths as fabricated (guides 3.4 um).
- `P-07c_WidthMZI_unscaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 12 segments, z 0.000 to 3500.000 um, guide width 3.4-4 um, Step_z 0.05. Wafer version: widths as fabricated (guides 3.4 um).
- `P-07ref_WidthMZI_scaled.gds`: layout (GDSII, um, 1 nm grid): 2 polygons on layer 1/0, x -19.050 to 427.372 um, y 0.000 to 3500.000 um. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-07ref_WidthMZI_scaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 7 segments, z 0.000 to 3500.000 um, guide width 4.1 um, Step_z 0.05. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-07ref_WidthMZI_unscaled.gds`: layout (GDSII, um, 1 nm grid): 2 polygons on layer 1/0, x -18.700 to 427.022 um, y 0.000 to 3500.000 um. Wafer version: widths as fabricated (guides 3.4 um).
- `P-07ref_WidthMZI_unscaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 7 segments, z 0.000 to 3500.000 um, guide width 3.4 um, Step_z 0.05. Wafer version: widths as fabricated (guides 3.4 um).
- `obsolete/`: folder of 3 files.

## Shared settings

- Wafer guide width 3.4 um; mask width 4.1 um (bias 0.7 um); design wavelength 1.55 um.
- BeamPROP settings written into the .ind files unless stated otherwise: Grid_Size 0.1, Grid_Edge 0.5, Step_z 0.05, pade_order 2, Padding 20, PML_width 5.
- GDS: drawn by rsoft_lib; arcs with chords of at most 0.05 deg of turn unless stated otherwise, coordinates on a 1 nm grid; each guide one outline (split only at GDSII's 8191-vertex limit, into polygons that share their boundary vertices). x is across the chip, y along it.

Generated 2026-12-21 by rsoft_lib.device_setup.write_readme.
