# P-06 bend-phase MZIs

MZIs whose test arm is a wiggle of Euler S-bends, against a straight arm, with the same ΔL as P-05a (their reference, ΔL = 160 um): the phase added by bends. Each wiggle's lateral step is solved so that ΔL is exactly 160 um.

## Properties

- How to read the lengths: every length is a drawn path length along an arm's center line, between the stitch points where Enablence's splitter and combiner fan-outs attach (the two ends of each arm here). A 'total' is the whole arm; the 'partial' lengths named after it are parts of that total; ΔL is the wiggle arm's total minus the straight arm's total. The straight arm's total is also each arm's length along the chip (z).
- P-06a (4 periods of Euler S-bends, R_min = 600 um, p = 0.2): totals 4929.000 um (wiggle arm) and 4769.000 um (straight arm), ΔL = 160.000 um. Partial lengths of the wiggle arm: 4928.552 um curved (the Euler bends; the S-bends follow each other with no straights between them) and 0.448 um of straight at its two ends.
- P-06b (4 periods of Euler S-bends, R_min = 800 um, p = 0.2): totals 5967.000 um (wiggle arm) and 5807.000 um (straight arm), ΔL = 160.000 um. Partial lengths of the wiggle arm: 5966.876 um curved (the Euler bends; the S-bends follow each other with no straights between them) and 0.124 um of straight at its two ends.
- P-06c (4 periods of Euler S-bends, R_min = 1200 um, p = 0.2): totals 7813.494 um (wiggle arm) and 7653.494 um (straight arm), ΔL = 160.000 um. Partial lengths of the wiggle arm: 7813.494 um curved (the Euler bends; the S-bends follow each other with no straights between them) and 0.000 um of straight at its two ends.
- Arms 17 um apart center to center.

## Notes

- GDS drawn from the exact Euler center lines (chords of at most 0.05 deg, within ~1 nm of the curve); a wiggle arm is 2-3 polygons that share their boundary vertices exactly. The .ind files carry the curve fitted with arcs (to 15 nm, under RSoft's 200 segments per pathway).
- Enablence adds the Y-splitter and the output 2x2 MMI.

## Files

- `P-06_BendPhaseMZI.ipynb`: ipynb file.
- `P-06a_BendPhaseMZI_scaled.gds`: layout (GDSII, um, 1 nm grid): 4 polygons on layer 1/0, x -19.050 to 131.537 um, y 0.000 to 4769.000 um. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-06a_BendPhaseMZI_scaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 130 segments, z 0.000 to 4769.000 um, guide width 4.1 um, Step_z 0.05. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-06a_BendPhaseMZI_unscaled.gds`: layout (GDSII, um, 1 nm grid): 4 polygons on layer 1/0, x -18.700 to 131.187 um, y 0.000 to 4769.000 um. Wafer version: widths as fabricated (guides 3.4 um).
- `P-06a_BendPhaseMZI_unscaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 130 segments, z 0.000 to 4769.000 um, guide width 3.4 um, Step_z 0.05. Wafer version: widths as fabricated (guides 3.4 um).
- `P-06b_BendPhaseMZI_scaled.gds`: layout (GDSII, um, 1 nm grid): 4 polygons on layer 1/0, x -19.050 to 144.837 um, y 0.000 to 5807.000 um. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-06b_BendPhaseMZI_scaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 130 segments, z 0.000 to 5807.000 um, guide width 4.1 um, Step_z 0.05. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-06b_BendPhaseMZI_unscaled.gds`: layout (GDSII, um, 1 nm grid): 4 polygons on layer 1/0, x -18.700 to 144.487 um, y 0.000 to 5807.000 um. Wafer version: widths as fabricated (guides 3.4 um).
- `P-06b_BendPhaseMZI_unscaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 130 segments, z 0.000 to 5807.000 um, guide width 3.4 um, Step_z 0.05. Wafer version: widths as fabricated (guides 3.4 um).
- `P-06c_BendPhaseMZI_scaled.gds`: layout (GDSII, um, 1 nm grid): 3 polygons on layer 1/0, x -19.050 to 165.842 um, y 0.000 to 7653.494 um. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-06c_BendPhaseMZI_scaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 130 segments, z 0.000 to 7653.494 um, guide width 4.1 um, Step_z 0.05. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-06c_BendPhaseMZI_unscaled.gds`: layout (GDSII, um, 1 nm grid): 3 polygons on layer 1/0, x -18.700 to 165.492 um, y 0.000 to 7653.494 um. Wafer version: widths as fabricated (guides 3.4 um).
- `P-06c_BendPhaseMZI_unscaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 130 segments, z 0.000 to 7653.494 um, guide width 3.4 um, Step_z 0.05. Wafer version: widths as fabricated (guides 3.4 um).
- `obsolete/`: folder of 7 files.

## Shared settings

- Wafer guide width 3.4 um; mask width 4.1 um (bias 0.7 um); design wavelength 1.55 um.
- BeamPROP settings written into the .ind files unless stated otherwise: Grid_Size 0.1, Grid_Edge 0.5, Step_z 0.05, pade_order 2, Padding 20, PML_width 5.
- GDS: drawn by rsoft_lib; arcs with chords of at most 0.05 deg of turn unless stated otherwise, coordinates on a 1 nm grid; each guide one outline (split only at GDSII's 8191-vertex limit, into polygons that share their boundary vertices). x is across the chip, y along it.

Generated 2026-12-21 by rsoft_lib.device_setup.write_readme.
