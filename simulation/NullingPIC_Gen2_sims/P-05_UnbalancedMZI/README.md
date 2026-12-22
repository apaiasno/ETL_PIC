# P-05 unbalanced MZIs

MZI arms with a circular path-difference bump (plain arcs, no junction offsets) against a straight arm: the references for the bend-phase (P-06) and APD (P-10) MZIs.

## Properties

- How to read the lengths: every length is a drawn path length along an arm's center line, between the stitch points where Enablence's splitter and combiner fan-outs attach (the two ends of each arm here). A 'total' is the whole arm; the 'partial' lengths named after it are parts of that total; ΔL is the bump arm's total minus the straight arm's total. 1 um of path is about one fringe at 1550 nm.
- P-05a (R = 5000 um): totals 8160.000 um (bump arm) and 8000.000 um (straight arm), ΔL = 160.000 um. Partial lengths of the bump arm: 7284.574 um in the bump's four arcs (the curved part, used for the bend correction) and 875.426 um in the bump's straight top.
- P-05b (R = 1400 um): totals 7999.998 um (bump arm) and 7679.998 um (straight arm), ΔL = 320.000 um. Partial lengths of the bump arm: 3952.146 um in the bump's four arcs (the curved part, used for the bend correction) and 367.854 um in the bump's straight top, plus 3679.998 um of plain straight before the bump, in both arms, as long as P-10a's APD (it cancels in ΔL).
- P-05c (R = 1400 um): totals 5640.000 um (bump arm) and 5000.000 um (straight arm), ΔL = 640.000 um. Partial lengths of the bump arm: 5004.435 um in the bump's four arcs (the curved part, used for the bend correction) and 635.565 um in the bump's straight top.
- P-05d (R = 1400 um): totals 7999.998 um (bump arm) and 7679.998 um (straight arm), ΔL = 320.000 um. Partial lengths of the bump arm: 3952.146 um in the bump's four arcs (the curved part, used for the bend correction) and 367.854 um in the bump's straight top, plus 3679.998 um of plain straight before the bump, in both arms, as long as P-10a's APD (it cancels in ΔL).
- Arms 100 um apart center to center.

## Notes

- Enablence adds the input splitter (gen-1 Y-splitter; a 2x2 MMI for P-05d, both inputs to the facet) and the output 2x2 MMI. P-05b and P-05d have identical arms.
- Twin sections are read from P-10's APD tables: P-10a: c_cap40deg_sections.csv (3679.998 um), P-10b: b_cap15deg_sections.csv (2499.999 um).

## Files

- `P-05_UnbalancedMZI.ipynb`: ipynb file.
- `P-05a_UnbalancedMZI_scaled.gds`: layout (GDSII, um, 1 nm grid): 2 polygons on layer 1/0, x -102.050 to 658.062 um, y 0.000 to 8000.000 um. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-05a_UnbalancedMZI_scaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 6 segments, z 0.000 to 8000.000 um, guide width 4.1 um, Step_z 0.05. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-05a_UnbalancedMZI_unscaled.gds`: layout (GDSII, um, 1 nm grid): 2 polygons on layer 1/0, x -101.700 to 657.712 um, y 0.000 to 8000.000 um. Wafer version: widths as fabricated (guides 3.4 um).
- `P-05a_UnbalancedMZI_unscaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 6 segments, z 0.000 to 8000.000 um, guide width 3.4 um, Step_z 0.05. Wafer version: widths as fabricated (guides 3.4 um).
- `P-05b_UnbalancedMZI_scaled.gds`: layout (GDSII, um, 1 nm grid): 2 polygons on layer 1/0, x -102.050 to 670.882 um, y 0.000 to 7679.998 um. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-05b_UnbalancedMZI_scaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 7 segments, z 0.000 to 7679.998 um, guide width 4.1 um, Step_z 0.05. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-05b_UnbalancedMZI_unscaled.gds`: layout (GDSII, um, 1 nm grid): 2 polygons on layer 1/0, x -101.700 to 670.532 um, y 0.000 to 7679.998 um. Wafer version: widths as fabricated (guides 3.4 um).
- `P-05b_UnbalancedMZI_unscaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 7 segments, z 0.000 to 7679.998 um, guide width 3.4 um, Step_z 0.05. Wafer version: widths as fabricated (guides 3.4 um).
- `P-05c_UnbalancedMZI_scaled.gds`: layout (GDSII, um, 1 nm grid): 3 polygons on layer 1/0, x -102.050 to 1047.648 um, y 0.000 to 5000.000 um. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-05c_UnbalancedMZI_scaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 6 segments, z 0.000 to 5000.000 um, guide width 4.1 um, Step_z 0.05. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-05c_UnbalancedMZI_unscaled.gds`: layout (GDSII, um, 1 nm grid): 3 polygons on layer 1/0, x -101.700 to 1047.298 um, y 0.000 to 5000.000 um. Wafer version: widths as fabricated (guides 3.4 um).
- `P-05c_UnbalancedMZI_unscaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 6 segments, z 0.000 to 5000.000 um, guide width 3.4 um, Step_z 0.05. Wafer version: widths as fabricated (guides 3.4 um).
- `P-05d_UnbalancedMZI_scaled.gds`: layout (GDSII, um, 1 nm grid): 2 polygons on layer 1/0, x -102.050 to 670.882 um, y 0.000 to 7679.998 um. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-05d_UnbalancedMZI_scaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 7 segments, z 0.000 to 7679.998 um, guide width 4.1 um, Step_z 0.05. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-05d_UnbalancedMZI_unscaled.gds`: layout (GDSII, um, 1 nm grid): 2 polygons on layer 1/0, x -101.700 to 670.532 um, y 0.000 to 7679.998 um. Wafer version: widths as fabricated (guides 3.4 um).
- `P-05d_UnbalancedMZI_unscaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 7 segments, z 0.000 to 7679.998 um, guide width 3.4 um, Step_z 0.05. Wafer version: widths as fabricated (guides 3.4 um).

## Shared settings

- Wafer guide width 3.4 um; mask width 4.1 um (bias 0.7 um); design wavelength 1.55 um.
- BeamPROP settings written into the .ind files unless stated otherwise: Grid_Size 0.1, Grid_Edge 0.5, Step_z 0.05, pade_order 2, Padding 20, PML_width 5.
- GDS: drawn by rsoft_lib; arcs with chords of at most 0.05 deg of turn unless stated otherwise, coordinates on a 1 nm grid; each guide one outline (split only at GDSII's 8191-vertex limit, into polygons that share their boundary vertices). x is across the chip, y along it.

Generated 2026-12-21 by rsoft_lib.device_setup.write_readme.
