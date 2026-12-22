# P-10 APD MZIs

MZIs with an achromatic phase delay (APD) in both arms, then P-05b's ΔL = 320 um bump on one arm (P-05b and P-05d are their reference). The _APDsection_ files hold the APD alone.

## Properties

- How to read the lengths: every length is a drawn path length along an arm's center line, between the stitch points where Enablence's splitter and combiner fan-outs attach (the two ends of each arm here). A 'total' is the whole arm; the 'partial' lengths named after it are parts of that total; ΔL is the bump arm's total (the bottom arm) minus the straight arm's total (the top arm).
- P-10a: totals 7999.998 um (bump arm) and 7679.998 um (straight arm), ΔL = 320.000 um. Partial lengths: the APD, 3679.998 um in each arm (equal arm lengths, so it adds nothing to ΔL; its phase comes from the widths), then the bump, 4320.000 um on the bump arm (3952.146 um of it in the four arcs), and a straight 4000.000 um on the straight arm. APD from c_cap40deg_sections.csv (17 and 17 elements in the top and bottom arms).
- P-10b: totals 6819.999 um (bump arm) and 6499.999 um (straight arm), ΔL = 320.000 um. Partial lengths: the APD, 2499.999 um in each arm (equal arm lengths, so it adds nothing to ΔL; its phase comes from the widths), then the bump, 4320.000 um on the bump arm (3952.146 um of it in the four arcs), and a straight 4000.000 um on the straight arm. APD from b_cap15deg_sections.csv (17 and 17 elements in the top and bottom arms).
- Bump: R = 1400 um, arcs 40.436 deg, flat top 367.854 um, 4000 um long; arms 100 um apart center to center.
- APD widths as simulated (no bias) in the unscaled files; the mask bias added to every width in the scaled files.

## Notes

- Enablence adds the Y-splitter and the output 2x2 MMI, and the trim heaters if they belong to this device.

## Files

- `P-10_APDMZI.ipynb`: ipynb file.
- `P-10a_APDMZI_scaled.gds`: layout (GDSII, um, 1 nm grid): 2 polygons on layer 1/0, x -53.700 to 720.882 um, y 0.000 to 7679.998 um. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-10a_APDMZI_scaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 40 segments, z 0.000 to 7679.998 um, guide width 3.05-7.4 um, Step_z 0.05. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-10a_APDMZI_unscaled.gds`: layout (GDSII, um, 1 nm grid): 2 polygons on layer 1/0, x -53.350 to 720.532 um, y 0.000 to 7679.998 um. Wafer version: widths as fabricated (guides 3.4 um).
- `P-10a_APDMZI_unscaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 40 segments, z 0.000 to 7679.998 um, guide width 2.35-6.7 um, Step_z 0.05. Wafer version: widths as fabricated (guides 3.4 um).
- `P-10a_APDsection_scaled.gds`: layout (GDSII, um, 1 nm grid): 2 polygons on layer 1/0, x -53.700 to 52.875 um, y 0.000 to 3679.998 um. Mask version: every width + 0.7 um bias (guides 4.1 um). The APD section alone (both arms).
- `P-10a_APDsection_scaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 34 segments, z 0.000 to 3679.998 um, guide width 3.05-7.4 um, Step_z 0.05. Mask version: every width + 0.7 um bias (guides 4.1 um). The APD section alone (both arms).
- `P-10a_APDsection_unscaled.gds`: layout (GDSII, um, 1 nm grid): 2 polygons on layer 1/0, x -53.350 to 52.525 um, y 0.000 to 3679.998 um. Wafer version: widths as fabricated (guides 3.4 um). The APD section alone (both arms).
- `P-10a_APDsection_unscaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 34 segments, z 0.000 to 3679.998 um, guide width 2.35-6.7 um, Step_z 0.05. Wafer version: widths as fabricated (guides 3.4 um). The APD section alone (both arms).
- `P-10b_APDMZI_scaled.gds`: layout (GDSII, um, 1 nm grid): 2 polygons on layer 1/0, x -53.700 to 720.882 um, y 0.000 to 6499.999 um. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-10b_APDMZI_scaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 40 segments, z 0.000 to 6499.999 um, guide width 3.05-7.4 um, Step_z 0.05. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-10b_APDMZI_unscaled.gds`: layout (GDSII, um, 1 nm grid): 2 polygons on layer 1/0, x -53.350 to 720.532 um, y 0.000 to 6499.999 um. Wafer version: widths as fabricated (guides 3.4 um).
- `P-10b_APDMZI_unscaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 40 segments, z 0.000 to 6499.999 um, guide width 2.35-6.7 um, Step_z 0.05. Wafer version: widths as fabricated (guides 3.4 um).
- `P-10b_APDsection_scaled.gds`: layout (GDSII, um, 1 nm grid): 2 polygons on layer 1/0, x -53.700 to 52.975 um, y 0.000 to 2499.999 um. Mask version: every width + 0.7 um bias (guides 4.1 um). The APD section alone (both arms).
- `P-10b_APDsection_scaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 34 segments, z 0.000 to 2499.999 um, guide width 3.05-7.4 um, Step_z 0.05. Mask version: every width + 0.7 um bias (guides 4.1 um). The APD section alone (both arms).
- `P-10b_APDsection_unscaled.gds`: layout (GDSII, um, 1 nm grid): 2 polygons on layer 1/0, x -53.350 to 52.625 um, y 0.000 to 2499.999 um. Wafer version: widths as fabricated (guides 3.4 um). The APD section alone (both arms).
- `P-10b_APDsection_unscaled.ind`: RSoft CAD file for BeamPROP: 2 pathways, 34 segments, z 0.000 to 2499.999 um, guide width 2.35-6.7 um, Step_z 0.05. Wafer version: widths as fabricated (guides 3.4 um). The APD section alone (both arms).
- `apd_v5_for_Nem_Anusha/`: folder of 1 files.
- `apd_v5_for_Nem_Anusha.zip`: zip file.
- `b_cap15deg_phase.csv`: table.
- `b_cap15deg_sections.csv`: table. APD element table (both arms).
- `c_cap40deg_phase.csv`: table.
- `c_cap40deg_sections.csv`: table. APD element table (both arms).
- `obsolete/`: folder of 22 files, 1 BeamPROP runs (.mon), tables b_design4_latticeblind_v3.csv, b_design4_latticeblind_v3_tapers.csv, c_design2_standard_v3.csv, c_design2_standard_v3_tapers.csv.

## Shared settings

- Wafer guide width 3.4 um; mask width 4.1 um (bias 0.7 um); design wavelength 1.55 um.
- BeamPROP settings written into the .ind files unless stated otherwise: Grid_Size 0.1, Grid_Edge 0.5, Step_z 0.05, pade_order 2, Padding 20, PML_width 5.
- GDS: drawn by rsoft_lib; arcs with chords of at most 0.05 deg of turn unless stated otherwise, coordinates on a 1 nm grid; each guide one outline (split only at GDSII's 8191-vertex limit, into polygons that share their boundary vertices). x is across the chip, y along it.

Generated 2026-12-21 by rsoft_lib.device_setup.write_readme.
