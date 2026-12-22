# P-02 side-step bends

Single guides with one circular S-bend each, at four radii, across the full die (14980 um): the loss of a 300 um side-step against bend radius, with the bend-to-straight offsets of the FemSIM bend modes.

## Properties

- P-02a (R = 500 um): circular S-bend moving 300 um sideways over 714.143 um in z, two arcs each turning 45.573 deg, bend-to-straight offset 0.4664 um (concentric arcs, step across the guide at each joint); input straight 100 um, output straight 14165.857 um to the output facet.
- P-02b (R = 600 um): circular S-bend moving 300 um sideways over 793.725 um in z, two arcs each turning 41.410 deg, bend-to-straight offset 0.3781 um (concentric arcs, step across the guide at each joint); input straight 100 um, output straight 14086.275 um to the output facet.
- P-02c (R = 700 um): circular S-bend moving 300 um sideways over 866.025 um in z, two arcs each turning 38.213 deg, bend-to-straight offset 0.3167 um (concentric arcs, step across the guide at each joint); input straight 100 um, output straight 14013.975 um to the output facet.
- P-02d (R = 800 um): circular S-bend moving 300 um sideways over 932.738 um in z, two arcs each turning 35.659 deg, bend-to-straight offset 0.2727 um (concentric arcs, step across the guide at each joint); input straight 100 um, output straight 13947.262 um to the output facet.

## Files

- `P-02_SideStepBend.ipynb`: ipynb file.
- `P-02_SideStepBend_scan_BendRadius_Wav/`: folder of 191 files, 47 BeamPROP runs (.mon). Wavelength scan of the unscaled devices (one run per radius and wavelength).
- `P-02a_SideStepBend_scaled_bendRadius500p000.gds`: layout (GDSII, um, 1 nm grid): 1 polygon on layer 1/0, x -2.050 to 302.050 um, y 0.000 to 14980.000 um. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-02a_SideStepBend_scaled_bendRadius500p000.ind`: RSoft CAD file for BeamPROP: 1 pathway, 4 segments, z 0.000 to 14980.000 um, guide width 4.1 um, Step_z 0.05. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-02a_SideStepBend_unscaled_bendRadius500p000.gds`: layout (GDSII, um, 1 nm grid): 1 polygon on layer 1/0, x -1.700 to 301.700 um, y 0.000 to 14980.000 um. Wafer version: widths as fabricated (guides 3.4 um).
- `P-02a_SideStepBend_unscaled_bendRadius500p000.ind`: RSoft CAD file for BeamPROP: 1 pathway, 4 segments, z 0.000 to 14980.000 um, guide width 3.4 um, Step_z 0.05. Wafer version: widths as fabricated (guides 3.4 um).
- `P-02b_SideStepBend_scaled_bendRadius600p000.gds`: layout (GDSII, um, 1 nm grid): 1 polygon on layer 1/0, x -2.050 to 302.050 um, y 0.000 to 14980.000 um. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-02b_SideStepBend_scaled_bendRadius600p000.ind`: RSoft CAD file for BeamPROP: 1 pathway, 4 segments, z 0.000 to 14980.000 um, guide width 4.1 um, Step_z 0.05. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-02b_SideStepBend_unscaled_bendRadius600p000.gds`: layout (GDSII, um, 1 nm grid): 1 polygon on layer 1/0, x -1.700 to 301.700 um, y 0.000 to 14980.000 um. Wafer version: widths as fabricated (guides 3.4 um).
- `P-02b_SideStepBend_unscaled_bendRadius600p000.ind`: RSoft CAD file for BeamPROP: 1 pathway, 4 segments, z 0.000 to 14980.000 um, guide width 3.4 um, Step_z 0.05. Wafer version: widths as fabricated (guides 3.4 um).
- `P-02c_SideStepBend_scaled_bendRadius700p000.gds`: layout (GDSII, um, 1 nm grid): 1 polygon on layer 1/0, x -2.050 to 302.050 um, y 0.000 to 14980.000 um. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-02c_SideStepBend_scaled_bendRadius700p000.ind`: RSoft CAD file for BeamPROP: 1 pathway, 4 segments, z 0.000 to 14980.000 um, guide width 4.1 um, Step_z 0.05. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-02c_SideStepBend_unscaled_bendRadius700p000.gds`: layout (GDSII, um, 1 nm grid): 1 polygon on layer 1/0, x -1.700 to 301.700 um, y 0.000 to 14980.000 um. Wafer version: widths as fabricated (guides 3.4 um).
- `P-02c_SideStepBend_unscaled_bendRadius700p000.ind`: RSoft CAD file for BeamPROP: 1 pathway, 4 segments, z 0.000 to 14980.000 um, guide width 3.4 um, Step_z 0.05. Wafer version: widths as fabricated (guides 3.4 um).
- `P-02d_SideStepBend_scaled_bendRadius800p000.gds`: layout (GDSII, um, 1 nm grid): 1 polygon on layer 1/0, x -2.050 to 302.050 um, y 0.000 to 14980.000 um. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-02d_SideStepBend_scaled_bendRadius800p000.ind`: RSoft CAD file for BeamPROP: 1 pathway, 4 segments, z 0.000 to 14980.000 um, guide width 4.1 um, Step_z 0.05. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-02d_SideStepBend_unscaled_bendRadius800p000.gds`: layout (GDSII, um, 1 nm grid): 1 polygon on layer 1/0, x -1.700 to 301.700 um, y 0.000 to 14980.000 um. Wafer version: widths as fabricated (guides 3.4 um).
- `P-02d_SideStepBend_unscaled_bendRadius800p000.ind`: RSoft CAD file for BeamPROP: 1 pathway, 4 segments, z 0.000 to 14980.000 um, guide width 3.4 um, Step_z 0.05. Wafer version: widths as fabricated (guides 3.4 um).
- `obsolete/`: folder of 22 files.

## Shared settings

- Wafer guide width 3.4 um; mask width 4.1 um (bias 0.7 um); design wavelength 1.55 um.
- BeamPROP settings written into the .ind files unless stated otherwise: Grid_Size 0.1, Grid_Edge 0.5, Step_z 0.05, pade_order 2, Padding 20, PML_width 5.
- GDS: drawn by rsoft_lib; arcs with chords of at most 0.05 deg of turn unless stated otherwise, coordinates on a 1 nm grid; each guide one outline (split only at GDSII's 8191-vertex limit, into polygons that share their boundary vertices). x is across the chip, y along it.

Generated 2026-12-21 by rsoft_lib.device_setup.write_readme.
