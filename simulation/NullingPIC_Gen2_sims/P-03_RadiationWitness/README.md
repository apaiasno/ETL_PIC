# P-03 radiation witnesses

A source guide with a side-step, and four witness guides that collect the light it radiates: V1 outside the first bend, V3 outside the second, V2 and V4 beside the output straight. P-03a makes the side-step with circular arcs, P-03b with Euler bends; P-03ref has a straight source, for the witnesses' background from launch light alone. Every guide runs to the output facet at z = 14980 um; all spacings are center to center.

## Properties

- P-03a (circular): 90 deg arcs of R = 1400 um with bend offsets (arcs keep their radius, the offsets move where they start), straight 350.000 um between them, starting 100 um from the input facet. V1 50 um outside arc 1 (concentric, R = 1450 um) for 89 deg, then a 1400 um bend back to z; V3 15 um outside arc 2 (concentric, R = 1415 um), then a circular S-bend 385 um away.
- P-03a source: from (0.000, 0.000) to (3150.301, 14980.000) um, drawn length 16927.928 um
- P-03a V1: from (-49.849, 100.000) to (2750.557, 14980.000) um, drawn length 16457.166 um
- P-03a V2: from (3100.301, 4900.301) to (3100.301, 14980.000) um, drawn length 10079.699 um
- P-03a V3: from (1750.151, 1485.301) to (3550.341, 14980.000) um, drawn length 14370.963 um
- P-03a V4: from (3165.301, 4900.301) to (3165.301, 14980.000) um, drawn length 10079.699 um
- P-03b (Euler): two Euler bends, R_min = 1400 um, p = 0.2, each turning 88.141 deg, no straight between them. V1: Euler bend, R_min = 1450 um, p = 0.1931, 49.813-50.188 um outside bend 1, then an Euler bend back (R_min = 1050 um, p = 0.2); V3: Euler bend, R_min = 1415 um, p = 0.1979, 14.942-15.058 um outside bend 2, then an Euler S-bend (R_min = 1400 um, p = 0.2) 385 um away.
- P-03b source: from (0.000, 0.000) to (3150.000, 14980.000) um, drawn length 16894.924 um
- P-03b V1: from (-50.000, 100.000) to (2754.440, 14980.000) um, drawn length 16582.667 um
- P-03b V2: from (3100.000, 5353.916) to (3100.000, 14980.000) um, drawn length 9626.084 um
- P-03b V3: from (1575.487, 1711.966) to (3549.942, 14980.000) um, drawn length 14301.058 um
- P-03b V4: from (3165.000, 5353.916) to (3165.000, 14980.000) um, drawn length 9626.084 um
- P-03ref (reference): straight source; V2, V3 and V4 exactly where they are in P-03a; V1 is P-03a's V1 moved 100 um across, its tip on the other side of the source's input line at the same distance from the input facet.
- P-03ref source: from (0.000, 0.000) to (0.000, 14980.000) um, drawn length 14980.000 um
- P-03ref V1: from (50.151, 100.000) to (2850.557, 14980.000) um, drawn length 16457.166 um
- P-03ref V2: from (3100.301, 4900.301) to (3100.301, 14980.000) um, drawn length 10079.699 um
- P-03ref V3: from (1750.151, 1485.301) to (3550.341, 14980.000) um, drawn length 14370.963 um
- P-03ref V4: from (3165.301, 4900.301) to (3165.301, 14980.000) um, drawn length 10079.699 um
- In all three: V2 and V4 are straights 50 um and 15 um from the source on either side, from 2000 um after the second bend to the output facet.

## Notes

- P-03b's .ind files carry the Euler curves fitted with arcs (to 1 nm).
- P-03ref's parameters must match P-03a's: change both scripts together.
- The P-03b_SideStep files are P-03b's side-step on its own (the common side-step: R_min 1400 um, p = 0.2, two 88.14 deg Euler bends, a 3.150 mm step starting 100 um from the input facet), identical to P-03b's source guide. Valid only for the 15.0 mm die length, since the step is Y = 3 x 0.07 x L: if Enablence changes the die length, regenerate it, and the P-03 files with it.

## Files

- `P-03_RadiationWitness.ipynb`: ipynb file.
- `P-03a_RadiationWitness_circular_scaled.gds`: layout (GDSII, um, 1 nm grid): 5 polygons on layer 1/0, x -51.899 to 3552.391 um, y 0.000 to 14980.000 um. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-03a_RadiationWitness_circular_scaled.ind`: RSoft CAD file for BeamPROP: 5 pathways, 14 segments, z 0.000 to 14980.000 um, guide width 4.1 um, Step_z 0.05. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-03a_RadiationWitness_circular_scan_Wav/`: folder of 2 files, 1 BeamPROP runs (.mon).
- `P-03a_RadiationWitness_circular_test_scan_Wav/`: folder of 5 files, 2 BeamPROP runs (.mon).
- `P-03a_RadiationWitness_circular_unscaled.gds`: layout (GDSII, um, 1 nm grid): 5 polygons on layer 1/0, x -51.549 to 3552.041 um, y 0.000 to 14980.000 um. Wafer version: widths as fabricated (guides 3.4 um).
- `P-03a_RadiationWitness_circular_unscaled.ind`: RSoft CAD file for BeamPROP: 5 pathways, 14 segments, z 0.000 to 14980.000 um, guide width 3.4 um, Step_z 0.05. Wafer version: widths as fabricated (guides 3.4 um).
- `P-03b_RadiationWitness_euler_scaled.gds`: layout (GDSII, um, 1 nm grid): 5 polygons on layer 1/0, x -52.050 to 3551.993 um, y 0.000 to 14980.000 um. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-03b_RadiationWitness_euler_scaled.ind`: RSoft CAD file for BeamPROP: 5 pathways, 279 segments, z 0.000 to 14980.000 um, guide width 4.1 um, Step_z 0.05. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-03b_RadiationWitness_euler_unscaled.gds`: layout (GDSII, um, 1 nm grid): 5 polygons on layer 1/0, x -51.700 to 3551.643 um, y 0.000 to 14980.000 um. Wafer version: widths as fabricated (guides 3.4 um).
- `P-03b_RadiationWitness_euler_unscaled.ind`: RSoft CAD file for BeamPROP: 5 pathways, 279 segments, z 0.000 to 14980.000 um, guide width 3.4 um, Step_z 0.05. Wafer version: widths as fabricated (guides 3.4 um).
- `P-03b_SideStep_die15p000mm_scaled.gds`: layout (GDSII, um, 1 nm grid): 1 polygon on layer 1/0, x -2.050 to 3152.050 um, y 0.000 to 14980.000 um. Mask version: every width + 0.7 um bias (guides 4.1 um). P-03b's side-step guide alone; valid only for the 15.0 mm die length (see Notes).
- `P-03b_SideStep_die15p000mm_scaled.ind`: RSoft CAD file for BeamPROP: 1 pathway, 95 segments, z 0.000 to 14980.000 um, guide width 4.1 um, Step_z 0.05. Mask version: every width + 0.7 um bias (guides 4.1 um). P-03b's side-step guide alone; valid only for the 15.0 mm die length (see Notes).
- `P-03b_SideStep_die15p000mm_unscaled.gds`: layout (GDSII, um, 1 nm grid): 1 polygon on layer 1/0, x -1.700 to 3151.700 um, y 0.000 to 14980.000 um. Wafer version: widths as fabricated (guides 3.4 um). P-03b's side-step guide alone; valid only for the 15.0 mm die length (see Notes).
- `P-03b_SideStep_die15p000mm_unscaled.ind`: RSoft CAD file for BeamPROP: 1 pathway, 95 segments, z 0.000 to 14980.000 um, guide width 3.4 um, Step_z 0.05. Wafer version: widths as fabricated (guides 3.4 um). P-03b's side-step guide alone; valid only for the 15.0 mm die length (see Notes).
- `P-03ref_RadiationWitness_reference_scaled.gds`: layout (GDSII, um, 1 nm grid): 5 polygons on layer 1/0, x -2.050 to 3552.391 um, y 0.000 to 14980.000 um. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-03ref_RadiationWitness_reference_scaled.ind`: RSoft CAD file for BeamPROP: 5 pathways, 10 segments, z 0.000 to 14980.000 um, guide width 4.1 um, Step_z 0.05. Mask version: every width + 0.7 um bias (guides 4.1 um).
- `P-03ref_RadiationWitness_reference_unscaled.gds`: layout (GDSII, um, 1 nm grid): 5 polygons on layer 1/0, x -1.700 to 3552.041 um, y 0.000 to 14980.000 um. Wafer version: widths as fabricated (guides 3.4 um).
- `P-03ref_RadiationWitness_reference_unscaled.ind`: RSoft CAD file for BeamPROP: 5 pathways, 10 segments, z 0.000 to 14980.000 um, guide width 3.4 um, Step_z 0.05. Wafer version: widths as fabricated (guides 3.4 um).
- `log.txt`: txt file.
- `obsolete/`: folder of 42 files, 2 BeamPROP runs (.mon).

## Shared settings

- Wafer guide width 3.4 um; mask width 4.1 um (bias 0.7 um); design wavelength 1.55 um.
- BeamPROP settings written into the .ind files unless stated otherwise: Grid_Size 0.1, Grid_Edge 0.5, Step_z 0.05, pade_order 2, Padding 20, PML_width 5.
- GDS: drawn by rsoft_lib; arcs with chords of at most 0.05 deg of turn unless stated otherwise, coordinates on a 1 nm grid; each guide one outline (split only at GDSII's 8191-vertex limit, into polygons that share their boundary vertices). x is across the chip, y along it.

Generated 2026-12-21 by rsoft_lib.device_setup.write_readme.
