# APD v5 — requirements verification

Every row below is checked by re-reading the **delivered CSV files** and
re-evaluating them with `apd_v5.py`, not by trusting the solver's own output.
`verify_v5.py` performs the checks and prints pass/fail; the figures plot them.

## Where the requirement came from

| # | Requirement | Source |
|---|---|---|
| R1 | Both arms the same total geometric length, no path difference | Nem 10 Dec; Anusha "very important"; Clanusha item 1 |
| R2 | Width, length and position of every section and taper free to differ between arms | Nem 10 Dec; Anusha |
| R3 | No path offset; bias is heater-shaped, φ₀·(1550 nm/λ) | Nem 10 Dec |
| R4 | Report at \|φ₀\| caps of 5°, 15°, 40° | Nem 10 Dec ("we need you to simulate 3 offset levels") |
| R5 | π across 1450–1650 nm | Hani, original spec |
| R6 | Arm length ≤ 3.68 mm for (c), ≈2.5 mm for (b) | Nem 10 Dec |
| R7 | n_eff from Anusha's FemSIM table, widths inside 2.3–6.75 µm, no extrapolation | Nem 10 Dec item 4 |
| R8 | Cosine tapers, 80–160 µm | Nem 10 Dec item 4 |
| R9 | Minimum section length as in v3 (60 µm) | Nem 10 Dec item 4 |
| R10 | Metric: worst case after best heater-shaped trim, re-fitted at each width bias, over −50/0/+50 nm | Nem 10 Dec item 5 |
| R11 | (b) lattice-blind; smooth remainder handed to the lattice ≤ 0.3° at every width bias | Nem 4 Nov, restated 10 Dec |
| R12 | Trim ±2° for fabrication spread | Nem 4 Nov |
| R13 | Taper phase included per arm, in the integral | Clanusha item 9; Hani's original spec |
| R14 | Balanced power between the arms | Hani |
| R15 | Residual within a cubic lattice's reach | Anusha (3rd-degree polynomial) |
| R16 | Per-arm table: start, end, width, taper profile, to 1 nm | Clanusha item 2 |
| R17 | State whether widths are mask or wafer | Clanusha item 3 |
| R18 | dφ/dw across the band; common-shift cancellation | Clanusha item 6 |
| R19 | Phase error per nm of length mismatch | Clanusha item 7 |
| R20 | Higher-order modes in the wide sections addressed | Clanusha item 8 |
| R21 | Model assumptions stated | Clanusha item 10 |
| R22 | Phase vs wavelength as numbers, not just a plot | Clanusha item 11 |

Results table is written by `verify_v5.py` into `VERIFICATION.md`.
