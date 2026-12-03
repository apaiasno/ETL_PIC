# APD design code + visualizer

Two folders: the code that designs the APDs, and the browser tool for exploring
them. Nothing here needs a build step; Python needs numpy, scipy, gdstk,
matplotlib.

## apd_design_code/

| file | what it does |
|---|---|
| `apd_lattice_tools.py` | **Nem's** module: the taper-length rule, the section-length LP, and the reporting metrics. The solver lives here. |
| `apd_v3.py` | my harness: n_eff from the table (cubic not-a-knot in width), the exact raised-cosine taper phase integral, and the width search that wraps Nem's LP |
| `imbalance.py` | power imbalance vs wavelength, from Anusha's measured taper losses |
| `plot_phase.py` | the two phase-vs-wavelength figures in this folder |
| `gds_scripts/` | one script per design, each self-contained and self-verifying |
| `StraightWaveguide_neff.csv` | Anusha's corrected n_eff table (21 λ × 90 widths, 2.3–6.8 µm) |
| `taper_runs_for_Anusha_filled.csv` | her BeamPROP taper results |

### How a design is made

Two nested loops. The **inner** one is Nem's linear program: for a fixed set of
widths it solves the section lengths exactly, minimising the worst phase error
over wavelength and over the −50/0/+50 nm width-bias cases at once. The
**outer** one is my coordinate descent over the widths — try every grid width in
every slot, keep improvements, repeat. Five or six passes converges.

Tapers are inside the phase integral from the start, not added afterwards:
bolting them on later costs about 14×. Taper lengths come from Nem's rule
(160 µm if the step exceeds 1.2 µm or crosses 5.6 µm, 80 µm for 0.5–1.2 µm,
60 µm below that), and both arms share each boundary's length.

```bash
cd gds_scripts && python make_a_design4_standard.py
```

Each GDS script re-opens its own output and checks the section widths and the
path offset. Both checks exist because both have failed in practice.

### The path offset

The π bias is built into the layout as ~100 nm of extra guide in one arm rather
than supplied by the trim heater. **The arms are deliberately unequal inside the
APD block** — padding the shorter one to match cancels exactly the phase it
provides.

## tools/

`heated_aps_visualizer_v4.html` — double-click it, no server needed.

Carries Anusha's corrected n_eff table (the earlier builds had the old 45-width
one, which now disagrees with every current number), the three delivered designs
as presets with their path offsets and per-boundary tapers, a CD-bias scan, and
a power-imbalance readout. The button at the bottom runs 11 self-checks against
the delivered numbers.

What it does **not** do: optimise. It scores a design; Nem's LP designs one.

## The figures

`APD_phase_raw.png` — phase difference vs wavelength, as drawn, no trim and no
lattice. Each curve is dominated by a constant offset (±1.5–2.2° at the bias
extremes).

`APD_phase_detail.png` — the same curves with each one's own mean removed. This
is the part the trim heater cannot fix, and what the spec is actually on:
0.02–0.23° peak-to-peak depending on design and bias.

## Caveats

Straight-waveguide n_eff only — no mode conversion at the width steps, no
reflections, no bend loss. Taper losses come from Anusha's 2D BPM runs. The
imbalance numbers are fitted to those runs (`loss ≈ k(λ)·Δw^1.86/L^2.78`),
good to ~5% on the long tapers these designs use and ~1.6× on the short ones.
