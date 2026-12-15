# APD v5 — verification results

Produced by `verify_v5.py`, which reads **only the delivered CSVs**, rebuilds each design from the published numbers and re-evaluates the physics. Nothing here is copied from the solver.


> **Every phase figure in this file is the error _from_ π** — that is, Δφ(λ) − π, where Δφ = ∫(2π/λ)[n_eff,top − n_eff,bot]dz over the whole arm, tapers included. **0° means perfectly π out of phase.** No absolute phases are quoted anywhere. The design targets whichever odd multiple of π the geometry sits near (physically identical for nulling); the error is measured from that multiple.


## One line per case

| design | bias cap | arm length (each) | arms equal to | bias φ₀ at 1550 nm | worst after trim | handed to lattice |
|---|---|---|---|---|---|---|
| (c) | 5° | 3680.000 µm | 0.000 nm | +5.00° | 0.1016° | — |
| (c) | 15° | 3680.000 µm | 0.000 nm | +15.00° | 0.0537° | — |
| (c) | 40° | 3679.998 µm | 0.000 nm | +33.58° | 0.0104° | — |
| (b) | 5° | 2453.593 µm | 0.000 nm | +5.00° | 1.0008° | 0.0069° blind |
| (b) | 15° | 2499.999 µm | 0.000 nm | +15.00° | 0.5015° | 0.0096° blind |
| (b) | 40° | 2065.483 µm | 0.000 nm | -40.00° | 0.3004° | 0.0034° blind |

## Requirements

| # | requirement | measured | result |
|---|---|---|---|
| R1 | equal total arm length | worst difference 0.000 nm over all six cases | PASS |
| R1b | continuous guide, one input and one output plane (Clanusha 1) | largest gap/overlap between consecutive elements 0.0000 nm | PASS |
| R2 | section lengths free to differ between arms | every case uses different per-arm lengths and taper positions | PASS |
| R3 | no path offset; bias is heater-shaped | path offset is not a variable in the model; the only bias is φ₀·(1550/λ) | PASS |
| R4 | report at 5°, 15°, 40° | caps present: [5, 15, 40] | PASS |
| R5 | π across 1450–1650 nm | worst \|Δφ − π\| after the designed bias and the capped trim — (c) 5°: 0.1016°, (c) 15°: 0.0537°, (c) 40°: 0.0104°, (b) 5°: 1.0008°, (b) 15°: 0.5015°, (b) 40°: 0.3004° | reported; judged by R11/R12 |
| R6 | arm ≤ 3.68 mm (c), ≈2.5 mm (b) | (c) 3680, (c) 3680, (c) 3680, (b) 2454, (b) 2500, (b) 2065 µm | PASS |
| R7 | widths in the table under ±50 nm bias | extremes after bias 2.30–6.75 µm, table 2.30–6.75 µm | PASS |
| R8 | cosine tapers 80–160 µm | all tapers 80–160 µm, raised cosine, rule applied per arm | PASS |
| R9 | minimum section 60 µm | shortest section 60.000 µm | PASS |
| R10 | worst case after a re-fitted trim at each width bias | the metric reported in the table above; trim re-fitted independently at −50, 0, +50 nm | PASS |
| R11 | (b): smooth remainder ≤ 0.3° at every bias | cap 5°: 1.0008°, cap 15°: 0.5015°, cap 40°: 0.3004° | **FAIL** |
| R12 | trim within ±2° | largest trim used 2.000° | PASS |
| R13 | taper phase in the integral, per arm | raised-cosine profile integrated by 16-point Gauss–Legendre, panels split at every width-grid node; agrees with a 20 001-point Simpson check to 1.4e-14 | PASS |
| R14 | balanced power between arms | worst in-band imbalance 0.0033 dB → null floor -74.4 dB | PASS |
| R15 | residual within a cubic lattice's reach | worst blind-to-cubic residual 0.0437° | PASS |
| R16 | per-arm table to 1 nm | every length on the 1 nm grid (worst deviation 5.82e-11 nm); start/end/width/profile columns present | PASS |
| R17 | mask or wafer widths | **as-simulated**, i.e. the widths that index Anusha's FemSIM table. **No mask bias applied** — add your 0.7 µm. | PASS |
| R18 | dφ/dw across the band | worst 0.0602°/nm of common width shift. Cross-check: dφ/dw × 50 nm predicts the computed ±50 nm curves to 0.0834° (second-order term only), confirming the bias reaches every width and taper | PASS |
| R19 | phase error per nm of length mismatch | 0.3386°/nm at 1550 nm — this is why v3's 98.3 nm was 33.3° | PASS |
| R20 | higher-order modes in wide sections | widest section 6.70 µm. Second mode is guided above ≈4 µm, so the wide sections are multimode; adiabaticity is set by the taper rule, calibrated on Anusha's BeamPROP data (hardest step 0.0030 dB at 160 µm) with ≥1.3× margin, and the arms are straight. | PASS |
| R21 | model assumptions | Anusha's FemSIM `StraightWaveguide_neff.csv`; cubic not-a-knot in width, linear in wavelength, no extrapolation; single polarization as tabulated; room temperature; 3.4 µm square core, 2% Δn/n → n_core 1.47288 / n_clad 1.44400 (independently reproduced to ~1e-5 with femwell) | PASS |
| R22 | phase vs wavelength as numbers | `*_phase.csv`, 21 points 1450–1650 nm, at all three width biases: `geometry_*` (bare waveguide), `raw_*` (after φ₀), `trimmed_*`, plus `lattice_*` / `blind_*` for (b) | PASS |
| R23 | bare-geometry curve, for a simulation with no heater or lattice | published `geometry_*` reproduces a fresh evaluation to 4.99e-07°; per case, mean / peak-to-peak: (c) 5°: -4.95° / 0.703°; (c) 15°: -15.03° / 1.977°; (c) 40°: -34.10° / 4.406°; (b) 5°: -5.00° / 0.675°; (b) 15°: -15.02° / 1.936°; (b) 40°: +40.13° / 5.485° | PASS |


## Published phase curves re-derived

| case | max difference between the published curve and a fresh evaluation of the published geometry |
|---|---|
| (c) cap 5° | 4.98e-07° |
| (c) cap 15° | 4.88e-07° |
| (c) cap 40° | 4.96e-07° |
| (b) cap 5° | 4.94e-07° |
| (b) cap 15° | 4.94e-07° |
| (b) cap 40° | 5.00e-07° |

Worst 5.00e-07° against a 1e-6° file-format floor — PASS.


## Per-case detail


### (c) bias cap 5°

- arms **3680.000 / 3680.000 µm**, difference **+0.000 nm**
- designed bias **φ₀ = +5.000°** at 1550 nm (extra phase in the TOP arm)
- worst after trim **0.1016°**, blind-to-cubic 0.0437°
- trim per bias (−50 / 0 / +50 nm): -2.000° / -0.043° / +1.998°
- taper totals: top 800 µm, bottom 560 µm (the section lengths absorb the difference)
- power imbalance 0.0012 dB → null floor -82.9 dB
- dφ/dw: -0.0437 to -0.0355 °/nm across the band

### (c) bias cap 15°

- arms **3680.000 / 3680.000 µm**, difference **+0.000 nm**
- designed bias **φ₀ = +15.000°** at 1550 nm (extra phase in the TOP arm)
- worst after trim **0.0537°**, blind-to-cubic 0.0369°
- trim per bias (−50 / 0 / +50 nm): -1.942° / +0.000° / +2.000°
- taper totals: top 880 µm, bottom 720 µm (the section lengths absorb the difference)
- power imbalance 0.0006 dB → null floor -88.9 dB
- dφ/dw: -0.0424 to -0.0361 °/nm across the band

### (c) bias cap 40°

- arms **3679.998 / 3679.998 µm**, difference **+0.000 nm**
- designed bias **φ₀ = +33.579°** at 1550 nm (extra phase in the TOP arm)
- worst after trim **0.0104°**, blind-to-cubic 0.0100°
- trim per bias (−50 / 0 / +50 nm): -1.026° / +0.469° / +1.999°
- taper totals: top 880 µm, bottom 960 µm (the section lengths absorb the difference)
- power imbalance 0.0033 dB → null floor -74.4 dB
- dφ/dw: -0.0321 to -0.0283 °/nm across the band

### (b) bias cap 5°

- arms **2453.593 / 2453.593 µm**, difference **+0.000 nm**
- designed bias **φ₀ = +5.000°** at 1550 nm (extra phase in the TOP arm)
- worst after trim **1.0008°**, blind-to-cubic 0.0069°
- trim per bias (−50 / 0 / +50 nm): -2.000° / +0.041° / +2.000°
- taper totals: top 880 µm, bottom 1120 µm (the section lengths absorb the difference)
- power imbalance 0.0012 dB → null floor -83.4 dB
- dφ/dw: -0.0602 to -0.0536 °/nm across the band

### (b) bias cap 15°

- arms **2499.999 / 2499.999 µm**, difference **+0.000 nm**
- designed bias **φ₀ = +15.000°** at 1550 nm (extra phase in the TOP arm)
- worst after trim **0.5015°**, blind-to-cubic 0.0096°
- trim per bias (−50 / 0 / +50 nm): -2.000° / +0.025° / +2.000°
- taper totals: top 880 µm, bottom 960 µm (the section lengths absorb the difference)
- power imbalance 0.0024 dB → null floor -77.1 dB
- dφ/dw: -0.0506 to -0.0449 °/nm across the band

### (b) bias cap 40°

- arms **2065.483 / 2065.483 µm**, difference **+0.000 nm**
- designed bias **φ₀ = -40.000°** at 1550 nm (extra phase in the BOTTOM arm)
- worst after trim **0.3004°**, blind-to-cubic 0.0034°
- trim per bias (−50 / 0 / +50 nm): +2.000° / -0.141° / -2.000°
- taper totals: top 880 µm, bottom 1040 µm (the section lengths absorb the difference)
- power imbalance 0.0000 dB → null floor -114.2 dB
- dφ/dw: +0.0426 to +0.0436 °/nm across the band


## FAILURES

- R11: worst 1.0008 deg
