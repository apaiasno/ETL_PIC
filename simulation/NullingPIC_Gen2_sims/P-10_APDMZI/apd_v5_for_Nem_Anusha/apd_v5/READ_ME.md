# APD v5 — equal-length arms, heater-shaped bias

11 Dec 2026. Supersedes v3 and v4 for both designs.
Six cases: **(c) standard** and **(b) lattice-blind**, each at a bias cap of
**5°, 15° and 40°**.

---

## 1. What changed, and why

### v3 built the π bias as extra waveguide. That was wrong twice over.

v3 reached π only with extra path in the top arm — **98.3 nm** for (c) and
**141.8 nm** for (b). At 1550 nm that is **33.3°** and **48.0°**
(2π·n_eff/λ = 0.3386°/nm × 98.3 nm). Nem's 33° and Anusha's "40-ish degrees" in
BeamPROP were both correct measurements of a real problem in what I delivered.

Two separate faults:

1. **Wrong requirement.** Both arms must span the same total length so the APD
   drops into straight arms with no bump. I built in an asymmetry instead.
2. **The units invited misreading.** The tracker read as *microns* to more than
   one person. 98.3 µm would have been 92 full cycles, not 33°.

### v4 over-corrected.

v4 deleted the offset outright and demanded π from geometry alone within a 2°
trim. That is stricter than Nem actually wants, and it cost about 10× in
residual for (c).

### v5 changes the bias's *shape* instead of removing it.

This is Nem's point exactly: *"We are not trying to kill the offset, we are
trying to change its shape to the 1/lambda a heater can fix."*

| | phase it contributes | buildable how |
|---|---|---|
| extra waveguide (v3) | ∝ n_eff(λ)/λ | a nanometre-precise bump on every device |
| a heater (v5) | ∝ 1/λ | a voltage |

So v5 allows a designed bias **Δφ_bias(λ) = φ₀ × (1550 nm / λ)**, supplied by
the heater on the active chip and divided out in analysis on the passive chip.
One design serves both chips, and nothing on the mask needs nanometre accuracy.
φ₀ is reported with its sign; positive means extra phase in the top arm, as in
v3.

Nem asked for three cap levels so you can see what tuning range is worth
buying. The per-bias ±2° fabrication trim is separate and still enforced.

### The freedom that replaces the offset: independent per-arm lengths

Anusha's suggestion, and it is what makes equal arms affordable. Each arm has
its **own section lengths and its own taper positions**, constrained so the two
arms span the **same total length**. It stays a linear program — the
differential phase is linear in both length vectors and equal total length is
one linear equality — so going from 8 to 16 length unknowns costs milliseconds,
not convergence time. Anusha's worry about doubling the parameters applies to
nonlinear search, not to this.

**Consequence to know:** section boundaries no longer line up between the arms.
Each arm carries its own tapers, so the two arms have different taper *totals*
and the section lengths absorb the difference. This also changes the answer I
gave Anusha in November: sections are **no longer** the same length in both
arms — only the totals match.

---

## 2. Results

Error from π means Δφ(λ) − π, so **0° is a perfect half-wave**. Nothing below
is an absolute phase.

| design | bias cap | φ₀ used at 1550 nm | each arm | arms equal to | worst \|Δφ − π\| | to the lattice |
|---|---|---:|---:|---:|---:|---:|
| (c) standard | 5° | +5.00° *(pinned)* | 3680.000 µm | 0.000 nm | **0.1016°** | — |
| (c) standard | 15° | +15.00° *(pinned)* | 3680.000 µm | 0.000 nm | **0.0537°** | — |
| (c) standard | 40° | **+33.58°** *(free)* | 3679.998 µm | 0.000 nm | **0.0104°** | — |
| (b) lattice-blind | 5° | +5.00° *(pinned)* | 2453.593 µm | 0.000 nm | 1.0008° | 0.0069° blind |
| (b) lattice-blind | 15° | +15.00° *(pinned)* | 2499.999 µm | 0.000 nm | 0.5015° | 0.0096° blind |
| (b) lattice-blind | 40° | **−40.00°** | 2065.483 µm | 0.000 nm | **0.3004°** | 0.0034° blind |

### What the three cap levels actually tell you

**Both designs want about 34° of bias.** (c) pins to the cap at 5° and 15° —
the design wants more than it is given — and then settles at **+33.58°** on its
own when allowed 40°, asking for no more. That is within rounding of v3's
physical offset (98.3 nm = 33.3°), which is the expected answer: the required
phase is a property of the geometry, not of how the phase is delivered. v5 only
changes the delivery from mask to heater.

So, for (c): **40° buys 10× over 5°** (0.0104° against 0.1016°), and 15° is
most of the way at 5× (0.0537°).

For **(b) the cap decides whether the design is usable at all.** Nem's rule is
that the lattice may be handed at most 0.3°:

| | cap 5° | cap 15° | cap 40° |
|---|---|---|---|
| handed to the lattice | 1.0008° ✗ | 0.5015° ✗ | **0.3004°** ✓ |

I checked whether length was the real constraint instead, by scanning both:

| arm length | cap 5° | cap 15° | cap 40° |
|---|---|---|---|
| 2500 µm | infeasible | infeasible | **0.0057°** |
| 3200 µm | infeasible | 0.0152° | 0.0057° |
| 3680 µm | 0.0265° | 0.0100° | 0.0057° |

**The bias cap binds, not the length.** At 40° the 0.3° allowance is met inside
(b)'s 2.5 mm budget; at 5° it would need 3.68 mm, outside budget. If (b) goes on
the die it needs the 40° heater range.

Note (b) at cap 40° chose **−40°** — the opposite sign. Either sign is allowed;
the search simply found a better geometry on the −π branch.

### The π branch

Any **odd** multiple of π is a half-wave and equally good for nulling, so the
solver takes whichever the geometry reaches. Five cases sit on +π; **(b) at cap
40° sits on −π**. Each section table records its branch in the header
(`target_branch`), and the phase error is measured from that branch. A reader
who assumes +π would be wrong by 360° on that one case.

Full measured detail, generated by re-reading these CSVs rather than copied from
the solver, is in `VERIFICATION.md`.

---

## 3. Answers to Clanusha's review

| item | answer |
|---|---|
| 1. continuous guides, one input and one output plane | Done. No gap anywhere; both arms start at z = 0 and end at the same z, **equal to the nanometre on the 1 nm quoting grid** — the lengths are rounded to 1 nm and the equality is then repaired *on that grid*, so the published numbers are themselves exactly equal. Verified by re-adding the published columns. |
| 2. a table that matches the geometry exactly | One table **per arm**: every element in order, with start, end, length, start width, end width and taper profile. No GDS this round — the tables are the source of truth and Anusha draws from them. |
| 3. wafer or mask widths | **As-simulated** — the widths that index the FemSIM table. **No mask bias applied.** Add your 0.7 µm. |
| 4. arm spacing, orientation, ports | Free. The 296.278 µm in my old files is inherited layout, not a design parameter; the arms are uncoupled in the model and straight through the APD, and I model no heater crosstalk. Use 100 µm along z. What matters is that both arms see the same routing history *outside* the APD. Ports are 3.4 µm. |
| 5. layer map | Layers 60–62, the trim straights and the heaters are **my layout, not the design**. The APD is only the core geometry in these tables. The trims are the standard 2 mm thermal phase shifters on plain 3.4 µm guide after the APD, budgeted separately. |
| 6. sensitivity to a common width shift | Now part of the metric, not a check afterwards: every case is solved at **−50, 0 and +50 nm applied to every width at once**, and the reported residual is the worst of the three. dφ/dw across the band is in `VERIFICATION.md` and `fig_v5_robust.png`. Your cancellation intuition is right — both arms carry comparable amounts of wide and narrow guide, which is why ±50 nm costs as little as it does. |
| 7. length-mismatch sensitivity | **0.3386°/nm** at 1550 nm. A 1 nm grid error is 0.34°, so everything is quoted to 1 nm. This number is also the whole explanation of the v3 problem. |
| 8. higher-order modes in the wide sections | The 3.4 µm square core at 2% Δn/n has its second-mode cutoff at 2.67 µm analytically and is properly guided by ≈4 µm, so yes — every section above ~4 µm is multimode. Protection is adiabaticity, and your BeamPROP data is the evidence: 0.0030 dB for the hardest step (2.5→6.7 µm, crossing the threshold) at 160 µm, with smooth monotonic phase and no resonant re-conversion in the ripple case. The taper rule is set from that data with ≥1.3× margin, and the arms are straight through the APD so there is no bend to convert. |
| 9. taper phase in the model | Included, and always was. The integral runs over straights and tapers alike; w(z) = w0 + (w1−w0)(1−cos(πz/L_t))/2 with n_eff(w(z),λ) integrated by 16-point Gauss–Legendre, the panel split at every width-grid node so no panel straddles a spline knot. Agrees with a 20 001-point Simpson check to 1.4e-14. Clanusha's correction is right and it matters: taking a taper-free fit and then adding 30 µm tapers costs 14× (0.0357° → 0.4952°). They are not a perturbation. Her P-07 point is right too — there both arms get 3.4 → w → 3.4, so the taper phase genuinely cancels. |
| 10. model assumptions | Anusha's FemSIM `StraightWaveguide_neff.csv` *is* the model; I run no index model of my own for the designs. Cubic not-a-knot in width, linear in wavelength, no extrapolation. Single polarization as tabulated. Room temperature, no thermal model. I did separately validate the table with an independent FEM solve (femwell/gmsh) and reproduce it to ~1e-5 across 2.4–6.8 µm, which also pinned the convention as 2% = Δn/n → n_core 1.47288 / n_clad 1.44400. |
| 11. phase vs wavelength as numbers | `*_phase.csv` — 21 points, 1450–1650 nm, raw and after trim, at all three width biases. |
| 12. do the trim heaters stay | Yes, and they matter more now. With no designed path offset they are the only way to correct a fabricated phase error, and they also supply the designed bias φ₀. That is what the three cap levels are for. |

---

## 4. Files

```
c_cap{5,15,40}deg_sections.csv      section table, BOTH arms, (c) standard
c_cap{5,15,40}deg_phase.csv         phase error vs wavelength, 3 width biases
b_cap{5,15,40}deg_sections.csv      section table, BOTH arms, (b) lattice-blind
b_cap{5,15,40}deg_phase.csv

apd_v5.py       n_eff table, taper integral, metrics
solve_v5.py     the independent-arm LP and the width search
run_v5.py       runs all six cases and writes the CSVs
verify_v5.py    reads the CSVs back and checks every requirement
plot_v5.py      the four verification figures

REQUIREMENTS.md  every requirement with its source
VERIFICATION.md  measured results, generated by verify_v5.py
fig_v5_phase.png / _arms.png / _bias.png / _robust.png
```

**Section table format.** One file per case, carrying **both arms** — the `arm`
column says which. (They cannot sit side by side as paired rows: once the
lengths are independent the arms have different numbers of elements.) Elements
are in order along each arm, alternating taper and straight. `start_um` and
`end_um` are absolute positions from that arm's input plane. A `taper` row has
`width_start_um` ≠ `width_end_um` and `taper_profile = raised_cosine`, meaning
w(z) = w0 + (w1 − w0)·(1 − cos(πz/L))/2. **Both arms' last `end_um` are equal**,
which is the equal-length requirement visible directly in the file. The header
carries φ₀ with its sign, both arm totals, their difference in nm, the π branch,
and the note that widths carry no mask bias.

### Two bugs found by the verification, worth stating

1. **The trim sign was inverted in the published curves.** The `trimmed` columns
   came out *larger* than `raw` (0.0012° → 0.0444°) because the trim LP returned
   a value to be subtracted while the writer added it. Caught because a trim
   that makes things worse is obviously wrong. Now 2.204° → 0.066°.
2. **A −π design was measured against +π**, giving a "worst" of 360.3004°
   instead of 0.3004° for (b) at cap 40°. Caught because the number was absurd.
   The branch is now written into every file so no reader has to infer it.

Both were in my reporting, not the designs — but both would have shipped wrong
numbers, which is the reason `verify_v5.py` reads the delivered files back
rather than trusting the solver's own output.
