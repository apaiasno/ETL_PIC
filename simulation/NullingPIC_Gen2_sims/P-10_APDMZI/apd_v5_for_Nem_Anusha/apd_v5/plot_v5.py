"""Verification plots for APD v5: one figure per requirement, from the shipped CSVs.

Everything plotted here is re-read from the delivered *_top_arm.csv /
*_bottom_arm.csv / *_phase.csv files and re-evaluated with apd_v5, so the plots
check the deliverables rather than the solver's in-memory state. If a published
number were wrong, these figures would show it.

FIGURES
  fig_v5_phase.png      phase error vs wavelength, all six cases, 3 width biases
  fig_v5_arms.png       arm-length equality and the geometry of both arms
  fig_v5_bias.png       what each bias cap buys, and the trim each case needs
  fig_v5_robust.png     dphi/dw across the band, and length-mismatch sensitivity
"""
import csv
import glob
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import apd_v5 as P

CASES = [("c", 5), ("c", 15), ("c", 40), ("b", 5), ("b", 15), ("b", 40)]
NAME = {"c": "(c) standard — P-10a / A1-10 / A1-18 / A1-19b",
        "b": "(b) lattice-blind — P-10b / A1-19"}
BIASLBL = ["−50 nm", "0 nm", "+50 nm"]
# The delivered worst-after-trim per case, from SUMMARY.csv. The phase figure
# asserts against these so a column mix-up cannot mislabel a curve again.
EXPECTED = {("c", 5): 0.1016, ("c", 15): 0.0537, ("c", 40): 0.0104,
            ("b", 5): 1.0008, ("b", 15): 0.5015, ("b", 40): 0.3004}
BCOL = ["#2b6cb0", "#111111", "#c05621"]


def load_arm(stem, arm):
    """Read one arm out of the merged section table.

    The table carries both arms with an `arm` column (they have different
    element counts once the lengths are independent, so they cannot share rows).
    """
    lines = [l for l in open(f"{stem}_sections.csv") if not l.startswith("#")]
    rows = [r for r in csv.DictReader(lines) if r["arm"] == arm]
    w, L, tap, total = [], [], [], 0.0
    for r in rows:
        ln = float(r["length_um"])
        total += ln
        if r["kind"] == "taper":
            tap.append(ln)
        else:
            w.append(float(r["width_start_um"]))
            L.append(ln)
    return w, L, tap, total, rows


def load_case(tag, cap):
    stem = f"{tag}_cap{cap:.0f}deg"
    if not os.path.exists(f"{stem}_sections.csv"):
        return None
    wt, Lt, tt, at, rt = load_arm(stem, "top")
    wb, Lb, tb, ab, rb = load_arm(stem, "bottom")
    phi0 = None
    # Read the phase columns BY NAME. Reading them by position silently
    # mislabelled every curve the moment the geometry_* columns were added
    # ahead of raw_*: the figure then plotted the UNTRIMMED curves under a
    # "worst after trim" title (2.2355 deg where the design is 0.1016 deg).
    body, header = [], None
    for line in open(f"{stem}_phase.csv"):
        if line.startswith("#"):
            m = re.search(r"phi0\s*=\s*([-+0-9.eE]+)\s*deg", line)
            if m:
                phi0 = float(m.group(1))
            continue
        if line.startswith("wavelength"):
            header = [h.strip() for h in line.split(",")]
            continue
        body.append(line)
    rows = list(csv.DictReader(body, fieldnames=header))
    SUF = ("-50nm", "0nm", "+50nm")
    grab = lambda pre: np.array(
        [[float(r[f"{pre}_{s}"]) for s in SUF] for r in rows]).T
    return dict(tag=tag, cap=cap, stem=stem, wt=wt, wb=wb, Lt=Lt, Lb=Lb,
                tap_t=tt, tap_b=tb, arm_top=at, arm_bot=ab,
                rows_t=rt, rows_b=rb, phi0_deg=phi0,
                lam=np.array([float(r["wavelength_um"]) for r in rows]),
                geometry=grab("geometry"), raw=grab("raw"),
                trimmed=grab("trimmed"))


def style(ax):
    ax.grid(True, alpha=0.18, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def guides(ax, lo=-0.25, hi=0.25):
    for g, c, ls in ((0.0, "#444", "-"), (0.05, "#2f855a", ":"),
                     (0.10, "#b7791f", "--"), (0.20, "#c53030", "-.")):
        for s in ((1,) if g == 0 else (1, -1)):
            ax.axhline(s * g, color=c, ls=ls, lw=0.8, alpha=0.75,
                       zorder=0)
    ax.set_ylim(lo, hi)


# ---------------------------------------------------------------- fig 1: phase
def fig_phase(cases):
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2), sharex=True)
    for ax, (tag, cap) in zip(axes.ravel(), CASES):
        c = cases.get((tag, cap))
        style(ax)
        if c is None:
            # No CSV on disk. That means either not yet solved or genuinely
            # infeasible - this script cannot tell which, so it says so rather
            # than asserting one. run_v5.py's log distinguishes them.
            ax.text(0.5, 0.5, "no CSV\n(not solved, or infeasible)",
                    ha="center", va="center", transform=ax.transAxes,
                    color="#a0aec0", fontsize=11)
            ax.set_title(f"{tag}, cap {cap}°", fontsize=11)
            continue
        y = c["trimmed"]
        for b in range(3):
            ax.plot(c["lam"] * 1000, y[b], color=BCOL[b], lw=1.7,
                    label=f"width bias {BIASLBL[b]}")
        worst = np.abs(y).max()
        # Guard the label against the curve: the title claims "worst after
        # trim", so the plotted data must actually BE the trimmed curve. A
        # column mix-up once put the untrimmed curves under this title.
        if worst > 1.5 * EXPECTED[(tag, cap)] + 1e-6:
            raise AssertionError(
                f"{tag} cap{cap}: plotted worst {worst:.4f} deg but the "
                f"delivered design is {EXPECTED[(tag, cap)]:.4f} deg - the "
                f"wrong column is being plotted")
        guides(ax, -max(0.26, 1.3 * worst), max(0.26, 1.3 * worst))
        kind = "worst after trim" if tag == "c" else "handed to lattice"
        ax.set_title(f"{tag}, bias cap {cap}°   "
                     f"$\\varphi_0$ = {c['phi0_deg']:+.2f}°   "
                     f"{kind} {worst:.4f}°", fontsize=10.5)
        if (tag, cap) == CASES[0]:
            ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    for ax in axes[1]:
        ax.set_xlabel("wavelength (nm)")
    for ax in axes[:, 0]:
        ax.set_ylabel("$\\Delta\\varphi - \\pi$  (deg)")
    fig.suptitle("APD v5 — phase error FROM $\\pi$:  "
                 "$\\Delta\\varphi(\\lambda) - \\pi$, so 0° = perfectly "
                 "$\\pi$ out of phase\n"
                 "after the designed heater bias $\\varphi_0$ and the per-bias "
                 "±2° trim   •   guides at 0, ±0.05, ±0.10, ±0.20°   •   "
                 "equal-length arms, no path offset",
                 fontsize=12.5, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig("fig_v5_phase.png", dpi=155)
    print("wrote fig_v5_phase.png")


# ---------------------------------------------------------------- fig 2: arms
def fig_arms(cases):
    have = [k for k in CASES if k in cases]
    # Taller canvas and a bigger hspace: at 9.0 in / 0.62 each row's left-aligned
    # title landed on the x-axis labels of the row above it.
    fig = plt.figure(figsize=(15.5, 11.6))
    gs = fig.add_gridspec(len(have) + 1, 1,
                          height_ratios=[1.0] * len(have) + [1.9], hspace=1.05)
    cmap = plt.get_cmap("viridis")
    for row, key in enumerate(have):
        c = cases[key]
        ax = fig.add_subplot(gs[row])
        style(ax)
        ax.spines["left"].set_visible(False)
        for arm, rows, y0 in (("top", c["rows_t"], 0.55),
                              ("bottom", c["rows_b"], 0.05)):
            for r in rows:
                z, L = float(r["start_um"]), float(r["length_um"])
                w0, w1 = float(r["width_start_um"]), float(r["width_end_um"])
                frac = (0.5 * (w0 + w1) - 2.3) / (6.75 - 2.3)
                h = 0.08 + 0.30 * frac
                ax.add_patch(Rectangle((z, y0 + (0.38 - h) / 2), L, h,
                                       facecolor=cmap(frac),
                                       edgecolor="white", lw=0.35))
            ax.text(-55, y0 + 0.19, arm, ha="right", va="center", fontsize=9)
        ax.set_xlim(-180, max(c["arm_top"], c["arm_bot"]) * 1.012)
        ax.set_ylim(0, 1.0)
        ax.set_yticks([])
        ax.set_title(f"{c['tag']}, cap {c['cap']}°   "
                     f"top {c['arm_top']:.3f} µm   "
                     f"bottom {c['arm_bot']:.3f} µm   "
                     f"difference {1000*(c['arm_top']-c['arm_bot']):+.3f} nm",
                     fontsize=10, loc="left")
        if row == len(have) - 1:
            ax.set_xlabel("position along the arm (µm)")

    ax = fig.add_subplot(gs[-1])
    style(ax)
    # A log axis cannot show an exact zero, so plot the arm difference on a
    # LINEAR nm axis against the v3 offsets it replaces: v5's bars sit on the
    # zero line, which is the point.
    labels = [f"{t}\ncap {c}°" for t, c in have]
    diffs = [1000 * (cases[k]["arm_top"] - cases[k]["arm_bot"]) for k in have]
    xs = np.arange(len(have))
    ax.axhline(98.3, color="#c53030", ls="--", lw=1.3,
               label="v3 (c) needed +98.3 nm  (= 33.3° at 1550 nm)")
    ax.axhline(141.8, color="#b7791f", ls=":", lw=1.3,
               label="v3 (b) needed +141.8 nm  (= 48.0°)")
    ax.axhline(0, color="#2f855a", lw=1.6)
    ax.plot(xs, diffs, "o", color="#2f855a", ms=11, zorder=5,
            label="v5 (this delivery): 0.000 nm, every case")
    for x, d in zip(xs, diffs):
        # Below the marker: above is the 98.3 nm line and the legend.
        ax.annotate(f"{d:+.3f} nm", (x, d), textcoords="offset points",
                    xytext=(0, -14), ha="center", fontsize=8, color="#2f855a")
    # Headroom so the legend clears the 141.8 nm line and the markers: the two
    # reference lines span the full width, so the only free space is above them.
    ax.set_ylim(-60, 300)
    ax.set_yticks([0, 50, 100, 150])
    ax.set_xlim(-0.6, len(have) - 0.4)
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("top − bottom arm length (nm)")
    ax.set_title("Requirement R1: equal total arm length — exact on the 1 nm "
                 "quoting grid, in the published tables themselves",
                 fontsize=10, loc="left")
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    fig.suptitle("APD v5 — arm geometry and the equal-length requirement\n"
                 "colour = waveguide width; both arms begin at z = 0 and end in "
                 "one plane", fontsize=12.5, y=0.995)
    fig.savefig("fig_v5_arms.png", dpi=155, bbox_inches="tight")
    print("wrote fig_v5_arms.png")


# ---------------------------------------------------------------- fig 3: bias
def fig_bias(cases):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    caps = [5, 15, 40]
    # a) what the cap buys
    ax = axes[0]; style(ax)
    for tag, col, mk in (("c", "#2b6cb0", "o"), ("b", "#c05621", "s")):
        xs, ys = [], []
        for cap in caps:
            c = cases.get((tag, cap))
            if c is None:
                continue
            xs.append(cap); ys.append(np.abs(c["trimmed"]).max())
        ax.plot(xs, ys, mk + "-", color=col, lw=1.8, ms=7,
                label=f"{tag}: " + ("worst after trim" if tag == "c"
                                    else "handed to lattice"))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(caps); ax.set_xticklabels([f"{c}°" for c in caps])
    # A log axis keeps its own minor ticks, so matplotlib's "6x10^0" / "2x10^1"
    # labels print straight through the three cap labels set above.
    ax.set_xticks([], minor=True)
    ax.axhline(0.3, color="#c53030", ls="--", lw=1,
               label="Nem's 0.3° lattice allowance")
    ax.set_xlabel("bias cap $|\\varphi_0|$"); ax.set_ylabel("worst residual (deg)")
    ax.set_title("What each bias level buys", fontsize=10.5)
    ax.legend(fontsize=8, frameon=False)

    # b) the bias actually used
    ax = axes[1]; style(ax)
    have = [k for k in CASES if k in cases]
    xs = np.arange(len(have))
    used = [cases[k]["phi0_deg"] for k in have]
    lim = [k[1] for k in have]
    ax.bar(xs - 0.19, np.abs(used), 0.36, color="#2b6cb0", label="$|\\varphi_0|$ used")
    ax.bar(xs + 0.19, lim, 0.36, color="#cbd5e0", label="cap")
    for x, u in zip(xs, used):
        ax.text(x - 0.19, abs(u) + 0.7, f"{u:+.1f}°", ha="center", fontsize=7.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{t}\n{c}°" for t, c in have], fontsize=8.5)
    ax.set_ylabel("heater bias at 1550 nm (deg)")
    ax.set_title("Designed bias $\\varphi_0$ (+ = extra phase in the top arm)",
                 fontsize=10.5)
    ax.legend(fontsize=8, frameon=False)

    # c) the extra per-bias trim
    ax = axes[2]; style(ax)
    for i, key in enumerate(have):
        c = cases[key]
        # re-fit the trim from the published curves
        tr = []
        for b in range(3):
            d = c["trimmed"][b] - c["raw"][b]
            tr.append(float(np.mean(d / (1.55 / c["lam"]))))
        ax.plot([i - 0.22, i, i + 0.22], tr, "o", color=BCOL[1], ms=5)
        ax.plot([i - 0.22, i + 0.22], [tr[0], tr[2]], "-", color="#a0aec0", lw=1)
    ax.axhspan(-2, 2, color="#2f855a", alpha=0.12, zorder=0,
               label="±2° fabrication trim budget")
    ax.axhline(0, color="#444", lw=0.8)
    ax.set_xticks(np.arange(len(have)))
    ax.set_xticklabels([f"{t}\n{c}°" for t, c in have], fontsize=8.5)
    ax.set_ylabel("per-bias trim re-fitted (deg)")
    ax.set_title("Trim needed at −50 / 0 / +50 nm width bias", fontsize=10.5)
    ax.legend(fontsize=8, frameon=False)
    fig.suptitle("APD v5 — the heater-shaped bias replaces v3's physical path "
                 "offset   (a heater goes as 1/λ, extra guide as "
                 "$n_{eff}(\\lambda)/\\lambda$)", fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig("fig_v5_bias.png", dpi=155, bbox_inches="tight")
    print("wrote fig_v5_bias.png")


# ---------------------------------------------------------------- fig 4: robustness
def fig_robust(cases):
    """Clanusha's items 6 and 7: dphi/dw across the band, and dphi per nm of length."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    ax = axes[0]; style(ax)
    for key in [k for k in CASES if k in cases]:
        c = cases[key]
        # dphi/dw by central difference on a common width shift
        d = 0.01
        up = _shifted(c, +d); dn = _shifted(c, -d)
        slope = np.degrees((up - dn) / (2 * d)) / 1000.0   # deg per nm
        ax.plot(c["lam"] * 1000, slope, lw=1.6,
                label=f"{c['tag']}, cap {c['cap']}°")
    ax.axhline(0, color="#444", lw=0.8)
    ax.set_xlabel("wavelength (nm)")
    ax.set_ylabel("d$\\varphi$/dw  (deg per nm of common width shift)")
    ax.set_title("Item 6: sensitivity to a uniform width/etch shift", fontsize=10.5)
    ax.legend(fontsize=7.5, frameon=False, ncol=2)

    ax = axes[1]; style(ax)
    j = len(P.LAM) // 2
    nl = P.neff(P.GUIDE)
    per_nm = np.degrees(P.K * nl) / 1000.0
    ax.plot(P.LAM * 1000, per_nm, lw=2, color="#2b6cb0")
    ax.annotate(f"{per_nm[j]:.4f}°/nm at 1550 nm",
                (1550, per_nm[j]), textcoords="offset points", xytext=(10, 14),
                fontsize=9, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_xlabel("wavelength (nm)")
    ax.set_ylabel("phase error (deg) per nm of arm-length mismatch")
    ax.set_title("Item 7: 1 nm of length mismatch → 0.34°\n"
                 "(this is why v3's 98.3 nm was 33.3°)", fontsize=10.5)

    ax = axes[2]; style(ax)
    have = [k for k in CASES if k in cases]
    wide = []
    for key in have:
        c = cases[key]
        lt = sum(L for w, L in zip(c["wt"], c["Lt"]) if w > 4.5)
        lb = sum(L for w, L in zip(c["wb"], c["Lb"]) if w > 4.5)
        wide.append((lt, lb))
    xs = np.arange(len(have))
    ax.bar(xs - 0.19, [w[0] for w in wide], 0.36, color="#2b6cb0", label="top")
    ax.bar(xs + 0.19, [w[1] for w in wide], 0.36, color="#c05621", label="bottom")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{t}\n{c}°" for t, c in have], fontsize=8.5)
    ax.set_ylabel("length above 4.5 µm width (µm)")
    ax.set_title("Item 6, cancellation: similar 'wide' totals in both arms\n"
                 "make a common shift partly self-cancelling", fontsize=10.5)
    ax.legend(fontsize=8, frameon=False)
    fig.suptitle("APD v5 — fabrication robustness (Clanusha's items 6 and 7)",
                 fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig("fig_v5_robust.png", dpi=155, bbox_inches="tight")
    print("wrote fig_v5_robust.png")


def _shifted(c, d):
    """Differential phase with every width shifted by d um (tapers follow).

    arm_opl takes the bias as an argument and applies it to the section widths
    AND to the taper end widths, which is what a uniform etch shift does.
    """
    return P.K * (P.arm_opl(c["wt"], c["Lt"], c["tap_t"], d)
                  - P.arm_opl(c["wb"], c["Lb"], c["tap_b"], d))


def main():
    cases = {}
    for tag, cap in CASES:
        c = load_case(tag, cap)
        if c is not None:
            cases[(tag, cap)] = c
    if not cases:
        print("no cases found - run run_v5.py first")
        return
    print(f"loaded {len(cases)} cases: "
          + ", ".join(f"{t} cap{c}" for t, c in cases))
    fig_phase(cases)
    fig_arms(cases)
    fig_bias(cases)
    fig_robust(cases)


if __name__ == "__main__":
    main()
