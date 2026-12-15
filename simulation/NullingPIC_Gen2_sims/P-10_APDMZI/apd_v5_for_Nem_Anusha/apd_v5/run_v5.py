"""Run both designs at all three bias caps and write every deliverable.

Six cases: (c) standard and (b) lattice-blind, each at |phi0| <= 5, 15, 40 deg.

Seeds: the v4 equal-arm widths, which already satisfy the equal-length
constraint, plus the v3 widths as a second start. Whichever LP comes out better
at a given cap is the one that gets refined. Coordinate descent then walks the
widths on the table's 0.05 um grid.
"""
import sys
import numpy as np

sys.path.insert(0, ".")
import apd_v5 as P
import solve_v5 as S

CASES = [
    # tag, mode, arm-length cap (um), seeds
    ("c", "standard", 3680.0),
    ("b", "lattice_blind", 2500.0),
]
CAPS = [5.0, 15.0, 40.0]

SEED = {
    "c": (
        # v4 P-10a widths (already an equal-arm design)
        ([2.75, 6.50, 5.55, 2.55, 2.70, 2.70, 3.00, 2.80],
         [3.90, 4.05, 4.15, 4.35, 4.35, 3.50, 3.55, 2.35]),
        # v3 (c) widths
        ([3.20, 6.20, 6.45, 6.10, 2.95, 3.10, 2.90, 2.80],
         [4.35, 3.90, 5.05, 4.30, 4.80, 2.40, 5.00, 2.35]),
    ),
    "b": (
        ([6.65, 6.15, 2.85, 6.70, 6.05, 2.80, 5.85, 3.20],
         [5.35, 5.25, 3.85, 4.95, 5.20, 4.75, 2.35, 4.40]),
        ([6.65, 5.45, 5.85, 5.90, 6.10, 2.65, 4.20, 3.00],
         [2.45, 5.25, 4.50, 4.95, 5.20, 4.75, 4.05, 4.80]),
    ),
}


def clamp(ws):
    """Pull a seed width onto the v5 candidate grid."""
    return [float(min(P.WCAND, key=lambda c: abs(c - w))) for w in ws]


def run_case(tag, mode, L_cap, cap):
    """Try each seed on each promising pi branch; keep the lexicographic best.

    Branches are screened BEFORE refining them: a seed sitting 8-10 deg from a
    +-3pi branch never becomes competitive with one already at 0.1 deg on +pi,
    and refining it wasted most of the first run's time. Only branches within
    PRUNE of the best screened start get a full coordinate descent.
    """
    PRUNE = np.radians(2.0)
    starts = []
    for si, (wt0, wb0) in enumerate(SEED[tag]):
        wt0, wb0 = clamp(wt0), clamp(wb0)
        for t in (np.pi, -np.pi, 3 * np.pi, -3 * np.pi):
            s0, r0 = S.score(wt0, wb0, L_cap, mode, cap, t)
            if r0 is not None:
                starts.append((s0, si, wt0, wb0, t))
    if not starts:
        return None
    floor = min(s[1] for s, *_ in starts)
    best, s_best = None, None
    for s0, si, wt0, wb0, t in starts:
        if s0[1] > floor + PRUNE:
            print(f"    {tag} cap{cap:.0f} seed{si} t={t/np.pi:+.0f}pi: "
                  f"start {np.degrees(s0[1]):.3f} deg - pruned", flush=True)
            continue
        r = S.search(wt0, wb0, L_cap, mode, cap, target=t,
                     tag=f"{tag} cap{cap:.0f} seed{si} t={t/np.pi:+.0f}pi")
        if r is None:
            continue
        s, _ = S.score(r["wt"], r["wb"], L_cap, mode, cap, t)
        if s_best is None or s[0] < s_best[0] - 1e-12 or (
                abs(s[0] - s_best[0]) < 1e-12 and s[1] < s_best[1] - 1e-12):
            best, s_best = r, s
    if best is None:
        return None
    return S.analyse(S.snap(best))


def write(a, tag, cap):
    """One section table carrying BOTH arms, the phase CSV, and a summary line.

    Hani: no need for a file per arm. The arms have different numbers of
    elements once their lengths are independent, so they cannot share rows
    side by side - the table carries an `arm` column instead and lists the top
    arm's elements then the bottom arm's. Same information, one file.
    """
    stem = f"{tag}_cap{cap:.0f}deg"
    with open(f"{stem}_sections.csv", "w", newline="\n") as f:
        f.write(f"# APD ({tag}), bias cap {cap:.0f} deg. "
                f"Designed heater bias phi0 = {np.degrees(a['phi0']):+.9f} deg "
                f"at 1550 nm (+ = extra phase in the TOP arm).\n")
        f.write(f"# Both arms span {a['arm_top']:.6f} um; "
                f"difference {a['arm_diff_nm']:+.4f} nm. Elements are in order "
                f"along each arm, start/end measured from the input plane.\n")
        f.write("# taper_profile raised_cosine means "
                "w(z) = w0 + (w1-w0)*(1-cos(pi z/L))/2. Widths are "
                "as-simulated, NO mask bias applied.\n")
        # Record the branch explicitly. Any ODD multiple of pi is a half-wave
        # and equally good for nulling, so the solver takes whichever the
        # geometry reaches - but a reader who assumes +pi is wrong by 2 pi
        # (360 deg) on a -pi design.
        f.write(f"# target_branch = {a['target']/np.pi:+.0f}*pi  "
                "(any odd multiple of pi is a half-wave; the phase error is "
                "measured from THIS one)\n")
        f.write("arm,element,kind,start_um,end_um,length_um,"
                "width_start_um,width_end_um,taper_profile\n")
        for arm, geom in (("top", a["geom_t"]), ("bottom", a["geom_b"])):
            for i, (kind, z, L, w0, w1) in enumerate(geom):
                prof = "raised_cosine" if kind == "taper" else "-"
                f.write(f"{arm},{i+1},{kind},{z:.6f},{z+L:.6f},{L:.6f},"
                        f"{w0:.3f},{w1:.3f},{prof}\n")
    with open(f"{stem}_phase.csv", "w", newline="\n") as f:
        f.write("# PHASE ERROR FROM PI: the tabulated quantity is "
                "(d_phi(lam) - pi) in degrees, so 0 means the two arms are "
                "exactly pi out of phase.\n")
        f.write("# geometry_* = the BARE WAVEGUIDE, no heater bias and no "
                "trim. THIS is what a BeamPROP/FemSIM run of the drawn "
                "geometry should reproduce.\n")
        f.write("#   Its mean offset is the designed bias phi0 (a simulation "
                "with no heater cannot supply it); its PEAK-TO-PEAK across "
                "1450-1650 nm is the achromaticity and is what should match.\n")
        f.write("#   d_phi(lam) = integral of (2 pi/lam)"
                "[n_eff_top(z,lam) - n_eff_bot(z,lam)] dz "
                "over the whole arm, tapers included.\n")
        f.write(f"# Includes the designed heater bias phi0 "
                f"= {np.degrees(a['phi0']):+.9f} deg at 1550 nm.\n")
        f.write("# columns _trimmed include the per-bias trim re-fitted within "
                "+-2 deg; _raw do not\n")
        biased = a["err"] + a["phi0"] * P.TRIM_BASIS
        trimmed = np.array([biased[b] + a["per_bias"][b]["trim"] * P.TRIM_BASIS
                            for b in range(len(P.BIASES))])
        # BeamPROP sees the waveguide only - no heater, no lattice - so the
        # first columns are the BARE GEOMETRY: phi0 not applied, no trim.
        # This is the curve Anusha can compare against directly. Its mean
        # offset is the designed bias (which her sim cannot supply); its
        # PEAK-TO-PEAK is the achromaticity, which is what should match.
        cols = ["geometry", "raw", "trimmed"]
        data = [a["err"], biased, trimmed]
        if a["mode"] == "lattice_blind":
            # Nem asks for (b) "with the lattice-blind split": the curve the
            # lattice CAN remove (its best cubic-plus-1/lam fit, i.e. what a
            # 3-section MZI lattice per arm absorbs) and the part it CANNOT,
            # which is the quantity (b) is optimised against. lattice + blind
            # = trimmed, column by column.
            B = P.lattice_basis()
            lat = np.zeros_like(trimmed)
            for b in range(len(P.BIASES)):
                _, coef = P._minimax(trimmed[b], B)
                lat[b] = B @ coef
            cols += ["lattice", "blind"]
            data += [lat, trimmed - lat]
            f.write("# lattice-blind split of the trimmed curve: "
                    "lattice_* is what a cubic-capable 3-section MZI lattice "
                    "removes, blind_* is what it cannot. "
                    "lattice_X + blind_X = trimmed_X.\n")
        f.write("wavelength_um," + ",".join(
            f"{c}_{s}" for c in cols for s in ("-50nm", "0nm", "+50nm")) + "\n")
        for j, lam in enumerate(P.LAM):
            row = [f"{lam:.3f}"]
            for d in data:
                row += [f"{np.degrees(d[b, j]):.6f}" for b in range(3)]
            f.write(",".join(row) + "\n")
    return stem


def main():
    rows = []
    for tag, mode, L_cap in CASES:
        for cap in CAPS:
            print(f"\n=== {tag} ({mode}), |phi0| <= {cap:.0f} deg, "
                  f"arms <= {L_cap:.0f} um ===", flush=True)
            a = run_case(tag, mode, L_cap, cap)
            if a is None:
                print("  INFEASIBLE", flush=True)
                rows.append((tag, cap, None))
                continue
            stem = write(a, tag, cap)
            print(f"  arms {a['arm_top']:.3f} / {a['arm_bot']:.3f} um "
                  f"(diff {a['arm_diff_nm']:+.3f} nm)")
            print(f"  phi0 {np.degrees(a['phi0']):+.3f} deg   "
                  f"worst after trim {np.degrees(a['worst']):.4f} deg   "
                  f"blind {np.degrees(a['blind']):.4f} deg")
            if mode == "lattice_blind":
                al = a.get("allowance_deg", 0.3)
                note = ("" if al <= 0.3 + 1e-9 else
                        f"  <-- EXCEEDS Nem's 0.3 deg; the bias cap is what "
                        f"binds, not the length")
                print(f"  lattice allowance needed: {al:.1f} deg{note}")
            for bv, x in zip(P.BIASES, a["per_bias"]):
                print(f"    bias {bv*1000:+.0f} nm: trim {np.degrees(x['trim']):+.3f} deg, "
                      f"left {np.degrees(x['worst']):.4f} deg")
            print(f"  wrote {stem}_*.csv")
            rows.append((tag, cap, a))
            np.save(f"{stem}.npy", np.array([a], dtype=object), allow_pickle=True)

    summary(rows)


def summary(rows):
    """One line per case: total length, bias, worst-case residual (Nem's ask)."""
    out = ["# APD v5 - one line per case",
           "# total length is per ARM (both arms are equal); bias is phi0 at "
           "1550 nm, + = extra phase in the top arm;",
           "# residual is the worst |d_phi - pi| in 1450-1650 nm over width "
           "biases -50/0/+50 nm, after phi0 and a <=2 deg re-fitted trim.",
           "# geometry_mean_deg / geometry_p2p_deg are the BARE waveguide, no "
           "heater and no trim: what a BeamPROP run of the drawn geometry "
           "should reproduce.",
           "design,bias_cap_deg,arm_length_um,arms_equal_to_nm,phi0_deg,"
           "pi_branch,geometry_mean_deg,geometry_p2p_deg,"
           "worst_residual_deg,lattice_blind_deg,metric"]
    print("\n\n================ SUMMARY ================")
    for tag, cap, a in rows:
        if a is None:
            line = f"{tag},{cap:.0f},,,,,,,infeasible"
            print(f"{tag}  cap {cap:>2.0f} deg : infeasible")
            out.append(line)
            continue
        metric = ("worst after trim" if a["mode"] == "standard"
                  else "lattice-blind (remainder to lattice must be <=0.3 deg)")
        txt = (f"{tag}  cap {cap:>2.0f} deg : arms {a['arm_top']:.3f} um "
               f"(equal to {abs(a['arm_diff_nm']):.3f} nm), "
               f"bias {np.degrees(a['phi0']):+7.2f} deg, "
               f"worst residual {np.degrees(a['worst']):.4f} deg"
               + (f", lattice-blind {np.degrees(a['blind']):.4f} deg"
                  if a["mode"] != "standard" else ""))
        print(txt)
        # Bare-geometry peak-to-peak: what BeamPROP can check without a heater.
        g = np.degrees(a["err"][1])
        out.append(f"{tag},{cap:.0f},{a['arm_top']:.3f},"
                   f"{abs(a['arm_diff_nm']):.4f},"
                   f"{np.degrees(a['phi0']):+.6f},"
                   f"{a['target']/np.pi:+.0f}pi,"
                   f"{g.mean():+.3f},{g.max()-g.min():.4f},"
                   f"{np.degrees(a['worst']):.4f},"
                   f"{np.degrees(a['blind']):.4f},{metric}")
    open("SUMMARY.csv", "w", newline="\n").write("\n".join(out) + "\n")
    print("\nwrote SUMMARY.csv")


if __name__ == "__main__":
    main()
