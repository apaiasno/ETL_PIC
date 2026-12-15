"""APD v5 solver: independent per-arm lengths, equal total arm length, heater bias.

THE LINEAR PROGRAM
  Unknowns: the two arms' section lengths Lt, Lb; the designed heater bias phi0;
  a per-width-bias trim t_b; (lattice-blind only) per-bias lattice coefficients
  and a per-bias allowance trim; and the minimax variable.

  The differential phase is linear in both length vectors, the bias enters as
  phi0 * (1550/lam), and "both arms the same total length" is ONE linear
  equality:

      sum_i Lt_i - sum_i Lb_i = tap_bot_total - tap_top_total

  so the whole thing stays an LP and solves in milliseconds. Going from 8 to 16
  length unknowns barely moves the solve time; Anusha's convergence worry
  applies to nonlinear search, not to this.

  The arm length cap is a second linear inequality, left as an inequality (not
  an equality) so the solver may use less than the full budget when that helps.

WIDTHS
  Chosen by discrete coordinate descent on the table's own 0.05 um grid, each
  trial width re-solving the LP exactly. No width is ever interpolated off-grid
  and none leaves 2.35-6.70 um, so the +-50 nm bias stays inside the table.

1 nm GRID
  The LP returns continuous lengths. snap() rounds every length to 1 nm and then
  repairs the equality on that grid by pushing the residual (at most a few nm)
  into the longest section of the shorter arm, so the arms are equal to the nm
  in the numbers Anusha will draw from - not just in the continuous solution.
"""
import numpy as np
from scipy.optimize import linprog

import apd_v5 as P

LAM, K, BIASES, NOMINAL = P.LAM, P.K, P.BIASES, P.NOMINAL
NB, NL = len(BIASES), len(LAM)
TB = P.TRIM_BASIS


def _coef(widths):
    """c[b][j][i] = (2pi/lam_j) n_eff(w_i + bias_b, lam_j), the rad/um of section i."""
    out = np.zeros((NB, NL, len(widths)))
    for b, bv in enumerate(BIASES):
        for i, w in enumerate(widths):
            out[b, :, i] = K * P.neff(w + bv)
    return out


def solve(wt, wb, L_cap, mode="standard", phi0_cap_deg=15.0, target=np.pi,
          trim_max_deg=2.0, allowance_deg=0.3, L_min=P.L_MIN):
    """One LP. Returns a result dict, or None if infeasible.

    L_cap is the maximum TOTAL length of each arm (straights + that arm's tapers).
    phi0_cap_deg caps the designed heater bias; trim_max_deg is the extra per-bias
    trim for fabrication spread.
    """
    n = len(wt)
    tap_t, tap_b = P.arm_tapers(wt), P.arm_tapers(wb)
    Tt, Tb = float(sum(tap_t)), float(sum(tap_b))
    if L_cap - Tt < n * L_min or L_cap - Tb < n * L_min:
        return None

    ct, cb = _coef(wt), _coef(wb)
    const = np.zeros((NB, NL))
    for b, bv in enumerate(BIASES):
        const[b] = K * (P.arm_taper_opl(wt, tap_t, bv)
                        - P.arm_taper_opl(wb, tap_b, bv))

    blind = mode == "lattice_blind"
    Blat = P.lattice_basis() if blind else None
    nk = Blat.shape[1] if blind else 0
    # layout: [Lt(n) | Lb(n) | phi0 | trim(NB) | lat(NB*nk) | allow(NB) | t]
    i_phi = 2 * n
    i_trim = i_phi + 1
    i_lat = i_trim + NB
    i_allow = i_lat + NB * nk
    nv = i_allow + (NB if blind else 0) + 1
    tmax = np.radians(trim_max_deg)
    pmax = np.radians(phi0_cap_deg)

    # Assemble the minimax block for all (bias, wavelength) pairs at once.
    # Building these 126-252 rows one at a time in Python dominated the solve
    # (0.022 s -> the width search would have taken hours); as array slices the
    # LP setup is negligible next to HiGHS itself.
    M = NB * NL
    blk = np.zeros((M, nv))
    bj = np.repeat(np.arange(NB), NL)
    jj = np.tile(np.arange(NL), NB)
    blk[:, :n] = ct.reshape(M, n)
    blk[:, n:2 * n] = -cb.reshape(M, n)
    blk[:, i_phi] = TB[jj]
    if blind:
        for b in range(NB):
            sl = slice(b * NL, (b + 1) * NL)
            blk[sl, i_lat + b * nk: i_lat + (b + 1) * nk] = -Blat
    else:
        blk[np.arange(M), i_trim + bj] = TB[jj]
    rhs0 = (target - const).reshape(M)

    t_col = np.zeros((M, nv)); t_col[:, -1] = -1.0
    rows = [blk + t_col, -blk + t_col]
    rhs = [rhs0, -rhs0]

    if blind:
        # What is handed to the lattice after phi0 and a capped trim must stay
        # inside the allowance at EVERY width bias (Nem, 4 Nov).
        cap = np.radians(allowance_deg)
        alw = np.zeros((M, nv))
        alw[:, :n] = ct.reshape(M, n)
        alw[:, n:2 * n] = -cb.reshape(M, n)
        alw[:, i_phi] = TB[jj]
        alw[np.arange(M), i_allow + bj] = TB[jj]
        rows += [alw, -alw]
        rhs += [rhs0 + cap, -(rhs0 - cap)]

    # each arm within the length cap
    capA = np.zeros((1, nv)); capA[0, :n] = 1.0
    rows.append(capA); rhs.append(np.array([L_cap - Tt]))
    rows = np.vstack(rows); rhs = np.concatenate(rhs)

    # equal total arm length
    eq = np.zeros(nv); eq[:n] = 1.0; eq[n:2 * n] = -1.0

    bounds = ([(L_min, None)] * (2 * n) + [(-pmax, pmax)]
              + [(-tmax, tmax)] * NB
              + [(None, None)] * (NB * nk)
              + [(-tmax, tmax)] * (NB if blind else 0) + [(0, None)])
    res = linprog(np.r_[np.zeros(nv - 1), 1.0],
                  A_ub=rows, b_ub=rhs,
                  A_eq=eq[None, :], b_eq=[Tb - Tt],
                  bounds=bounds, method="highs")
    if res.status != 0:
        return None
    Lt, Lb = res.x[:n], res.x[n:2 * n]
    return dict(wt=list(wt), wb=list(wb), Lt=Lt, Lb=Lb, tap_t=tap_t, tap_b=tap_b,
                phi0=float(res.x[i_phi]), metric=float(res.x[-1]),
                mode=mode, target=target, phi0_cap_deg=phi0_cap_deg,
                allowance_deg=allowance_deg, L_cap=L_cap)


def snap(r, grid_nm=1.0):
    """Round all lengths to the grid and restore exact arm equality on it."""
    g = grid_nm / 1000.0
    Lt = np.round(np.asarray(r["Lt"]) / g) * g
    Lb = np.round(np.asarray(r["Lb"]) / g) * g
    at = Lt.sum() + sum(r["tap_t"])
    ab = Lb.sum() + sum(r["tap_b"])
    d = at - ab                      # push the few-nm residual into one section
    if abs(d) > g / 4:
        arm = Lt if d > 0 else Lb
        arm[int(np.argmax(arm))] -= abs(d)
    out = dict(r)
    out["Lt"], out["Lb"] = Lt, Lb
    return out


def analyse(r, trim_max_deg=2.0):
    """Exact re-evaluation from the quoted numbers, plus every reported metric."""
    err = P.raw_err(r["wt"], r["wb"], r["Lt"], r["Lb"],
                    r["tap_t"], r["tap_b"], r["target"])
    res = P.residual(err, r["phi0"], trim_max_deg)
    gt, at = P.geometry(r["wt"], r["Lt"], r["tap_t"])
    gb, ab = P.geometry(r["wb"], r["Lb"], r["tap_b"])
    out = dict(r)
    out.update(err=err, per_bias=res, geom_t=gt, geom_b=gb,
               arm_top=at, arm_bot=ab, arm_diff_nm=1000.0 * (at - ab),
               worst=max(x["worst"] for x in res),
               blind=P.blind(err, r["phi0"]),
               # what the lattice is handed: leftover after phi0 + capped trim
               handed=max(x["worst"] for x in res))
    return out


ALLOW_LADDER = (0.3, 0.5, 1.0, 1.5, 2.0)


def score(wt, wb, L_cap, mode, phi0_cap_deg, target, allowance_deg=0.3,
          L_min=P.L_MIN):
    """(penalty, metric), result  -- lexicographic, smaller is better.

    For lattice_blind, Nem requires the smooth remainder handed to the lattice
    to stay within 0.3 deg at every width bias. At a given width set that can be
    infeasible, so rather than refuse to start, climb an allowance ladder and
    charge the shortfall as a PENALTY. Comparing (penalty, metric) pairs then
    drives the width search toward 0.3-deg feasibility first and only then
    minimizes the blind residual - instead of settling into a comfortable spot
    that violates the spec.
    """
    if mode != "lattice_blind":
        r = solve(wt, wb, L_cap, mode, phi0_cap_deg, target, L_min=L_min)
        return (None if r is None else (0.0, r["metric"])), r
    for al in ALLOW_LADDER:
        if al < allowance_deg - 1e-9:
            continue
        r = solve(wt, wb, L_cap, mode, phi0_cap_deg, target,
                  allowance_deg=al, L_min=L_min)
        if r is not None:
            return (al - allowance_deg, r["metric"]), r
    return None, None


def search(wt0, wb0, L_cap, mode, phi0_cap_deg, target=np.pi, rounds=8,
           allowance_deg=0.3, verbose=True, tag=""):
    """Discrete coordinate descent over widths, exact LP for lengths each trial."""
    wt, wb = list(wt0), list(wb0)
    s_best, best = score(wt, wb, L_cap, mode, phi0_cap_deg, target, allowance_deg)
    if best is None:
        return None
    for rnd in range(rounds):
        improved = False
        for vec in (wt, wb):
            for i in range(len(vec)):
                cur = vec[i]
                for cand in P.WCAND:
                    if abs(cand - cur) < 1e-9:
                        continue
                    vec[i] = float(cand)
                    s, r = score(wt, wb, L_cap, mode, phi0_cap_deg, target,
                                 allowance_deg)
                    if r is not None and (s[0] < s_best[0] - 1e-12 or
                                          (abs(s[0] - s_best[0]) < 1e-12
                                           and s[1] < s_best[1] - 1e-12)):
                        s_best, best, cur, improved = s, r, float(cand), True
                    vec[i] = cur
        if verbose:
            pen = (f", allowance {best['allowance_deg']:.1f} deg"
                   if s_best[0] > 1e-12 else "")
            print(f"    {tag} round {rnd+1}: {np.degrees(s_best[1]):.4f} deg{pen}",
                  flush=True)
        if not improved:
            break
        wt, wb = list(best["wt"]), list(best["wb"])
    return best
