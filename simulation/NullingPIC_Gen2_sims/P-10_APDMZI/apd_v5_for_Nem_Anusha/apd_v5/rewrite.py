"""Rewrite all six cases from the solver's own snapshots.

run_v5.py saved a .npy per case holding the full analysed result, including the
pi branch it solved on. Writing from those is exact - no reconstruction, no
branch guessing (remerge.py's hardcoded +pi gave b cap40 a "worst" of 360.3 deg
because that case solved at -pi).
"""
import os
import sys

import numpy as np

sys.path.insert(0, ".")
import apd_v5 as P
import solve_v5 as S
import run_v5 as R


def main():
    rows = []
    for tag, _, _ in R.CASES:
        for cap in R.CAPS:
            stem = f"{tag}_cap{cap:.0f}deg"
            f = f"{stem}.npy"
            if not os.path.exists(f):
                print(f"{stem}: no snapshot")
                continue
            a = np.load(f, allow_pickle=True)[0]
            # re-analyse so every published metric comes from one code path
            a = S.analyse(dict(a))
            R.write(a, tag, cap)
            print(f"{stem}: branch {a['target']/np.pi:+.0f}pi  "
                  f"arms {a['arm_top']:.3f}/{a['arm_bot']:.3f} um "
                  f"({a['arm_diff_nm']:+.4f} nm)  "
                  f"phi0 {np.degrees(a['phi0']):+.3f} deg  "
                  f"worst {np.degrees(a['worst']):.4f} deg  "
                  f"blind {np.degrees(a['blind']):.4f} deg")
            rows.append((tag, cap, a))
            for old in (f"{stem}_top_arm.csv", f"{stem}_bottom_arm.csv"):
                if os.path.exists(old):
                    os.remove(old)
    R.summary(rows)


if __name__ == "__main__":
    main()
