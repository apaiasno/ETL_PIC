''' Command line: check whether a field file's computational domain is large enough.

Usage
-----
    python -m rsoft_lib <file.fld>

Prints the grid size and wavelength of an OUTPUT_AMP_PHASE_3D .fld file, its peak amplitude, the largest amplitude on
the edge of the grid, and their ratio (also in dB). A small edge-to-peak ratio means the field has decayed before the
edge, so the domain is large enough. Without an argument, prints this text.
'''
import sys

import numpy as np

from .fields import read_fld, edge_to_peak_ratio

if len(sys.argv) > 1:
    fd = read_fld(sys.argv[1])
    ratio = edge_to_peak_ratio(fd)
    print(f"Read '{sys.argv[1]}': nx={fd.nx}, ny={fd.ny}, wavelength={fd.wavelength}")
    print(f"Peak amplitude:     {fd.peak_amp():.5E}")
    print(f"Max edge amplitude: {fd.edge_amp_max():.5E}")
    print(f"Edge/peak ratio:    {ratio:.5E} ({20 * np.log10(ratio):.1f} dB)")
else:
    print(__doc__)