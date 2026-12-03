''' RSoft installation path, and the import of RSoft's Python tools (RSoftCircuit).

The folders of RSoft's Python tools under RSOFT_ROOT are added to sys.path, then rstools.RSoftCircuit is imported.
Without RSoft's Python tools on this machine, RSoftCircuit is None: reading files (monitors, fields, symbols, mode
tables), geometry, estimates and writing .ind files with Circuit.write still work. What needs RSoft: checking written
files with RSoft's parser (Circuit.write with validate=True, skipped without it), setting symbols in run_sim, running
simulations, and the GDS export (Circuit.export, ind2gds).

Attributes
----------
RSOFT_ROOT : str
    RSoft install folder; the RSOFT_ROOT environment variable overrides the default
    C:/Synopsys/PhotonicSolutions/2024.09-SP2-3/RSoft
RSoftCircuit : class or None
    rstools.RSoftCircuit, or None if RSoft's Python tools cannot be imported
'''
import os
import sys

RSOFT_ROOT = os.environ.get(
    "RSOFT_ROOT", r"C:\Synopsys\PhotonicSolutions\2024.09-SP2-3\RSoft"
)

_PATHS = [
    os.path.join(RSOFT_ROOT, "products", "most", "python"),
    os.path.join(RSOFT_ROOT, "bin"),
    os.path.join(RSOFT_ROOT, "products", "python", "python3.11", "Lib", "site-packages"),
]
for _p in _PATHS:
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from rstools import RSoftCircuit
except ImportError:
    RSoftCircuit = None