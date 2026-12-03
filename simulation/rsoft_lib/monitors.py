''' BeamPROP monitor (.mon) files: a z-series of scalar values per monitor.

File layout: a 5-line header (Monitor #, Path, Type, Tilt, Mode), then one row per z step: z and one value per
monitor.

    Monitor #:                1             2
    Monitor Path:             1             1
    Monitor Type:      WG_POWER  LAUNCH_PHASE
    Monitor Tilt:             1             1
    Monitor Mode:             0             0
     0.000000E+00  8.016629E-01  0.000000E+00
     1.000000E-01  8.017489E-01  4.039808E-02

Contents
--------
read_monitor
    Read a .mon file into a MonitorData
MonitorData
    The z-series, with get (columns by pathway and type) and at (all values at one z)
'''
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass
class MonitorData:
    ''' Monitor values of a BeamPROP run along z.

    Attributes
    ----------
    z : ndarray
        z positions, shape (n_z,), in um
    values : ndarray
        Monitor values, shape (n_z, n_monitors)
    number : list of int
        Monitor number of each column
    path : list of int
        Pathway of each monitor
    type : list of str
        Monitor type of each column, e.g. "WG_POWER", "LAUNCH_PHASE"
    tilt : list of int
        Monitor tilt flag of each column
    mode : list of int
        Monitor mode of each column
    '''
    z: np.ndarray            # shape (n_z,)
    values: np.ndarray       # shape (n_z, n_monitors)
    number: List[int]
    path: List[int]
    type: List[str]
    tilt: List[int]
    mode: List[int]

    @property
    def n_monitors(self) -> int:
        ''' Number of monitors.

        Returns
        -------
        n : int
            Number of value columns
        '''
        return len(self.number)

    def get(self, path: Optional[int] = None, type: Optional[str] = None) -> np.ndarray:
        ''' Value column(s) of the monitors with a given pathway and/or type.

        Parameters
        ----------
        path : int or None
            Pathway number (None: any)
        type : str or None
            Monitor type, e.g. "WG_POWER" (None: any)

        Returns
        -------
        values : ndarray
            Shape (n_z,) for a single match, (n_z, n_matches) otherwise

        Raises
        ------
        KeyError
            No monitor matches
        '''
        idx = [
            i for i in range(self.n_monitors)
            if (path is None or self.path[i] == path)
            and (type is None or self.type[i] == type)
        ]
        if not idx:
            raise KeyError(f"No monitor found with path={path}, type={type}")
        cols = self.values[:, idx]
        return cols[:, 0] if cols.shape[1] == 1 else cols

    def at(self, z: Optional[float] = None) -> np.ndarray:
        ''' All monitor values at one z position.

        Parameters
        ----------
        z : float or None
            z position, in um; the nearest sample is used (None: the last sample, the output plane)

        Returns
        -------
        values : ndarray
            One value per monitor, shape (n_monitors,)
        '''
        i = -1 if z is None else int(np.abs(self.z - z).argmin())
        return self.values[i]


def _header_values(line: str) -> List[str]:
    ''' Values of one header line of a .mon file.

    Example: 'Monitor Type:   WG_POWER  LAUNCH_PHASE' -> ['WG_POWER', 'LAUNCH_PHASE'].

    Parameters
    ----------
    line : str
        A header line

    Returns
    -------
    values : list of str
        The tokens after the colon
    '''
    return line.partition(":")[2].split()


def read_monitor(path: str) -> MonitorData:
    ''' Read a BeamPROP monitor (.mon) file.

    Parameters
    ----------
    path : str
        The .mon file

    Returns
    -------
    monitors : MonitorData
        z positions and the value of every monitor at each z (no rows: empty arrays)

    Raises
    ------
    ValueError
        A data row does not have z plus one value per monitor
    '''
    with open(path, "r") as f:
        lines = [ln.rstrip("\n") for ln in f if ln.strip()]

    number = [int(v) for v in _header_values(lines[0])]
    mon_path = [int(v) for v in _header_values(lines[1])]
    mon_type = _header_values(lines[2])
    tilt = [int(v) for v in _header_values(lines[3])]
    mode = [int(v) for v in _header_values(lines[4])]
    n_monitors = len(number)

    data_lines = lines[5:]
    if data_lines:
        data = np.loadtxt(data_lines, ndmin=2)
        if data.shape[1] != 1 + n_monitors:
            raise ValueError(
                f"{path}: rows have {data.shape[1]} values, expected "
                f"{1 + n_monitors} (z + {n_monitors} monitors)."
            )
    else:
        data = np.empty((0, 1 + n_monitors))

    return MonitorData(
        z=data[:, 0], values=data[:, 1:],
        number=number, path=mon_path, type=mon_type, tilt=tilt, mode=mode,
    )