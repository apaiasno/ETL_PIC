''' Reading the symbol table of an RSoft .ind file.

The symbol table is the list of name = value lines at the top of an .ind file, before the first object block
(material, segment, pathway, ...). Values are returned as written, as strings: an expression such as
"Circuit_xmax+Padding" is not evaluated.

Contents
--------
read_all_symbols
    Every symbol, {name: value}
read_symbol
    One symbol, optionally converted (e.g. to float)
export_symbols
    The symbol table as a JSON file (run_sim writes one per run)
'''
import json
import re

_ASSIGN = re.compile(r"\s*([A-Za-z_]\w*)\s*=\s*(.+)")
# First line of an object block, e.g. 'material 1', 'segment 1', 'pathway 1'.
_BLOCK_START = re.compile(r"\s*[A-Za-z_]\w*\s+\d+\s*$")


def read_all_symbols(ind_file, header_only=True):
    ''' Symbol table of an .ind file.

    With header_only=True parsing stops at the first object block (the first 'material 1', 'segment 1', ... line);
    everything before it is the symbol table and the global settings. Without it, property lines inside blocks (extended,
    pathway, kappa_xx, E, alpha, nu, ...) are returned as if they were symbols and can shadow real ones. Text after # is
    ignored.

    Parameters
    ----------
    ind_file : str or Path
        The .ind file
    header_only : bool
        Stop at the first object block

    Returns
    -------
    symbols : dict
        {name: value as written (str)}
    '''
    symbols = {}
    with open(ind_file) as f:
        for line in f:
            line = line.split("#")[0]
            if header_only and _BLOCK_START.match(line):
                break
            m = _ASSIGN.match(line)
            if m:
                symbols[m.group(1)] = m.group(2).strip()
    return symbols


def read_symbol(ind_file, symbol_name, cast=None):
    ''' One symbol of an .ind file.

    Example: Length = read_symbol(ind, "Length", cast=float).

    Parameters
    ----------
    ind_file : str or Path
        The .ind file
    symbol_name : str
        Symbol name
    cast : callable or None
        Conversion applied to the value (None: the string as written)

    Returns
    -------
    value : str or any
        The value, or cast(value)

    Raises
    ------
    KeyError
        No symbol of that name
    '''
    value = read_all_symbols(ind_file)[symbol_name]
    return cast(value) if cast else value


def export_symbols(ind_file, out_file):
    ''' Write the symbol table of an .ind file to a JSON file.

    run_sim writes one per run (<prefix>.json), as a record of the settings of that run.

    Parameters
    ----------
    ind_file : str or Path
        The .ind file
    out_file : str or Path
        JSON file to write

    Returns
    -------
    symbols : dict
        {name: value as written (str)}
    '''
    symbols = read_all_symbols(ind_file)
    with open(out_file, "w") as f:
        json.dump(symbols, f, indent=2)
    return symbols