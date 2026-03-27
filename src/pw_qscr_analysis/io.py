"""Data loading utilities for COMSOL export files."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets"


def load_geometry_sweep(path: Path | str | None = None) -> pd.DataFrame:
    """Load the geometry_sweep.csv exported from COMSOL.

    Returns a DataFrame with columns:
        p_ctr, p_cor, eigenvalue, frequency, quality_factor,
        magnetic_energy, electric_energy, lambda_idx
    Each (p_ctr, p_cor) group has 5 eigenmodes (lambda 1-5).

    COMSOL parameter names: p_ctr (center aperture proportion) and p_cor (corner aperture proportion).
    """
    if path is None:
        path = ASSETS_DIR / "geometry_sweep" / "eigenvalues.csv"
    path = Path(path)

    df = pd.read_csv(
        path,
        comment="%",
        header=None,
        names=["p_ctr", "p_cor", "eigenvalue", "frequency", "quality_factor",
               "magnetic_energy", "electric_energy"],
    )
    df["p_ctr"] = df["p_ctr"].round(10)
    df["p_cor"] = df["p_cor"].round(10)
    df["lambda_idx"] = df.groupby(["p_ctr", "p_cor"]).cumcount() + 1
    return df


def load_capacitor_sweep(path: Path | str | None = None) -> pd.DataFrame:
    """Load capacitor_sweep.csv exported from COMSOL.

    Returns a DataFrame with columns:
        c1, eigenvalue, frequency, quality_factor
    Each c1 value has 5 eigenmodes (lambda 1-5).
    """
    if path is None:
        path = ASSETS_DIR / "capacitor_sweep" / "eigenvalues.csv"
    path = Path(path)

    df = pd.read_csv(
        path,
        comment="%",
        header=None,
        names=["c1", "eigenvalue", "frequency", "quality_factor"],
    )
    df["c1"] = df["c1"].round(14)
    df["lambda_idx"] = df.groupby("c1").cumcount() + 1
    return df


def _parse_hfield_header_capsweep(header_line: str) -> list[dict]:
    """Parse H-field header for capacitor sweep (normH only, param is c1)."""
    pattern = re.compile(
        r"emw\.normH \(A/m\) @ lambda=(\d+),\s*c1=([\d.Ee\-+]+)"
    )
    cols = []
    for m in pattern.finditer(header_line):
        cols.append({
            "field": "normH",
            "lambda_idx": int(m.group(1)),
            "c1": float(m.group(2)),
        })
    return cols


def load_hfield_normH_capsweep(
    path: Path | str | None = None,
    keys: list[tuple[float, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Load normH columns from the capacitor sweep H-field CSV.

    Parameters
    ----------
    path : path to PW_QSCR_H-field_capacitor_sweep.csv
    keys : optional list of (c1, lambda_idx) tuples to load.

    Returns
    -------
    x, y, z : 1-D arrays of spatial coordinates
    normH_dict : dict mapping (c1, lambda_idx) -> 1-D array of normH values
    """
    if path is None:
        path = ASSETS_DIR / "capacitor_sweep" / "hfield.csv"
    path = Path(path)

    header_lines = []
    with open(path) as f:
        for line in f:
            if line.startswith("%"):
                header_lines.append(line.strip())
            else:
                break

    col_meta = _parse_hfield_header_capsweep(header_lines[-1])
    keys_set = set(keys) if keys is not None else None

    normH_indices: dict[tuple[float, int], int] = {}
    for i, cm in enumerate(col_meta):
        key = (round(cm["c1"], 14), cm["lambda_idx"])
        if keys_set is None or key in keys_set:
            normH_indices[key] = 3 + i

    usecols = [0, 1, 2] + sorted(normH_indices.values())
    col_idx_to_key = {v: k for k, v in normH_indices.items()}
    n_header = len(header_lines)

    data = np.loadtxt(path, delimiter=",", skiprows=n_header, usecols=usecols)

    x, y, z = data[:, 0], data[:, 1], data[:, 2]
    normH_dict = {}
    for load_idx, orig_idx in enumerate(sorted(normH_indices.values())):
        normH_dict[col_idx_to_key[orig_idx]] = data[:, 3 + load_idx]

    return x, y, z, normH_dict


def _parse_hfield_header(header_line: str) -> list[dict]:
    """Parse the COMSOL H-field header line to extract column metadata.

    The header has columns like:
        % x, y, z, emw.normH (A/m) @ lambda=1, p_ctr=0.3, p_cor=0.3, ...
    """
    pattern = re.compile(
        r"emw\.normH \(A/m\) @ lambda=(\d+),\s*p_ctr=([\d.]+),\s*p_cor=([\d.]+)"
    )
    matches = list(pattern.finditer(header_line))
    cols = []
    for m in matches:
        cols.append({
            "field": "normH",
            "lambda_idx": int(m.group(1)),
            "p_ctr": float(m.group(2)),
            "p_cor": float(m.group(3)),
        })
    return cols


def load_hfield_normH(
    path: Path | str | None = None,
    configs: list[tuple[float, float]] | None = None,
    keys: list[tuple[float, float, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Load only normH columns from the H-field CSV (memory-efficient).

    Parameters
    ----------
    path : path to H-field CSV.
    configs : optional list of (p_ctr, p_cor) tuples to load. If None, loads all.
    keys : optional list of (p_ctr, p_cor, lambda_idx) tuples for precise selection.

    Returns
    -------
    x, y, z : 1-D arrays of spatial coordinates
    normH_dict : dict mapping (p_ctr, p_cor, lambda_idx) -> 1-D array of normH values
    """
    if path is None:
        path = ASSETS_DIR / "geometry_sweep" / "hfield.csv"
    path = Path(path)

    header_lines = []
    with open(path) as f:
        for line in f:
            if line.startswith("%"):
                header_lines.append(line.strip())
            else:
                break

    col_meta = _parse_hfield_header(header_lines[-1])

    keys_set = set(keys) if keys is not None else None
    configs_set = set(configs) if configs is not None else None

    normH_indices: dict[tuple[float, float, int], int] = {}
    for i, cm in enumerate(col_meta):
        key = (cm["p_ctr"], cm["p_cor"], cm["lambda_idx"])
        if keys_set is not None:
            if key in keys_set:
                normH_indices[key] = 3 + i
        elif configs_set is not None:
            if (cm["p_ctr"], cm["p_cor"]) in configs_set:
                normH_indices[key] = 3 + i
        else:
            normH_indices[key] = 3 + i

    # Build list of columns to load: x, y, z + selected normH columns
    usecols = [0, 1, 2] + sorted(normH_indices.values())
    col_idx_to_key = {v: k for k, v in normH_indices.items()}

    n_header = len(header_lines)

    # Load selected columns using numpy for speed
    data = np.loadtxt(
        path,
        delimiter=",",
        skiprows=n_header,
        usecols=usecols,
    )

    x = data[:, 0]
    y = data[:, 1]
    z = data[:, 2]

    # Map loaded column positions back to keys
    normH_dict = {}
    for load_idx, orig_idx in enumerate(sorted(normH_indices.values())):
        key = col_idx_to_key[orig_idx]
        normH_dict[key] = data[:, 3 + load_idx]

    return x, y, z, normH_dict


