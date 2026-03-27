"""Heuristic eigenmode filtering and SH/PI classification."""

import numpy as np
import pandas as pd


def _default_key_fn(row: pd.Series) -> tuple:
    """Default key function for geometry sweep: (p_ctr, p_cor, lambda_idx)."""
    return (row["p_ctr"], row["p_cor"], int(row["lambda_idx"]))


def filter_and_classify(
    group: pd.DataFrame,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    normH_dict: dict,
    center_radius: float = 0.5,
    edge_inner: float = 1.5,
    edge_outer: float = 2.5,
    sh_threshold: float = 1.5,
    pi_threshold: float = 0.5,
    key_fn: callable = _default_key_fn,
) -> pd.DataFrame:
    """From 5 eigenmodes, identify the SH and PI modes using H-field distribution.

    Uses the spatial H-field pattern on the z=0 plane to classify all 5 modes.

    SH mode: center/edge ratio > sh_threshold (field concentrated at center).
    PI mode: center/edge ratio < pi_threshold (field concentrated at edges).

    From the modes matching each pattern, the one with the lowest frequency is
    selected (to avoid picking the highest-frequency mode).

    Parameters
    ----------
    group : DataFrame with 5 eigenmodes for one config.
    x, y, z : spatial coordinate arrays.
    normH_dict : maps key_fn(row) -> normH array.
    center_radius : radius for "center" region.
    edge_inner, edge_outer : annulus for "edge" region.
    sh_threshold : minimum center/edge ratio to be considered SH-like.
    pi_threshold : maximum center/edge ratio to be considered PI-like.
    key_fn : function(row) -> dict key for normH_dict lookup.
        Default uses (p_ctr, p_cor, lambda_idx). For capacitor sweep use
        lambda row: (row["c1"], int(row["lambda_idx"])).

    Returns
    -------
    DataFrame with 2 rows (SH and PI) and 'mode_type' column.
    """
    g = group.sort_values("frequency").reset_index(drop=True)
    assert len(g) == 5, f"Expected 5 eigenmodes, got {len(g)}"

    z0 = np.abs(z) < 0.05
    r_xy = np.sqrt(x**2 + y**2)
    center_mask = z0 & (r_xy <= center_radius)
    edge_mask = z0 & (r_xy >= edge_inner) & (r_xy <= edge_outer)

    # Compute center/edge ratio for all 5 modes
    ratios = []
    for _, row in g.iterrows():
        key = key_fn(row)
        normH = normH_dict[key]
        c = normH[center_mask].mean()
        e = normH[edge_mask].mean()
        ratios.append(c / (e + 1e-30))

    ratios = np.array(ratios)

    # Find SH: highest center/edge ratio, must exceed threshold
    sh_candidates = np.where(ratios > sh_threshold)[0]
    if len(sh_candidates) > 0:
        sh_idx = sh_candidates[0]
    else:
        sh_idx = int(np.argmax(ratios))

    # Find PI: lowest center/edge ratio, must be below threshold, different from SH
    pi_candidates = np.where((ratios < pi_threshold) & (np.arange(5) != sh_idx))[0]
    if len(pi_candidates) > 0:
        pi_idx = pi_candidates[0]
    else:
        remaining = np.arange(5) != sh_idx
        pi_idx = int(np.where(remaining)[0][np.argmin(ratios[remaining])])

    result = g.iloc[[sh_idx, pi_idx]].copy()
    result["mode_type"] = ["SH", "PI"]
    return result.reset_index(drop=True)
