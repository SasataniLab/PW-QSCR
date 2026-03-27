"""Coupled mode theory (CMT) efficiency computation for PW-QSCR.
See: Sasatani, T., Sample, A.P. & Kawahara, Y. Room-scale magnetoquasistatic wireless power transfer using a cavity-based multimode resonator. Nat Electron 4, 689–697 (2021). https://doi.org/10.1038/s41928-021-00636-3
"""

import numpy as np

MU0 = 4 * np.pi * 1e-7  # vacuum permeability (H/m)


def cmt(
    w0: float,
    alpha: float,
    loopb: np.ndarray | float,
    Q_tx: float,
    Q_rx: float,
    N_rx: int,
    L_rx: float,
) -> np.ndarray | float:
    """CMT efficiency.

    Parameters
    ----------
    w0 : angular resonant frequency (rad/s).
    alpha : mode parameter (= 2 × W_m from COMSOL, acts as L_eff).
    loopb : μ₀ · H(r) · A_rx at each point (single-turn flux linkage).
    Q_tx : transmitter quality factor.
    Q_rx : receiver quality factor.
    N_rx : number of receiver turns.
    L_rx : total receiver inductance (H), for all N_rx turns.

    Returns
    -------
    GMAX : efficiency in [0, 1].
    """
    b = loopb * N_rx
    kappa = (np.sqrt(2) / 4) * (w0 * b / np.sqrt(L_rx * alpha))
    x = 4 * Q_tx * Q_rx * np.abs(kappa) ** 2 / w0**2
    return x / (1 + np.sqrt(1 + x)) ** 2


def compute_spatial_gmax(
    H_coupling: np.ndarray,
    w0: float,
    alpha: float,
    Q_tx: float,
    Q_rx: float,
    A_rx: float,
    L_rx: float,
    N_rx: int = 1,
    q_deg: float = 1.0,
) -> np.ndarray:
    """Compute GMAX at every spatial point.

    Parameters
    ----------
    H_coupling : field for coupling at each point (normH or |H·n̂|).
    w0 : angular resonant frequency (rad/s).
    alpha : 2 × magnetic_energy from geometry_sweep.csv.
    Q_tx : transmitter quality factor (from eigenvalue simulation).
    Q_rx : receiver quality factor.
    A_rx : receiver coil area (m²). For a square coil: side².
    L_rx : total receiver inductance (H).
    N_rx : receiver turns.
    q_deg : Q degradation factor for TX (0 < q_deg ≤ 1).
        Effective Q_tx = q_deg × Q_tx. Accounts for fabrication
        tolerances, material losses, surface roughness, etc.

    Returns
    -------
    gmax : array of GMAX at each point.
    """
    loopb = MU0 * H_coupling * A_rx
    return cmt(w0, alpha, loopb, q_deg * Q_tx, Q_rx, N_rx, L_rx)


