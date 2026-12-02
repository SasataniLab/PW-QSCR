"""Maximum achievable efficiency of the two-port full-wave simulations (Fig. 6 and Supplementary Fig. S4 of the revised
manuscript) from the Touchstone files in assets/touchstone/.

For each frequency, the two-port impedance matrix gives the maximum achievable efficiency (efficiency-maximizing load)
  chi = |z21|^2 / (R11 R22 - Re(z21)^2),   eta = chi / (1 + sqrt(1 + chi))^2;
the maximum over frequency is refined with a parabola through the largest value and its two neighbours.
Compares the results with source_data/twoport_trajectories.json and source_data/twoport_3d.json.
Usage: python twoport_efficiency.py
"""
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TS = HERE.parent / "assets" / "touchstone"


def read_s2p(path):
    rows, z0 = [], 50.0
    for line in Path(path).read_text().splitlines():
        if line.startswith("#"):
            m = re.search(r"R\s+([\d.]+)", line)
            z0 = float(m.group(1)) if m else 50.0
        elif line.strip() and not line.startswith("!"):
            rows.append([float(v) for v in line.split()])
    a = np.array(rows)
    s = [a[:, 1 + 2 * i] * np.exp(1j * np.deg2rad(a[:, 2 + 2 * i])) for i in range(4)]  # S11, S21, S12, S22 (MA format)
    S = np.stack([np.stack([s[0], s[2]], -1), np.stack([s[1], s[3]], -1)], -2)
    eye = np.eye(2)
    return a[:, 0], z0 * np.einsum("nij,njk->nik", eye + S, np.linalg.inv(eye - S))


def max_efficiency(path):
    f, Z = read_s2p(path)
    r11, r22 = Z[:, 0, 0].real, Z[:, 1, 1].real
    z21 = 0.5 * (Z[:, 1, 0] + Z[:, 0, 1])
    chi = np.abs(z21) ** 2 / (r11 * r22 - z21.real**2)
    e = chi / (1 + np.sqrt(1 + chi)) ** 2
    i = int(np.argmax(e))
    peak = float(e[i])
    if 0 < i < len(e) - 1:
        a, b, c = e[i - 1], e[i], e[i + 1]
        den = a - 2 * b + c
        if den < 0:
            peak = float(b - (a - c) ** 2 / (8 * den))
    return 100 * peak


worst = 0.0
for r in json.loads((HERE / "source_data" / "twoport_trajectories.json").read_text()):
    v = max_efficiency(TS / r["touchstone"])
    worst = max(worst, abs(v - r["two_port_max_efficiency"]))
print(f"trajectories: largest difference from the stored values {worst:.3f} points")
worst, n = 0.0, 0
for r in json.loads((HERE / "source_data" / "twoport_3d.json").read_text()):
    for m in ("SH", "PI"):
        if "touchstone" in r[m]:
            v = max_efficiency(TS / r[m]["touchstone"])
            worst = max(worst, abs(v - r[m]["two_port"]))
            n += 1
print(f"three-dimensional positions: {n} runs, largest difference from the stored values {worst:.3f} points")
