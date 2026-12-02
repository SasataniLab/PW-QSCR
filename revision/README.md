# Revised manuscript

Models, data, and code for the figures and tables of the revised manuscript and its Supplementary Information.
All statistics refer to the receiver-accessible volume: receiver centre at least 0.15 m from every surface
(|x|, |y| <= 2.3 m, |z| <= 1.0 m), sampled on a 0.1 m grid.

## Contents

| Path | Contents |
|---|---|
| `models/PW-QSCR_eigenmode.mph` | COMSOL Multiphysics 6.2 eigenmode model (source of `assets/geometry_sweep` and `assets/capacitor_sweep`) |
| `models/PW-QSCR_twoport_SH.mph`, `models/PW-QSCR_twoport_PI.mph` | Driven two-port models with the drive coil at port P_SH or P_PI; receiver position `rx_x`, `rx_y`, `rx_z` (saved without solutions and meshes) |
| `assets/touchstone/revision/` | Two-port results added in the revision: trajectory points around the mode crossover and the 35 three-dimensional positions of the validation set |
| `revision/source_data/` | Data shown in each figure and table (below) |
| `revision/*.py` | Analysis and figure scripts (below) |

## Reproducing the results

```bash
pip install -e . pymupdf
python revision/build_cache.py cache                      # once: geometry-sweep field as .npy
python revision/mode_matching.py cache revision/source_data/geometry_sweep_modes.json
python revision/supplementary_statistics.py
python revision/twoport_efficiency.py
python revision/figures.py cache                          # requires pdflatex (TeX Live)
```

| Figure / table | Data | Script |
|---|---|---|
| Table 1, Figs. 2c, 2d, 4, 5 | `geometry_sweep_modes.json`, public field data | `mode_matching.py` |
| Fig. 2b | `capacitance_sweep.json` | eigenmode model, capacitance of the slots varied |
| Fig. 6a, 6b | `twoport_trajectories.json` | `twoport_efficiency.py` |
| Fig. 6c, Supplementary Fig. S4, Table S3 | `twoport_3d.json` | `twoport_efficiency.py` |
| Supplementary Figs. S1, S2 | `orientation_and_load.json`, `representative_field.npy`, `representative_modes.json` | `supplementary_statistics.py` |
| Supplementary Fig. S3, Table S2 | `capacitor_bank.json` | `supplementary_statistics.py` |
| Supplementary Fig. S5, Table S1 | `perturbations.json` | eigenmode model with the perturbations described in Methods |
| Supplementary Fig. S6 | `exposure.json` | eigenmode model with the phantom described in Methods |

`figures.py` draws all figures from these files (panel a of Fig. 2, a drawing of the structure, is not generated).

## Notes

- The eigenvalue table and the field export of the geometry sweep list the five eigenmodes of a geometry in
  different orders for part of the sweep. `mode_matching.py` matches them by mode type (see its docstring) rather
  than by index. `notebooks/geometry_sweep.ipynb` reproduces the figures of the original submission.
- `representative_field.npy` holds the field of the representative geometry (p_ctr = p_cor = 0.6, 11 nF) with its
  components: columns x, y, z, then for the SH and the PI mode |H| and the real and imaginary parts of Hx, Hy, Hz.
- Two-port efficiencies are the maximum achievable efficiency (efficiency-maximizing load), maximized over
  frequency with a parabolic refinement; the values recomputed from the Touchstone files agree with the stored
  values within 0.03 points.
