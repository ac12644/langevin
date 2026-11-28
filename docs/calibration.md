# Gate calibration (protein runs)

Data: every valid finished run in `workspace/` plus reference runs in `workspace/calibration/` (made by the same
prepare, build, run and gate code), 24 runs in total, on 5 proteins (Trp-cage 1L2Y, villin 1VII, GB1 1PGA,
ubiquitin 1UBQ, lysozyme 1LYZ), 36-129 residues, 300-400 K, 50-470 ps production. Reproduce with
`pixi run python checks/calibrate.py`.

| Statistic | 5th-95th percentile | Range | Threshold | Valid runs failing / warning |
|---|---|---|---|---|
| NVT temperature - target (K) | -2.2 to 1.7 | -2.7 to 2.7 | pass <= 5, warn <= 10 | 0 / 0 |
| NPT density - rho0(T) (g/mL) | -0.008 to 0.000 | -0.008 to 0.003 | pass within ±0.03 (was ±0.06) | 0 |
| Temperature fluctuation / canonical | 0.86 to 1.07 | 0.74 to 1.10 | pass 0.7-1.3 | 0 / 0 |
| Production temperature - target (K) | -0.4 to 1.1 | -1.2 to 1.2 | pass <= 3, warn <= 6 | 0 / 0 |
| Potential drift (z) | 0.05 to 1.33 | 0.01 to 2.04 | pass < 2, warn < 4 | 0 / 1 |

Sensitivity (fault injection, `faults.py`): thermostat at 330 K, a 4 fs step without mass repartitioning, a barostat
that never moves, and electrostatics switched off were all withheld. Electrostatics off gave a density of
0.54 g/mL, far outside any band.

Limits: five small globular proteins in TIP3P with 0.15 M NaCl. Large proteins, multimers, other water models or
high salt shift rho0 and must be added before the density band is trusted for them. Interface (surfactant)
thresholds are still (E).
