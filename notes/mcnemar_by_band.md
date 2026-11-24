# Matched McNemar tests by range of K (24 Nov 2026, candidate table for the paper if space allows)

From `paper/assets/data/decisions.csv` (GEP at NREL ATB 2024 prices, extended reference): pairs share K and trial
(30 trials per K up to 100, the first five TPM trials from K = 200). Cells: trials where only the first method finds a
feasible plan : only the second; exact two-sided McNemar p; * p < 0.05. RTS-24 at 1%: no feasible plan exists.

| System | eps | TPM:SAA, K<=100 | TPM:SAA, K>=200 | TPM+:SAA+, K<=100 | TPM+:SAA+, K>=200 |
|---|---|---|---|---|---|
| GEP | 1% | 3:8 (0.23) | 5:3 (0.73) | 3:12 (0.04)* | 3:7 (0.34) |
| GEP | 5% | 43:2 (<1e-4)* | 5:0 (0.06) | 33:3 (<1e-4)* | 1:0 (1.00) |
| GEP | 10% | 28:1 (<1e-4)* | 1:0 (1.00) | 27:6 (0.0003)* | 1:0 (1.00) |
| Garver | 1% | 12:45 (<1e-4)* | 5:0 (0.06) | 9:44 (<1e-4)* | 2:0 (0.50) |
| Garver | 5% | 5:10 (0.30) | 5:0 (0.06) | 11:5 (0.21) | 2:0 (0.50) |
| Garver | 10% | 13:1 (0.002)* | 3:0 (0.25) | 7:0 (0.02)* | 3:0 (0.25) |
| RTS-24 | 1% | - | - | - | - |
| RTS-24 | 5% | 14:13 (1.00) | 8:1 (0.04)* | 17:22 (0.52) | 8:1 (0.04)* |
| RTS-24 | 10% | 9:0 (0.004)* | 10:1 (0.01)* | 9:9 (1.00) | 10:0 (0.002)* |

In the paper text (Section IV): GEP 5% K<=100 (43:2) and Garver 1% K<=100 (45:12 for SAA), plus the Garver reversal
at K = 500 and 1,000 (TPM alone 5 of 10, untested). If the table is added, generate it in
`experiments/paper_assets/build.py` from decisions.csv (not by hand).
