# Archive: exploratory scripts

Kept for the record; not part of any reported result. Paths inside them point to where they ran (`data/...`), and
some import modules or options that have since changed, so they may not run as they are. Outcomes are recorded in
`notes/runs.md` and the notes cited.

| Script | What it explored | Outcome |
|---|---|---|
| `case_a/hourly_run.py`, `hourly_score.py` | Case A TPM with hourly uncertainty columns (C 256-1,024, variants) | hourly error stays far above 6-hour blocks; resolution study in `experiments/case_a/resolution.py` (notes/case_a_instance.md, "6-hour blocks") |
| `case_a/hourly_run_recipe.py` | training-recipe sweep (C, learning rate, width floors) over resolutions | at most 0.002 change in risk error |
| `case_a/hourly_run_s1.py`, `hourly_run_s1b.py` | LearnSPN structures (shallow; size-matched to C = 256) | no better than the flat mixture |
| `case_a/hourly_run_s2.py`, `hourly_run_s3.py` | two- and three-level mixtures over correlation groups | no better than the flat mixture |
| `case_a/pruning.py` | pruning components of the C = 512 / 1,024 fits | `data/experiments/pruning/pruning.csv`; not pursued |
| `garver/calibrate.py`, `calibrate_real_load.py`, `retune_firm.py`, `retune_rule.py` | Garver instance calibration: bus-6 firm/wind split, real-load model, the agreed retuning rule | fixed the instance (300 MW firm, 400 MW wind; notes/case_b_instance.md) |
| `garver/saa_scaling.py` | first SAA size and solve-time probe | notes/case_b_instance.md; superseded by the campaign |
| `garver/tpm_explore.py`, `tpm_explore6h.py` | Garver TPM variants (C, selection, bus-6 feature, block resolution) | 6-hour system blocks, C = 128, MAE selection adopted |
| `garver/g2_pools.py`, `g2_probe.py`, `g2_nocut.py`, `g2_screen_d8.py` | G2: Garver with a non-enumerable candidate set | larger candidate sets only add distractors (the D = 8 optimum is G1's); deprioritized for RTS-24 (notes/case_b_g2_design.md) |
| `garver_ac/alpha_scan.py`, `retry_probe.py`, `retry_agree.py` | AC model: capacitor size and PIPS retry settings | `acopf.SHUNT_FRACTION` and `acopf.RETRIES` |
| `garver_ac/label_train.py`, `tpm_ac.py` | first TPM-AC with 8 sampled plans per day | superseded by the full-coverage G1-AC campaign |
| `garver_ac/tiebreak_score.py` | G1-AC decisions with and without the tie-break | the tie-break became canonical (consolidation note, section 5) |
| `rts24/first_fits.py` | first RTS-24 TPM fits against the validation pool | superseded by the campaign |
| `rts24/probe.py` | RTS-24 budget probe: C 128 / 512, 1,000 / 2,000 days, longer schedule | C = 128 kept; validation pool extended to 2,000 days |
