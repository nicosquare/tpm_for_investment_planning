# Tractable Probabilistic Models for Investment Planning

Code and results for the paper *Tractable Probabilistic Models for Investment Planning*
([arXiv:2511.13888](https://arxiv.org/abs/2511.13888)). A tractable probabilistic model (TPM) of the inadequacy event
is fitted on simulated operation and embedded in a chance-constrained investment MILP. It is compared with
sample average approximation (SAA) on three test systems:

| System | Paper | Code |
| --- | --- | --- |
| GEP: solar-storage generation expansion | GEP | `case_a`, `experiments/case_a/` |
| Garver 6-bus transmission expansion, DC and AC | Garver | `case_b`, `experiments/garver/`, `experiments/garver_ac/` |
| IEEE RTS-24 transmission expansion, DC and AC | RTS-24 | `case_b.rts24`, `experiments/rts24/` |

The four methods are TPM, TPM+ (TPM with a validated reliability margin), SAA, and SAA+ (conservative SAA). The models
are built on [Open Energy Lab](https://github.com/nicosquare/open-energy-lab), which is pinned as the `oel` submodule
and provides the `sp-tpm` package.

This branch holds what the paper needs. The full development history is on
`archive/development-unmaintained`, which also has the design notes, probes and ablations. That branch is unmaintained.

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/nicosquare/tpm_for_investment_planning.git
cd tpm_for_investment_planning
git submodule update --init oel        # not recursive: OEL's own submodules are not needed
uv sync --all-groups
uv run pytest
```

Without a Gurobi license or Ipopt, `pytest` passes and skips the tests whose inputs are not downloaded yet.

### What needs what

| Step | Gurobi license | Ipopt | GPU |
| --- | --- | --- | --- |
| Rebuilding the tables and figures (`build.py`) | no | no | no |
| Inputs, simulation pools, DC references | no | no | no |
| TPM fits | no | no | recommended (at K = 1,000, a median of 21 s, 51 s and 8 min per fit on one GPU for GEP, Garver and RTS-24) |
| MILPs: `solve.py`, `encoding_protocol.py`, `beyond_budget.py` | **full license** | no | no |
| AC labels and AC references (`garver_ac/`, `rts24/ac/`) | no | **yes** | no |
| Selection, scoring, margin, `results.py`, `scaling.py` | no | no | no |

**Gurobi.** The `gurobi` group installs `gurobipy` 13.0.2, which we used. Without a license file, `gurobipy` runs under
its bundled size-limited license. That is enough for the tests, but every MILP of the paper stops with
`GurobiError: Model too large for size-limited license`. Academic licenses are free
([gurobi.com/academia](https://www.gurobi.com/academia/academic-program-and-licenses/)) and must cover version 13:

- a named-user license: run `grbgetkey <key>` (from a Gurobi install, on the university network), which writes
  `~/gurobi.lic`;
- or an academic Web License Service (WLS) license: download `gurobi.lic` from the Gurobi portal and save it as
  `~/gurobi.lic`. It works on any machine, including clusters.

For a license file elsewhere, set `GRB_LICENSE_FILE=/path/to/gurobi.lic`. To see which license Gurobi finds (the
bundled one says "Restricted license"):

```bash
uv run python -c "import gurobipy; gurobipy.Model().optimize()"
```

**Ipopt.** The AC experiments solve an AC OPF in Pyomo (`acopf` group) with an Ipopt binary; we used Ipopt 3.14.19
from conda-forge (`conda create -n ipopt -c conda-forge ipopt=3.14.19`). The binary is found through the `IPOPT`
environment variable, then `ipopt` on `PATH`, then `~/miniconda3/envs/ipopt/bin/ipopt`. Without it, Pyomo stops with
`Failed to set executable for solver ipopt`.

**GPU.** The fits use CUDA when PyTorch finds a GPU and fall back to CPU otherwise. We used PyTorch 2.14.1 with CUDA 13.0
on NVIDIA RTX A6000 cards.

## Reproducing the tables and figures (no solver, under a minute)

`results/data/` holds the aggregated results behind every generated table and figure, taken from the paper's runs.
To build the assets from it:

```bash
uv run python experiments/paper_assets/build.py      # -> results/assets/*.tex (pgfplots / tabular)
```

| Paper | Asset | Aggregate in `results/data/` |
| --- | --- | --- |
| Fig. 3 (GEP plans' inadequacy probability) | `fig_gep_grid.tex` | `gep_reference_summary.csv` |
| Table II (trial outcomes by K and ε) | `tab_combined_main_preview.tex` | `decision_summary.csv`, `decision_pooled.csv`, `decisions.csv` |
| Table III (matched comparison of feasible-plan counts) | `tab_mcnemar.tex` | `decisions.csv` |
| Fig. 4 (Garver plans under DC and AC) | `fig_garver_frontier.tex` | `garver_ac_plans.csv` |
| Fig. 5 (Garver-AC outcomes over ε) | `fig_garver_ac_outcomes.tex` | `garver_ac_decisions.csv` |
| Table IV (AC-feasible plans) | `tab_ac_scored.tex` | `garver_ac_pooled.csv`, `rts_ac_pooled.csv` |
| Table V (MILP encodings) | `tab_encoding.tex` | `encoding.csv` |
| Fig. 6 (error of the learned probabilities) | `fig_error.tex` | `model_error.csv` |
| Table VI (computational effort) | `tab_effort.tex` | `effort.csv`, `scaling.csv`, `*_simulation_timing.json` |
| Fig. 7 (optimization time and MILP size against K) | `fig_scaling.tex` | `scaling.csv` |

To aggregate again from a full run's outputs in `data/`, run `experiments/paper_assets/scaling.py`, then
`experiments/paper_assets/results.py`, then `build.py`. These steps reproduce the files in `results/data/` byte for byte.

## Reproducing the experiments

Every experiment is simulated. The inputs are public weather and load data, and every output goes to the git-ignored
`data/`. Run each command from the repository root as `uv run --all-groups python ...`. Each stage skips work whose
output already exists, so a stopped stage can be run again.

### 1. Inputs

| Input | Where it goes | How |
| --- | --- | --- |
| Abu Dhabi PVGIS typical meteorological year (GEP) | `data/weather/abu_dhabi_pvgis_tmy.json` | copy `inputs/abu_dhabi_pvgis_tmy.json`, then `uv run case-a weather` |
| Pecan Street Mueller household load (GEP) | `data/external/pecan-muller/MullerLoadData.mat` | download `MullerLoadData.mat` from [doi:10.17632/5vvffh53r5.2](https://doi.org/10.17632/5vvffh53r5.2) in a browser, then `uv run case-a demand` |
| Husum hourly weather 2005-2023, PVGIS ERA5 (Garver, RTS-24) | `data/weather/husum_pvgis_hourly_2005_2023.json` | [PVGIS seriescalc](https://re.jrc.ec.europa.eu/api/v5_3/seriescalc?lat=54.4858&lon=9.0524&startyear=2005&endyear=2023&usehorizon=1&outputformat=json) |
| German zonal load, OPSD time series 2020-10-06 (Garver, RTS-24) | `data/external/opsd/time_series_60min_singleindex.csv` | [Open Power System Data](https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv) |

```bash
mkdir -p data/weather data/external/pecan-muller data/external/opsd
cp inputs/abu_dhabi_pvgis_tmy.json data/weather/
curl -o data/weather/husum_pvgis_hourly_2005_2023.json \
  "https://re.jrc.ec.europa.eu/api/v5_3/seriescalc?lat=54.4858&lon=9.0524&startyear=2005&endyear=2023&usehorizon=1&outputformat=json"
curl -o data/external/opsd/time_series_60min_singleindex.csv \
  https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv
# MullerLoadData.mat: browser download from the Mendeley dataset above
uv run case-a weather && uv run case-a demand
sha256sum data/weather/*.json data/external/*/*      # compare with the list below
```

The Abu Dhabi typical year ships with the repository because PVGIS has since changed how it picks the typical months:
fetching it again today returns a different year. With the shipped file, `case-a weather` and `case-a demand` reproduce
the paper's weather and demand models exactly. SHA-256 of the files we used:

```
5aa4cff338fe6490ee67fc3ffdd6e4545bf439bc0f0943866b7c9d486856f81d  abu_dhabi_pvgis_tmy.json
2a125c8e69e3b037ee54b6a71ffa480323c50e18e482c7fda193ece56a895d46  husum_pvgis_hourly_2005_2023.json
6a7f2bc571314cbf9c321cc03437691cd4be95c3a6f075e60ff99e8035c704c8  time_series_60min_singleindex.csv
533ed4c6cfe3bd907b5ea2ef479fb717c280646b92b9bef2ffa2c2b52c3fa64b  MullerLoadData.mat
```

The RTS-24 network is PYPOWER's `case24_ieee_rts`, and the Garver network is in `case_b.garver`.

### 2. Simulation, reference and fits, per system

Each pipeline's docstring describes its stages (`--help` prints it). Run the stages in order:

```bash
python experiments/case_a/pipeline.py  pools | truth | fits
python experiments/garver/pipeline.py  pools | truth | fits
python experiments/rts24/pipeline.py   pools | truth | fits                  # loss weight w = 10, as in the paper
python experiments/garver_ac/pipeline.py labels | fits | link               # after the Garver fits
python experiments/rts24/ac/labels.py SHARD N WORKERS                       # AC labels, then:
python experiments/rts24/pipeline.py   ac-fits
```

- **Pools** are simulated operation: every candidate plan on every training, validation and reference day.
- **Truth** is a large-sample reference risk per plan, with Wilson intervals.
- **Fits** train the TPM (C = 128 components, 6-hour blocks) for K = 10 to 1,000 in-sample scenarios. There are
  30 trials per K, and each fit uses one GPU.

### 3. Solve every MILP under one protocol

```bash
python experiments/solve/solve.py work 0-7     # one worker on 8 cores; start as many as the machines allow
python experiments/solve/solve.py status
```

The queue holds every TPM MILP: each fit at each ε, plus the reliability margin's stricter levels. It also holds
every SAA solve that plain and conservative SAA need, about 12,500 solves in all. Each runs with Gurobi, a
3,600 s limit and 8 threads, one thread per physical core; the paper used AMD EPYC 7742 nodes. Workers on any
number of machines share the queue through lock files. Only workers started with `big` take the RTS-24 SAA trials with
K ≥ 200, which need 14+ GB of memory each.

The simulations, references and fits are seeded: a refit on the same pools returns the paper's fit byte for byte
(checked on a GPU). A MILP solved to optimality within the hour reaches the same optimal cost on any machine. Where a
solve stops at the one-hour limit, the incumbent depends on the machine's speed, so the time-limited cells of Table II and Table VI are
tied to the hardware above.

### 4. Selection and scoring

```bash
python experiments/case_a/pipeline.py  csaa-select | evaluate
python experiments/garver/pipeline.py  csaa-select | evaluate
python experiments/rts24/pipeline.py   score
python experiments/garver_ac/pipeline.py truth | score
python experiments/rts24/ac/truth.py N SHARD SHARDS WORKERS && python experiments/rts24/pipeline.py ac-score
python experiments/margin/margin.py score a | score b | score rts24-864 | score b-ac | score rts24-ac
python experiments/margin/margin.py score-ac b | score-ac rts24-864
```

Every decision is scored against the reference with the paper's three-way verdict: the Wilson 95% interval of the
reference risk lies below ε, above ε, or contains it. For the AC references, `experiments/rts24/ac/reference_extensions.py`
lists the plans whose verdict needs more reference days.

### 5. Encodings and effort

| Result | Command |
| --- | --- |
| Table V sizes and solve times (Garver, K = 1,000) | `taskset -c 0-7 python experiments/garver/encoding_protocol.py` |
| Encoding error and the PWL over-estimate bound (Section III-C) | `python experiments/encoding/remeasure.py run`, then `summary` |
| Simulation rates (Table VI) | `experiments/time_dc_simulation.py`, `experiments/rts24/time_simulation.py`, `experiments/time_ac_labels.py` |
| SAA with a 24-hour limit (Table VI note) | `experiments/solve/beyond_budget.py list`, then `run INDEX CPUS` |

The `.sbatch` files are the SLURM jobs we used. Adjust their partition and paths to your cluster.

### Notebooks

`notebooks/` holds executed analyses of the outputs in `data/`, one per topic. They are committed with their outputs,
so they can be read without the data. To execute them again:

```bash
cd notebooks && uv run --all-groups jupyter nbconvert --to notebook --execute --inplace *.ipynb
```

## Layout

```
src/tpm_for_investment_planning/   models, simulation, MILPs (case_a: GEP; case_b: Garver, RTS-24, AC OPF; encoding)
experiments/                        one folder per system, plus solve/, margin/, encoding/, paper_assets/
results/data/                       aggregated results behind the paper's tables and figures
notebooks/                          executed analyses
tests/                              uv run pytest
oel/                                Open Energy Lab (submodule)
```

## License

See `LICENSE`.
