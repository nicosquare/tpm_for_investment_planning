# tpm_for_investment_planning

Experiments for the IEEE TPWRS revision of "Tractable Probabilistic Models for
Investment Planning" (arXiv 2511.13888), built on
[Open Energy Lab](https://github.com/nicosquare/open-energy-lab) and its
`sp-tpm` package. The working plan is in `notes/plan.md`.

## Setup

```bash
git clone --recurse-submodules <this repo>
# or, in an existing clone: git submodule update --init
uv sync
uv run pytest
```

OEL is pinned as the `oel` submodule; `open-energy-lab` and
`sp-tpm` are installed from it in editable mode. Optional groups: `gurobi`
(`uv sync --group gurobi`, needs a license) and `notebook`.

## Case A pipeline

Each stage is a separate command; outputs go to the git-ignored `data/`.

```bash
uv run case-a weather          # PVGIS TMY (network, once) -> monthly weather model
uv run case-a demand           # demand model from the cached TMY
uv run case-a study 20000 data/studies/reference --seed 1001
uv run case-a reference data/studies/reference --output data/studies/reference_summary.csv
uv run case-a fit TRAIN_DIR VAL_DIR DAYS OUTPUT_DIR [--trial T] [--components K]
uv run case-a sweep TRAIN_DIR VAL_DIR OUTPUT_DIR --days 50,100 [--trials 0,1] [--max-gpus 3]
```

On the shared server, keep each job within 10 cores: launch with
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 taskset -c <10 cores>`.
`case-a sweep` claims up to `--max-gpus` free GPUs as they become available,
keeps them until its jobs are done, and pins each GPU worker to 3 of `--cores`.

PVGIS is blocked on some networks; run `case-a weather` where it is reachable
and copy `data/weather/` over.

## Notebooks

```bash
uv sync --group notebook            # add --group gurobi to also run MILP stages
uv run jupyter lab notebooks/       # or pick .venv as the kernel in VS Code
```

Notebooks read the frozen outputs in `data/` and are committed with their
outputs, so they can be read without rerunning. `uv sync` without `--group`
removes the group's packages again.

