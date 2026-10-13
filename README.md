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

OEL is pinned as the `references/oel` submodule; `open-energy-lab` and
`sp-tpm` are installed from it in editable mode. Optional groups: `gurobi`
(`uv sync --group gurobi`, needs a license) and `notebook`.
