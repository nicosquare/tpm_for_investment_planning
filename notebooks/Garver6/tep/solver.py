"""Gurobi for the TEP notebooks: one call, one clear answer about the licence in use.

    from tep import solver
    gurobi = solver.start()            # prints the version and the licence, returns the environment
    m = solver.new_model("dc-opf")     # a silent gurobipy.Model in that environment
    pypsa_network.optimize(**solver.pypsa_kwargs())   # same environment for PyPSA / linopy

Only Gurobi is used. If your own licence does not start (for example because it expired), the
size-limited licence that ships with pip's gurobipy is used instead and the message says so.
That licence allows 2000 variables and 2000 constraints, which is enough for every Garver model.
"""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import gurobipy as gp

BUNDLED_LIMIT = 2000   # variables and constraints allowed by the pip-bundled licence


@dataclass
class Gurobi:
    env: gp.Env
    version: str
    licence: str        # one line: which licence is in use
    problem: str = ""   # why your own licence was not used (empty if it was)

    def __str__(self) -> str:
        text = f"{self.version}\nLicence: {self.licence}"
        if self.problem:
            text += f"\nYour licence file was not used because: {self.problem}"
        return text


_GUROBI: Gurobi | None = None


def licence_file() -> Path | None:
    """The licence file Gurobi will look at (GRB_LICENSE_FILE, else ~/gurobi.lic), or None."""
    candidates = [os.environ.get("GRB_LICENSE_FILE"), Path.home() / "gurobi.lic"]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    return None


def describe_licence_file(path: Path) -> str:
    """Licence ID, type and expiry date read from the licence file, as one short line."""
    fields = {}
    for line in path.read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            key, _, value = line.partition("=")
            fields[key.strip().upper()] = value.strip()
    parts = [str(path)]
    if "LICENSEID" in fields:
        parts.append(f"licence ID {fields['LICENSEID']}")
    if "WLSACCESSID" in fields:
        parts.append("Web Licence Service (WLS)")
    if "EXPIRATION" in fields:
        parts.append(f"expires {fields['EXPIRATION']}")
    return ", ".join(parts)


def start(verbose: bool = True) -> Gurobi:
    """Start Gurobi once (later calls return the same environment) and report the licence."""
    global _GUROBI
    if _GUROBI is None:
        version = "Gurobi " + ".".join(map(str, gp.gurobi.version()))
        path = licence_file()
        try:
            env = gp.Env(params={"OutputFlag": 0})
            licence = describe_licence_file(path) if path else \
                f"size-limited licence bundled with pip's gurobipy ({BUNDLED_LIMIT} variables / constraints); no licence file found"
            _GUROBI = Gurobi(env, version, licence)
        except gp.GurobiError as error:
            _GUROBI = Gurobi(_bundled_env(), version,
                             f"size-limited licence bundled with pip's gurobipy ({BUNDLED_LIMIT} variables / constraints)",
                             problem=str(error))
    if verbose:
        print(_GUROBI)
    return _GUROBI


def _bundled_env() -> gp.Env:
    """Gurobi uses the bundled licence only when it finds no licence file, so hide yours for a moment."""
    saved = {key: os.environ.pop(key, None) for key in ("GRB_LICENSE_FILE", "HOME")}
    os.environ["HOME"] = tempfile.mkdtemp()
    try:
        return gp.Env(params={"OutputFlag": 0})
    finally:
        for key, value in saved.items():
            os.environ.pop(key, None)
            if value is not None:
                os.environ[key] = value


def new_model(name: str = "model") -> gp.Model:
    """A gurobipy.Model in the shared environment, with console output switched off."""
    return gp.Model(name, env=start(verbose=False).env)


def pypsa_kwargs() -> dict:
    """Keyword arguments for PyPSA's n.optimize(...) so that it uses the same Gurobi environment.
    DualReductions=0 makes Gurobi say plainly "infeasible" instead of "infeasible or unbounded"."""
    return {"solver_name": "gurobi", "env": start(verbose=False).env, "DualReductions": 0}
