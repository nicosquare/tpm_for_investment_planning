"""Promote the protocol re-time (data/retime) to the canonical decisions (decided 8 Nov): the TPM without group cuts
(NumericFocus 3, presolve off) and SAA / conservative SAA, all at 3,600 s and 8 threads on one machine type. Each
result is written under the campaign's canonical file name, so the existing scoring scripts read it unchanged; a file
it replaces is moved first to <folder>/pre-retime/<name>.json, so nothing is lost.
  promote.py [--apply]   (without --apply: count what would be written and replaced)
TPM: tpm-nocuts/<case>/days-K/trial-T/<name>.json -> <campaign fit folder>/<name>.json (milp-eps*, milp-alpha*).
SAA, Case A and Garver: count-<c> -> saa-eps<eps>.json for every eps with floor(eps K) = c (in the campaign folder),
else saa-f<c>.json (the conservative-SAA folder). RTS-24: trial.json -> saa-eps<eps>.json and saac-eps<eps>.json.
"""
import glob, json, math, os, shutil, sys
from pathlib import Path

from retime import EPS, OUT, SAA, SAA_EXTRA, TPM

APPLY = "--apply" in sys.argv
written, replaced = {}, {}


def put(target, data, source):
    target = Path(target)
    key = str(target.parent.parent.parent.name) + "/" + target.name.split("-")[0]
    written[key] = written.get(key, 0) + 1
    if target.exists():
        replaced[key] = replaced.get(key, 0) + 1
        if APPLY:
            keep = target.parent / os.environ.get("PROMOTE_KEEP", "pre-retime") / target.name  # pre-reprice for the GEP repricing
            keep.parent.mkdir(exist_ok=True)
            if not keep.exists():  # a second promotion keeps the original campaign file, not an earlier promotion
                shutil.move(target, keep)
    if APPLY:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(dict(data, promoted_from=source), indent=1, default=str))


for f in sorted(glob.glob(str(OUT / "tpm-nocuts/*/days-*/trial-*/*.json"))):
    p = Path(f)
    put(Path(TPM[p.parts[-4]]) / p.parts[-3] / p.parts[-2] / p.name, json.loads(p.read_text()), str(p))

for f in sorted(glob.glob(str(OUT / "saa/*/days-*/trial-*/*.json"))):
    p = Path(f)
    case, k, folder = p.parts[-4], int(p.parts[-3][5:]), Path(p.parts[-3]) / p.parts[-2]
    r = json.loads(p.read_text())
    if case == "rts24-dc":
        for name, data in r.items():
            if name != "retime":
                put(Path(SAA[case]) / folder / f"{name}.json", data, str(p))
        continue
    if not p.stem.startswith("count-"):  # e.g. a Case A K = 2,000 solve from before the protocol queue
        continue
    count = int(p.stem[6:])
    eps_hits = [e for e in EPS if math.floor(e * k + 1e-9) == count]
    for e in eps_hits:
        put(Path(SAA[case]) / folder / f"saa-eps{e:g}.json", r, str(p))
    if not eps_hits:
        put(Path(SAA_EXTRA[case]) / folder / f"saa-f{count}.json", dict(r, failure_days_allowed=count), str(p))

print(("applied" if APPLY else "dry run"), "- written per (folder kind / file kind):")
for key in sorted(written):
    print(f"  {key:45s} {written[key]:5d} written, {replaced.get(key, 0):5d} replacing a campaign file")
