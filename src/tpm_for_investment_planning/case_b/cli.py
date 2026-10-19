"""Case B stages: ``case-b {study,reference}``. Launch long runs from this command, within 10 cores."""

import argparse


def _ints(text: str) -> list[int]:
    return [int(value) for value in text.split(",")]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="case-b")
    stages = parser.add_subparsers(dest="stage", required=True)
    study = stages.add_parser("study", help="simulate every configuration on every weather day and load draw")
    study.add_argument("output_dir")
    study.add_argument("--load-seeds", type=_ints, default=[0])
    study.add_argument("--chunk-days", type=int, default=500)
    study.add_argument("--workers", type=int, default=10)
    study.add_argument("--firm-mw6", type=float, default=None, help="bus-6 firm thermal MW (default: garver.FIRM_MW6)")
    reference = stages.add_parser("reference", help="P(failure day) per configuration with Wilson intervals")
    reference.add_argument("study_dirs", nargs="+")
    reference.add_argument("--output", required=True)
    batch = stages.add_parser("milp-batch", help="solve every pending (fit, eps) TPM MILP under a folder (Gurobi)")
    batch.add_argument("sweep_dir")
    batch.add_argument("--eps", type=lambda t: [float(v) for v in t.split(",")], default=[0.01, 0.05, 0.10])
    batch.add_argument("--workers", type=int, default=3)
    batch.add_argument("--threads", type=int, default=3)
    args = parser.parse_args(argv)

    if args.stage == "milp-batch":
        from ..case_a.milp import solve_pending
        from .milp import solve

        return solve_pending(args.sweep_dir, args.eps, workers=args.workers, threads=args.threads, solver=solve)

    from .study import run_study, summarize  # lazy: PyPSA and pandas imports are slow

    if args.stage == "study":
        from . import garver

        firm = garver.FIRM_MW6 if args.firm_mw6 is None else args.firm_mw6
        run_study(args.output_dir, args.load_seeds, chunk_days=args.chunk_days, workers=args.workers, firm_mw6=firm)
    else:
        summarize(args.study_dirs, args.output)


if __name__ == "__main__":
    main()
