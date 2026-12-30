"""Command line use:

    python -m residue_matched variants.csv --position position --label class \\
        --altered reduced --reference normal --scores score_a score_b \\
        --wild-type wt --mutant mt --out benchmark.csv
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from .table import benchmark_table


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="residue_matched", description="Residue matched benchmark of variant effect scores")
    p.add_argument("table", help="CSV file with one row per substitution")
    p.add_argument("--position", required=True, help="column with the residue number")
    p.add_argument("--label", required=True, help="column with the class of every substitution")
    p.add_argument("--altered", required=True, nargs="+", help="label values of the altered class")
    p.add_argument("--reference", required=True, nargs="+", help="label values of the reference class")
    p.add_argument("--scores", required=True, nargs="+", help="score columns, higher meaning a larger predicted effect")
    p.add_argument("--flip", nargs="*", default=[], help="score columns to multiply by -1 first")
    p.add_argument("--wild-type", help="column with the wild type amino acid, to add the BLOSUM62 baseline")
    p.add_argument("--mutant", help="column with the new amino acid")
    p.add_argument("--draws", type=int, default=5000, help="bootstrap samples of residues")
    p.add_argument("--shuffles", type=int, default=0, help="label shuffles inside residues")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="write the result to this CSV file instead of printing it")
    args = p.parse_args(argv)

    frame = pd.read_csv(args.table)
    for column in args.flip:
        frame[column] = -frame[column]
    label = frame[args.label].astype(str)
    result = benchmark_table(
        frame, position=args.position, scores=args.scores,
        altered=label.isin(args.altered).to_numpy(), reference=label.isin(args.reference).to_numpy(),
        wild_type=args.wild_type, mutant=args.mutant, draws=args.draws, seed=args.seed, shuffles=args.shuffles)
    if args.out:
        result.to_csv(args.out, index=False)
    else:
        with pd.option_context("display.width", 200, "display.max_columns", None):
            print(result.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
