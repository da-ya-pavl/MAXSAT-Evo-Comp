#!/usr/bin/env python3
"""run parameter tuning experiments for exercise 5."""

import csv
import os
import sys
import time

from maxsat import parse_wdimacs, run_ea

BENCHMARKS = {
    "scpclr10": "mse17-complete-unweighted-benchmarks/set-covering/scpclr10_maxsat.wcnf.gz",
    "scpclr12": "mse17-complete-unweighted-benchmarks/set-covering/scpclr12_maxsat.wcnf.gz",
    "scpcyc08": "mse17-complete-unweighted-benchmarks/set-covering/scpcyc08_maxsat.wcnf.gz",
}

TIME_BUDGET = 2
REPS = 100


def run_experiment(instances, param_name, param_values, defaults, outfile):
    """run experiments varying one parameter, write results to csv."""
    os.makedirs("results", exist_ok=True)
    with open(f"results/{outfile}", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["instance", "param_value", "rep", "nsat"])

        for name, (num_vars, _, clauses) in instances.items():
            for val in param_values:
                kwargs = dict(defaults)
                kwargs[param_name] = val
                # mutation rate is expressed as multiplier of 1/n
                if param_name == "mut_rate":
                    kwargs["mut_rate"] = val / num_vars

                start = time.time()
                for r in range(REPS):
                    _, nsat, _ = run_ea(clauses, num_vars, TIME_BUDGET, **kwargs)
                    writer.writerow([name, val, r, nsat])
                elapsed = time.time() - start
                print(f"  {name} | {param_name}={val} | {REPS} reps in {elapsed:.1f}s",
                      file=sys.stderr)


def main():
    # load all instances once
    print("loading instances...", file=sys.stderr)
    instances = {}
    for name, path in BENCHMARKS.items():
        num_vars, num_clauses, clauses = parse_wdimacs(path)
        instances[name] = (num_vars, num_clauses, clauses)
        print(f"  {name}: {num_vars} vars, {num_clauses} clauses", file=sys.stderr)

    # experiment 1: population size
    print("\n=== population size ===", file=sys.stderr)
    run_experiment(instances, "pop_size", [10, 50, 100, 200, 500],
                   {"tourn_size": 3}, "pop_size.csv")

    # experiment 2: tournament size
    print("\n=== tournament size ===", file=sys.stderr)
    run_experiment(instances, "tourn_size", [2, 3, 5, 7, 10],
                   {"pop_size": 100}, "tourn_size.csv")

    # experiment 3: mutation rate (as multiplier of 1/n)
    print("\n=== mutation rate ===", file=sys.stderr)
    run_experiment(instances, "mut_rate", [0.5, 1.0, 2.0, 5.0, 10.0],
                   {"pop_size": 100, "tourn_size": 3}, "mut_rate.csv")

    print("\ndone! results saved to results/", file=sys.stderr)


if __name__ == "__main__":
    main()
