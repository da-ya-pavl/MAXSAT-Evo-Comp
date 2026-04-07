#!/usr/bin/env python3
"""generate boxplots from experiment results for exercise 5."""

import os
import pandas as pd
import matplotlib.pyplot as plt


def plot_parameter(csv_file, param_label, outfile):
    """create boxplot figure with one subplot per instance."""
    df = pd.read_csv(csv_file)
    instances = df["instance"].unique()

    fig, axes = plt.subplots(1, len(instances), figsize=(5 * len(instances), 5))
    if len(instances) == 1:
        axes = [axes]

    for ax, inst in zip(axes, sorted(instances)):
        subset = df[df["instance"] == inst]
        param_values = sorted(subset["param_value"].unique())
        data = [subset[subset["param_value"] == v]["nsat"].values for v in param_values]

        ax.boxplot(data, tick_labels=[str(v) for v in param_values])
        ax.set_xlabel(param_label)
        ax.set_ylabel("satisfied clauses")
        ax.set_title(inst)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(f"effect of {param_label} on solution quality", fontsize=14)
    fig.tight_layout()
    os.makedirs("plots", exist_ok=True)
    fig.savefig(f"plots/{outfile}", dpi=150)
    plt.close(fig)
    print(f"saved plots/{outfile}")


def main():
    plot_parameter("results/pop_size.csv", "population size", "pop_size.png")
    plot_parameter("results/tourn_size.csv", "tournament size", "tourn_size.png")
    plot_parameter("results/mut_rate.csv", "mutation rate (× 1/n)", "mut_rate.png")
    print("done!")


if __name__ == "__main__":
    main()
