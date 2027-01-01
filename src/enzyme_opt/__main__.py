"""CLI: generate data, train models, run optimization campaigns.

    python -m enzyme_opt generate --n 600
    python -m enzyme_opt train
    python -m enzyme_opt optimize --seeds 10
    python -m enzyme_opt recommend --csv data/experiments.csv
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import FEATURES, make_dataset
from .model import train_best
from .optimize import BayesianOptimizer, compare_strategies


def cmd_generate(args):
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df = make_dataset(args.n, seed=args.seed)
    df.to_csv(args.out, index=False)
    print(f"wrote {len(df)} synthetic experiments -> {args.out}")
    print(df.describe().round(2).to_string())


def cmd_train(args):
    df = pd.read_csv(args.csv)
    model, name, importances, scores = train_best(df)
    print(scores.round(4).to_string(index=False))
    print(f"\nbest model: {name}")
    if importances is not None:
        print("\nfeature importances:")
        print(importances.round(3).to_string())
        os.makedirs("results", exist_ok=True)
        importances.plot.barh()
        plt.xlabel("importance"); plt.tight_layout()
        plt.savefig("results/feature_importance.png", dpi=150)
        print("saved results/feature_importance.png")
    os.makedirs("results", exist_ok=True)
    scores.to_csv("results/model_scores.csv", index=False)


def cmd_optimize(args):
    result = compare_strategies(n_seeds=args.seeds, n_iter=args.iters)
    for strategy, stats in result.items():
        print(f"{strategy:9s} final best yield: "
              f"{stats['final_best_mean']:.1f} ± {stats['final_best_std']:.1f} %")
    os.makedirs("results", exist_ok=True)
    for strategy, stats in result.items():
        plt.plot(stats["mean_curve"], label=strategy)
    plt.xlabel("experiment #"); plt.ylabel("best yield so far (%)")
    plt.legend(); plt.tight_layout()
    plt.savefig("results/optimization_curve.png", dpi=150)
    with open("results/optimization.json", "w") as f:
        json.dump(result, f, indent=2)
    print("saved results/optimization_curve.png")


def cmd_recommend(args):
    """Given a CSV of past experiments, suggest the next conditions to try."""
    df = pd.read_csv(args.csv)
    opt = BayesianOptimizer(seed=0)
    for _, row in df.iterrows():
        opt.observe(row[FEATURES].values.astype(float), row["yield_pct"])
    suggestion = opt.suggest()
    print(f"past experiments: {len(df)}, best yield so far: {opt.best_yield:.1f}%")
    print("recommended next experiment:")
    for name, value in zip(FEATURES, suggestion):
        print(f"  {name:20s} {value:.3f}")


def main():
    parser = argparse.ArgumentParser(prog="enzyme-opt")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("generate"); p.add_argument("--n", type=int, default=600)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="data/experiments.csv"); p.set_defaults(fn=cmd_generate)
    p = sub.add_parser("train"); p.add_argument("--csv", default="data/experiments.csv")
    p.set_defaults(fn=cmd_train)
    p = sub.add_parser("optimize"); p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--iters", type=int, default=25); p.set_defaults(fn=cmd_optimize)
    p = sub.add_parser("recommend"); p.add_argument("--csv", default="data/experiments.csv")
    p.set_defaults(fn=cmd_recommend)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
