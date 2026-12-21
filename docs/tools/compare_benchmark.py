#!/usr/bin/env python3
"""
Scene by scene comparison of two benchmark.cpp runs over the same seeds.

Usage: python3 compare_benchmark.py --before A.csv [B.csv ...] --after A.csv [B.csv ...]
"""

import argparse

import numpy as np


def load(paths):
    return np.vstack([np.loadtxt(p, delimiter=",", skiprows=1) for p in paths])


def describe(name, runs):
    iou = runs[:, 2]
    print(f"{name:7s} mean {iou.mean():.4f}  median {np.median(iou):.4f}  "
          f">=0.95 {100 * (iou >= 0.95).mean():5.1f} %  >=0.90 {100 * (iou >= 0.9).mean():5.1f} %  "
          f"<0.50 {100 * (iou < 0.5).mean():4.1f} %  median time {np.median(runs[:, 3]):.1f} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", nargs="+", required=True)
    ap.add_argument("--after", nargs="+", required=True)
    args = ap.parse_args()
    before, after = load(args.before), load(args.after)
    assert np.allclose(before[:, 1], after[:, 1]), "the two runs do not contain the same scenes"

    print(f"{len(before)} scenes")
    describe("before", before)
    describe("after", after)

    diff = after[:, 2] - before[:, 2]
    rng = np.random.default_rng(0)
    boot = [rng.choice(diff, len(diff)).mean() for _ in range(5000)]
    lo, hi = np.quantile(boot, [0.025, 0.975])
    print(f"mean change {diff.mean():+.4f} (95 % bootstrap interval {lo:+.4f} to {hi:+.4f})")
    print(f"better by more than 0.01: {100 * (diff > 0.01).mean():.1f} %, "
          f"worse by more than 0.01: {100 * (diff < -0.01).mean():.1f} %, "
          f"worse by more than 0.1: {100 * (diff < -0.1).mean():.1f} %")

    print("by sheet area over image area:")
    for a, b in ((0, 0.3), (0.3, 0.458), (0.458, 0.7), (0.7, 1)):
        k = (before[:, 1] >= a) & (before[:, 1] < b)
        if k.any():
            print(f"  {a:.3f} to {b:.3f}: n = {k.sum():3d}, before {before[k, 2].mean():.3f}, after {after[k, 2].mean():.3f}")


if __name__ == "__main__":
    main()
