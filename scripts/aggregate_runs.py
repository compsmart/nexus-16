"""Aggregate metrics.json files across runs/<arm>_seed<seed>_<ts>/ folders.

Emits an Arm A vs Arm B comparison table with per-arm mean/std for 1-hop and
2-hop EM. No pandas dependency to keep the GPU image lean.

Usage:
    python scripts/aggregate_runs.py --runs-dir runs
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def load_runs(runs_dir: Path):
    by_arm: dict[str, list[dict]] = {}
    for metrics_path in runs_dir.glob("*/metrics.json"):
        try:
            data = json.loads(metrics_path.read_text())
        except Exception:
            continue
        by_arm.setdefault(data.get("arm", "?"), []).append(data)
    return by_arm


def summarize(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", default="runs")
    args = parser.parse_args()

    by_arm = load_runs(Path(args.runs_dir))
    print(f"{'arm':<5} {'n':<3} {'1hop_mean':<11} {'1hop_std':<10} {'2hop_mean':<11} {'2hop_std':<10}")
    print("-" * 60)
    arm_summary: dict[str, dict] = {}
    for arm in sorted(by_arm):
        runs = by_arm[arm]
        one_hop = [r["one_hop_em"] for r in runs]
        two_hop = [r["two_hop_em"] for r in runs]
        m1, s1 = summarize(one_hop)
        m2, s2 = summarize(two_hop)
        arm_summary[arm] = {"one_hop_mean": m1, "two_hop_mean": m2, "n": len(runs)}
        print(f"{arm:<5} {len(runs):<3} {m1:<11.4f} {s1:<10.4f} {m2:<11.4f} {s2:<10.4f}")

    if "a" in arm_summary and "b" in arm_summary:
        delta_2hop = arm_summary["b"]["two_hop_mean"] - arm_summary["a"]["two_hop_mean"]
        delta_1hop = arm_summary["b"]["one_hop_mean"] - arm_summary["a"]["one_hop_mean"]
        print()
        print(f"delta_2hop_em (B - A): {delta_2hop:+.4f}")
        print(f"delta_1hop_em (B - A): {delta_1hop:+.4f}")
        gate = delta_2hop >= 0.20 and delta_1hop >= -0.05
        print(f"plan-gate (delta_2hop >= 0.20 AND no 1-hop regression): {'PASS' if gate else 'FAIL'}")


if __name__ == "__main__":
    main()
