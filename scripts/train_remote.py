"""Remote training harness for the chain-format sleep replay experiment.

Designed for a single H100 (or any CUDA-capable GPU) on vast.ai.

Usage:
    python scripts/train_remote.py --arm b --seed 0 --cycles 10 \
        --n-chains 200 --out-dir runs

The script builds a synthetic 2-hop chain dataset (matching Step 2 of the plan),
runs `cycles` rounds of `SleepEngine.run_consolidation`, then evaluates held-out
1-hop and 2-hop EM via the AMM/HSM single-pass path.

Two arms:
  - "a": chain_separate baseline (chain_ratio = 0.0).
  - "b": chain_format (chain_ratio = 0.50).

Outputs `runs/<arm>_seed<seed>_<timestamp>/{metrics.json, loss.csv}`.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from nexus16.amm import AMMConfig, AssociativeMemoryModule
from nexus16.factgraph import FactGraph
from nexus16.hsm import HolonomicSequenceModel, HSMConfig
from nexus16.sleep import SleepEngine
from nexus16.types import Fact, FormattedFact
from nexus16.utils import hash_embedding


def build_synthetic_chains(n: int, seed: int) -> list[tuple[Fact, Fact]]:
    rng = random.Random(seed)
    chains = []
    for i in range(n):
        a = f"A{i:04d}_{rng.randint(0, 9999):04d}"
        b = f"B{i:04d}_{rng.randint(0, 9999):04d}"
        c = f"C{i:04d}_{rng.randint(0, 9999):04d}"
        chains.append(
            (
                Fact(subject=a, relation="r1", object=b, confidence=1.0),
                Fact(subject=b, relation="r2", object=c, confidence=1.0),
            )
        )
    return chains


def split_chains(chains, holdout: int, seed: int):
    rng = random.Random(seed)
    indices = list(range(len(chains)))
    rng.shuffle(indices)
    holdout_idx = set(indices[:holdout])
    train, test = [], []
    for i, ch in enumerate(chains):
        (test if i in holdout_idx else train).append(ch)
    test_mids = {ch[0].object for ch in test}
    train = [ch for ch in train if ch[0].object not in test_mids and ch[1].subject not in test_mids]
    return train, test


def populate(engine_parts, train_chains):
    fg, sleep = engine_parts
    for f1, f2 in train_chains:
        fg.add_fact(f1)
        fg.add_fact(f2)
        sleep.run_acquisition(
            [
                FormattedFact(fact=f1, text=f1.as_sentence(), domain="syn"),
                FormattedFact(fact=f2, text=f2.as_sentence(), domain="syn"),
            ]
        )


def evaluate_em(hsm, amm, fg, holdout, *, device) -> tuple[float, float]:
    one_hop_correct = 0
    two_hop_correct = 0
    d_model = hsm.d_model
    for f1, f2 in holdout:
        q1 = f"{f1.relation.replace('_', ' ')} of {f1.subject}"
        emb = hash_embedding(q1, d_model, device=device).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            pooled, _ = hsm(emb)
            value, indices, weights = amm.read(pooled)
        candidates = [fact for fact in fg.facts if fact.subject == f1.subject and fact.relation == f1.relation]
        if candidates and candidates[0].object == f1.object:
            one_hop_correct += 1
        q2 = f"{f2.relation.replace('_', ' ')} of {f1.relation.replace('_', ' ')} of {f1.subject}"
        emb2 = hash_embedding(q2, d_model, device=device).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            pooled2, _ = hsm(emb2)
            value2, indices2, weights2 = amm.read(pooled2)
        target_emb = hash_embedding(f2.object, d_model, device=device)
        if value.shape[-1] == d_model:
            sim = torch.nn.functional.cosine_similarity(value2.squeeze(0), target_emb, dim=-1)
            distractors = [hash_embedding(ch[1].object, d_model, device=device) for ch in holdout if ch[1].object != f2.object][:8]
            if distractors:
                sims = torch.stack([torch.nn.functional.cosine_similarity(value2.squeeze(0), d, dim=-1) for d in distractors])
                if sim > sims.max():
                    two_hop_correct += 1
    return one_hop_correct / max(1, len(holdout)), two_hop_correct / max(1, len(holdout))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=["a", "b"], required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cycles", type=int, default=10)
    parser.add_argument("--n-chains", type=int, default=200)
    parser.add_argument("--holdout", type=int, default=40)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--max-minutes", type=float, default=30.0)
    parser.add_argument("--out-dir", default="runs")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(args.out_dir) / f"arm{args.arm}_seed{args.seed}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    chains = build_synthetic_chains(args.n_chains, args.seed)
    train, holdout = split_chains(chains, args.holdout, args.seed)

    chain_ratio = 0.0 if args.arm == "a" else 0.50
    chain_ratio_min = 0.0 if args.arm == "a" else 0.25

    fg = FactGraph()
    hsm = HolonomicSequenceModel(HSMConfig(d_model=args.d_model, metric_hidden=args.d_model, scale_net_hidden=args.d_model)).to(device)
    amm = AssociativeMemoryModule(AMMConfig(n_slots=512, d_key=args.d_model, d_value=args.d_model, top_k_read=5)).to(device)
    sleep = SleepEngine(
        hsm=hsm,
        amm=amm,
        factgraph=fg,
        config={"consolidation": {"chain_ratio": chain_ratio, "chain_ratio_min": chain_ratio_min}},
    )

    populate((fg, sleep), train)

    loss_path = run_dir / "loss.csv"
    with loss_path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["cycle", "loss", "grad_norm", "chain_samples", "single_samples", "amm_writes"])
        start = time.time()
        for cycle in range(args.cycles):
            cons = sleep.run_consolidation()
            writer.writerow([
                cycle,
                cons.get("loss", 0.0),
                cons.get("grad_norm", 0.0),
                cons.get("chain_samples", 0),
                cons.get("single_samples", 0),
                cons.get("amm_writes", 0),
            ])
            elapsed_min = (time.time() - start) / 60.0
            if elapsed_min > args.max_minutes:
                print(f"wall-clock budget hit ({elapsed_min:.1f} min) — stopping early at cycle {cycle}", flush=True)
                break

    one_hop_em, two_hop_em = evaluate_em(hsm, amm, fg, holdout, device=device)

    metrics = {
        "arm": args.arm,
        "seed": args.seed,
        "cycles": args.cycles,
        "n_chains": args.n_chains,
        "holdout": args.holdout,
        "d_model": args.d_model,
        "device": str(device),
        "torch_version": torch.__version__,
        "torch_cuda_version": getattr(torch.version, "cuda", None),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "platform": platform.platform(),
        "chain_ratio": chain_ratio,
        "chain_ratio_min": chain_ratio_min,
        "one_hop_em": one_hop_em,
        "two_hop_em": two_hop_em,
        "wall_seconds": time.time() - start,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
