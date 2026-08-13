from __future__ import annotations

import torch

from nexus16.validation import (
    _run_chain_arm,
    _validate_chain_replay_2hop_em,
)


def test_validate_chain_replay_runs_both_arms_mini():
    result = _validate_chain_replay_2hop_em(seed=0, mode="mini")
    assert isinstance(result["arm_a_2hop_em"], float)
    assert isinstance(result["arm_b_2hop_em"], float)
    assert isinstance(result["delta_2hop_em"], float)
    assert isinstance(result["pass"], bool)
    assert isinstance(result["diagnostic_pass"], bool)
    assert 0.0 <= result["arm_a_2hop_em"] <= 1.0
    assert 0.0 <= result["arm_b_2hop_em"] <= 1.0
    assert result["arm_a"]["chain_ratio"] == 0.0
    assert result["arm_b"]["chain_ratio"] == 0.5


def test_chain_replay_arms_are_seed_deterministic():
    a = _validate_chain_replay_2hop_em(seed=42, mode="mini")
    b = _validate_chain_replay_2hop_em(seed=42, mode="mini")
    assert a["arm_a_2hop_em"] == b["arm_a_2hop_em"]
    assert a["arm_b_2hop_em"] == b["arm_b_2hop_em"]
    assert a["arm_a_1hop_em"] == b["arm_a_1hop_em"]
    assert a["arm_b_1hop_em"] == b["arm_b_1hop_em"]


def test_chain_replay_distinct_arms_produce_distinct_training():
    arm_a = _run_chain_arm(arm="a", seed=0, n_chains=20, cycles=2, holdout=6, d_model=16)
    arm_b = _run_chain_arm(arm="b", seed=0, n_chains=20, cycles=2, holdout=6, d_model=16)
    assert arm_a["final_chain_samples"] == 0
    assert arm_b["final_chain_samples"] > 0
