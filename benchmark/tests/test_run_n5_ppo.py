"""CPU-only focused tests for N5 PPO evidence helpers (no mocked NPU results)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from benchmark.run_n5_ppo import (
    ACT_DIM,
    OBS_DIM,
    _cann_env,
    _metric,
    _welford,
    _write_json,
)


def test_parity_tolerance_and_nonfinite_rejection():
    expected = np.ones((2, 3), dtype=np.float32)
    assert _metric(expected + 2e-5, expected, 1e-5, 0.01)["pass"]
    assert not _metric(expected + 0.1, expected, 1e-5, 0.01)["pass"]
    assert not _metric(np.full((2, 3), np.nan), expected, 1e-5, 0.01)["pass"]
    assert not _metric(np.ones((1, 3)), expected, 1e-5, 0.01)["pass"]


def test_json_evidence_keeps_nonfinite_failures_explicit(tmp_path):
    path = tmp_path / "summary.json"
    _write_json(path, {"finite": False, "loss": float("nan"), "grad": float("inf")})
    payload = json.loads(path.read_text())
    assert payload == {"finite": False, "loss": None, "grad": None}


def test_welford_matches_real_float64_batch_statistics(tmp_path):
    rng = np.random.default_rng(11)
    batches = [rng.normal(size=(3, OBS_DIM)).astype(np.float32) for _ in range(2)]
    data = np.concatenate(batches).astype(np.float64)
    checkpoint = tmp_path / "model_20.pt"
    torch.save({"normalizer": {"count": float(len(data)), "mean": torch.from_numpy(data.mean(0)),
                               "var": torch.from_numpy(data.var(0))}}, checkpoint)
    metrics = tmp_path / "training_metrics.json"
    _write_json(metrics, {"checkpoint_paths": [str(checkpoint)]})
    np.savez(tmp_path / "rollout_observations.npz", step_0000=batches[0], step_0001=batches[1])
    result = _welford(metrics)
    assert result["status"] == "PASS"
    assert result["count"] == result["checkpoint_count"] == 6
    assert result["mean_vs_checkpoint"]["pass"]
    assert result["var_vs_checkpoint"]["pass"]


def test_welford_rejects_count_drift(tmp_path):
    data = np.zeros((2, OBS_DIM), dtype=np.float32)
    checkpoint = tmp_path / "model_20.pt"
    torch.save({"normalizer": {"count": 3, "mean": torch.zeros(OBS_DIM),
                               "var": torch.ones(OBS_DIM)}}, checkpoint)
    metrics = tmp_path / "training_metrics.json"
    _write_json(metrics, {"checkpoint_paths": [str(checkpoint)]})
    np.savez(tmp_path / "rollout_observations.npz", step_0000=data)
    result = _welford(metrics)
    assert result["status"] == "BLOCKED"
    assert result["count"] != result["checkpoint_count"]


def test_cann_environment_preserves_tbe_for_atc(monkeypatch, tmp_path):
    monkeypatch.setenv("ASCEND_HOME_PATH", str(tmp_path / "cann"))
    monkeypatch.setenv("ASCEND_TOOLKIT_LATEST_HOME", str(tmp_path / "latest"))
    monkeypatch.setenv("PYTHONPATH", "caller-path")
    env = _cann_env()
    paths = env["PYTHONPATH"].split(":")
    assert str(tmp_path / "cann/python/site-packages") in paths
    assert str(tmp_path / "cann/opp/built-in/op_impl/ai_core/tbe") in paths
    assert "caller-path" in paths


def test_required_q1_dimensions():
    assert (OBS_DIM, ACT_DIM) == (119, 22)


def test_iteration_range_requires_real_short_loop(tmp_path):
    from benchmark.run_n5_ppo import main

    with pytest.raises(SystemExit) as error:
        main(["--output", str(tmp_path), "--iterations", "19"])
    assert error.value.code == 2
