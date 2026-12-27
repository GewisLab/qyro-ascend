"""Focused CPU/unit regressions for the N5 measurement contracts."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "benchmark" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


t1 = _load("profile_t1_npu")
validator = _load("validate_n5_throughput")


def test_e2e_is_wall_clock_and_device_time_is_not_added_twice():
    rows = [
        {
            "python": 1.0, "h2d_transfer": 2.0, "d2h_transfer": 3.0,
            "api_launch": 4.0, "device_elapsed": 100.0, "sync_wait": 5.0,
            "policy_sync_wall": 105.0,
            "cpu_sim": 6.0, "e2e_wall_ms": 30.0,
        },
        {
            "python": 1.0, "h2d_transfer": 2.0, "d2h_transfer": 3.0,
            "api_launch": 4.0, "device_elapsed": 200.0, "sync_wait": 5.0,
            "policy_sync_wall": 205.0,
            "cpu_sim": 6.0, "e2e_wall_ms": 40.0,
        },
    ]
    counts = {"npu_synchronizes": 4, "h2d_observation_transfers": 2, "d2h_action_transfers": 2}
    result = t1._summary(rows, [30.0, 40.0], counts, steps=2)
    assert result["e2e_wall_s"] == pytest.approx(0.07)
    assert result["mean_e2e_ms_per_control_step"] == pytest.approx(35.0)
    assert result["disjoint_stage_sum_ms"] == pytest.approx(21.0)
    assert result["mean_device_elapsed_ms"] == 150.0
    assert result["host_boundary_counts_total"] == counts
    assert result["host_boundary_counts_per_control_step"]["npu_synchronizes"] == 2.0


def test_t1_parity_requires_14_generic_actuators_and_bit_exact_state():
    from benchmark.replay_t1_golden_pack_npu import _load_pinned_model

    model, topology, _ = _load_pinned_model(t1.DEFAULT_XML)
    result = t1._parity_gate(model, topology, decimation=10, threads=2)
    assert result["pass"] is True
    assert result["actuators"] == 14
    assert result["tolerance"] == "bit-exact"
    assert all(row["bit_exact"] for row in result["metrics"].values())
    assert result["metrics"]["qpos"]["max_abs"] == 0.0


def test_policy_metric_keeps_frozen_n4_tolerances_and_rejects_shape():
    assert validator._metric(np.zeros((1, 2)), np.zeros((1, 2)))["pass"]
    assert not validator._metric(np.zeros(2), np.zeros(3))["pass"]
    assert not validator._metric(np.array([np.nan]), np.zeros(1))["pass"]


def test_validator_timeout_is_evidence_not_an_exception(tmp_path, monkeypatch):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], 1)

    monkeypatch.setattr(validator.subprocess, "run", timeout)
    result = validator._run(["python", "benchmark/profile_npu_l4.py"], tmp_path / "run.log", 1)
    assert result["status"] == "TIMEOUT"
    assert result["returncode"] is None
    assert (tmp_path / "run.log").exists()
