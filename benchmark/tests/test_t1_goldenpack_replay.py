"""CPU regression tests for the T1 GoldenPack offline adapter."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[1]
REPO = BENCH.parent
PACK = REPO / "golden_packs/t1/fcf05c563dc6fad857f4c6f15acc1864de0214fc"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, BENCH / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _pack_ready() -> bool:
    checkpoint = PACK / "checkpoint.pt"
    return checkpoint.exists() and checkpoint.stat().st_size > 1000 and not checkpoint.read_bytes().startswith(b"version https://git-lfs.github.com/spec/v1")


def test_t1_spec_obs_dim_remains_locked(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO))
    from embodiments.t1 import T1_SPEC

    assert T1_SPEC.obs_dim is None
    assert not T1_SPEC.is_dimension_locked


@pytest.mark.skipif(not _pack_ready(), reason="T1 GoldenPack LFS objects are not present")
def test_t1_cpu_d1_d2_d5_d6_replay(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO))
    monkeypatch.syspath_prepend(str(REPO / "ascend/src"))
    replay = _load("replay_t1_golden_pack_npu")
    policy = replay._load_policy(PACK / "checkpoint.pt", "cpu")

    d1 = replay.run_d1(PACK, policy, "cpu")
    assert d1["policy_pass"]
    assert d1["reset"]["status"] == "BLOCKED"
    assert d1["reset"]["reason"] == "t1_xml_missing"
    assert replay.run_d2(PACK, "cpu")["pass"]
    assert replay.run_d5(PACK, policy, "cpu")["pass"]
    assert replay.run_d6(PACK, policy, "cpu")["pass"]


@pytest.mark.skipif(not _pack_ready(), reason="T1 GoldenPack LFS objects are not present")
def test_t1_cross_backend_divergence_is_reported_without_npu_attribution():
    replay = _load("replay_t1_golden_pack_npu")
    result = replay.run_d3_d4(PACK)
    assert result["status"] == "BLOCKED"
    assert result["reason"] == "t1_xml_missing"
    assert len(result["cross_backend_divergence"]) == 8
    assert all("not attributed to NPU operator error" in row["note"] for row in result["cross_backend_divergence"].values())
