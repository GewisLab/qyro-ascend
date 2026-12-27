"""CPU regression tests for the T1 GoldenPack offline adapter."""

from __future__ import annotations

import importlib.util
import json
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
def test_t1_cpu_d2_d5_replay(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO))
    monkeypatch.syspath_prepend(str(REPO / "ascend/src"))
    replay = _load("replay_t1_golden_pack_npu")
    policy = replay._load_policy(PACK / "checkpoint.pt", "cpu")

    assert replay.run_d2(PACK, "cpu")["pass"]
    assert replay.run_d5(PACK, policy, "cpu")["pass"]
    d6 = replay.run_d6(PACK, policy, "cpu")
    assert d6["invariants_pass"]
    assert not d6["pass"]
    assert d6["npu_s08_status"] == "BLOCKED"
    assert d6["npu_s08_reason"] == "t1_s08_report_not_supplied"


@pytest.mark.skipif(not _pack_ready(), reason="T1 GoldenPack LFS objects are not present")
def test_t1_cross_backend_divergence_is_reported_without_npu_attribution():
    replay = _load("replay_t1_golden_pack_npu")
    result = replay.run_d3_d4(PACK, xml=Path("/nonexistent/T1-V2.xml"))
    assert result["status"] == "BLOCKED"
    assert result["reason"] == "t1_pinned_xml_invalid"
    assert len(result["cross_backend_divergence"]) == 12
    assert all("not attributed to NPU operator error" in row["note"] for row in result["cross_backend_divergence"].values())


def test_t1_s08_report_requires_pinned_measured_npu_report(tmp_path, monkeypatch):
    replay = _load("replay_t1_golden_pack_npu")
    report = tmp_path / "s08.json"
    xml = tmp_path / "T1-V2.xml"
    xml.write_text("synthetic xml for report validation")
    monkeypatch.setattr(replay, "_sha256", lambda _path: replay.XML_SHA)
    base = {
        "schema": "t1-npu-s08-v1",
        "status": "PASS",
        "pass": True,
        "upstream_sha": replay.UPSTREAM_SHA,
        "xml_sha256": replay.XML_SHA,
        "xml": str(xml),
        "num_envs": 2304,
        "policy_device": "npu:0",
        "native_backend": "mujoco_mj_step_per_env",
        "hybrid": {"env_steps_per_sec": 100.0},
    }
    report.write_text(json.dumps(base))
    assert replay._validate_s08_report(report)["status"] == "PASS"
    base["hybrid"]["env_steps_per_sec"] = float("nan")
    report.write_text(json.dumps(base))
    assert replay._validate_s08_report(report)["status"] == "FAIL"
    base["hybrid"]["env_steps_per_sec"] = 100.0
    base["xml_sha256"] = "0" * 64
    report.write_text(json.dumps(base))
    assert replay._validate_s08_report(report)["status"] == "FAIL"


def test_t1_pinned_xml_dimensions():
    pytest.importorskip("mujoco")
    replay = _load("replay_t1_golden_pack_npu")
    if not replay.DEFAULT_XML.exists():
        pytest.skip("pinned T1 checkout is not present")
    model, topology, dimensions = replay._load_pinned_model(replay.DEFAULT_XML)
    assert (model.nq, model.nv, model.nu, model.nbody, model.nsensordata) == (21, 20, 14, 18, 58)
    assert model.nsensor == 47
    assert topology.num_bodies == 17
    assert dimensions["pass"]
