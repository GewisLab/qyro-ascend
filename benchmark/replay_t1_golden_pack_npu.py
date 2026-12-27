"""Offline T1 GoldenPack policy/PPO/ONNX alignment on Ascend NPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
import torch

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

REPO = Path(__file__).resolve().parents[1]
BATCHES = (1, 2, 63, 64, 129)
OBS_DIM = 58
ACT_DIM = 14
UPSTREAM_SHA = "fcf05c563dc6fad857f4c6f15acc1864de0214fc"
XML_SHA = "9428d55a868705afea1d8638a9c310ea71d14d167caef5bf14bc0db577c89267"
DEFAULT_T1_URDF = Path("/root/qyro-t1-urdf")
DEFAULT_MC_REPO = Path("/root/mc_framework_q1")
DEFAULT_XML = DEFAULT_T1_URDF / "xml/T1-V2.xml"
DEFAULT_PACK = REPO / "golden_packs/t1" / UPSTREAM_SHA


def _verify_pack(pack: Path) -> None:
    if pack.resolve() != DEFAULT_PACK.resolve():
        raise ValueError(f"T1 replay requires canonical frozen pack: {DEFAULT_PACK}")
    manifest = json.loads((pack / "manifest.json").read_text())
    if manifest.get("upstream_sha") != UPSTREAM_SHA:
        raise ValueError("T1 manifest upstream_sha mismatch")
    for artifact in manifest.get("artifacts", []):
        path = REPO / artifact["path"]
        if not path.exists() or path.read_bytes().startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ValueError(f"T1 artifact missing or unresolved LFS pointer: {path}")
        if path.stat().st_size != artifact["bytes"]:
            raise ValueError(f"T1 artifact size mismatch: {path}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != artifact["sha256"]:
            raise ValueError(f"T1 artifact SHA256 mismatch: {path}")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_pinned_model(xml: Path) -> tuple[mujoco.MjModel, object, dict]:
    """Load the pinned T1 model and reject XML substitutions before physics gates."""
    if not xml.is_file():
        raise ValueError(f"t1_xml_missing: {xml}")
    if _sha256(xml) != XML_SHA:
        raise ValueError(f"t1_xml_sha256_mismatch: {xml}")
    model = mujoco.MjModel.from_xml_path(str(xml))
    actual = {
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "nbody": int(model.nbody),
        "sensor_count": int(model.nsensor),
        "sensordata": int(model.nsensordata),
    }
    expected = {"nq": 21, "nv": 20, "nu": 14, "nbody": 18, "sensor_count": 47, "sensordata": 58}
    dimensions = {
        "actual": actual,
        "expected": expected,
        "pass": actual == expected,
        "topology_bodies": int(model.nbody - 1),
    }
    if not dimensions["pass"]:
        raise ValueError(f"t1_model_dimensions_mismatch: {actual}")
    from q1_ascend.physics.topology import Q1Topology

    topology = Q1Topology.from_model(model, dtype=np.float64)
    if topology.num_bodies != 17:
        raise ValueError(f"unexpected T1 robot topology body count: {topology.num_bodies}")
    return model, topology, dimensions


def _metric(name: str, actual, expected, atol: float = 1e-5, rtol: float = 1e-2) -> dict:
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    if actual.shape != expected.shape:
        return {"name": name, "pass": False, "shape_a": list(actual.shape), "shape_b": list(expected.shape)}
    if actual.size == 0:
        return {"name": name, "pass": False, "reason": "empty"}
    diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    tolerance = atol + rtol * np.abs(expected.astype(np.float64))
    failed = ~np.isfinite(diff) | (diff > tolerance)
    return {
        "name": name,
        "shape": list(actual.shape),
        "finite": bool(np.isfinite(actual).all() and np.isfinite(expected).all()),
        "max_abs": float(diff.max()),
        "rmse": float(np.sqrt(np.mean(diff * diff))),
        "max_scaled_error": float((diff / tolerance).max()),
        "failed_elements": int(np.count_nonzero(failed)),
        "atol": atol,
        "rtol": rtol,
        "pass": not bool(np.any(failed)),
    }


def _all(rows: dict) -> bool:
    return all(row["pass"] for row in rows.values())


def _load_policy(checkpoint: Path, device: str) -> torch.nn.Module:
    from q1_ascend.runtime.policy import DeterministicPolicy
    from q1_ascend.training.ppo import ActorCritic

    raw = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if raw.get("schema") != "t1-golden-init-checkpoint-v1":
        raise ValueError(f"unexpected T1 checkpoint schema: {raw.get('schema')}")
    if raw.get("obs_dim") != OBS_DIM or raw.get("act_dim") != ACT_DIM:
        raise ValueError("T1 checkpoint dimensions must be 58/14")
    if raw["normalizer_mean"].shape != (OBS_DIM,) or raw["normalizer_var"].shape != (OBS_DIM,):
        raise ValueError("T1 normalizer dimensions must be 58")
    net = ActorCritic(OBS_DIM, ACT_DIM)
    net.load_state_dict(raw["model"])
    policy = DeterministicPolicy(
        net,
        raw["normalizer_mean"],
        raw["normalizer_var"],
        action_clip=32.0,
        eps=1e-8,
    )
    return policy.to(device).eval()


def _quat_align(actual: np.ndarray, expected: np.ndarray) -> np.ndarray:
    flip = np.sum(actual * expected, axis=-1, keepdims=True) < 0
    return np.where(flip, -actual, actual)


def _physics_rows(
    model: mujoco.MjModel,
    topology,
    device: str,
    prefix: str,
    qpos: np.ndarray,
    qvel: np.ndarray,
    qacc: np.ndarray,
) -> dict:
    """Compare NPU FP64 operators with native MuJoCo at identical states."""
    from q1_ascend.physics.fp64_rnea import (
        fk_fp64_npu,
        mass_matrix_fp64_npu,
        rnea_fp64_npu,
    )
    from q1_ascend.physics.reference import (
        batched_fk_mujoco,
        mass_matrix_mujoco,
        rnea_mujoco,
    )

    qp = torch.from_numpy(qpos).to(device=device, dtype=torch.float64)
    qv = torch.from_numpy(qvel).to(device=device, dtype=torch.float64)
    qa = torch.from_numpy(qacc).to(device=device, dtype=torch.float64)
    actual_fk = fk_fp64_npu(qp, topology).cpu().numpy()
    expected_fk = batched_fk_mujoco(model, topology.body_ids, qpos)
    rows = {
        f"{prefix}/fk_pos": _metric(f"{prefix}/fk_pos", actual_fk[..., :3], expected_fk[..., :3]),
        f"{prefix}/fk_quat": _metric(
            f"{prefix}/fk_quat",
            _quat_align(actual_fk[..., 3:], expected_fk[..., 3:]),
            expected_fk[..., 3:],
        ),
        f"{prefix}/rnea": _metric(
            f"{prefix}/rnea",
            rnea_fp64_npu(qp, qv, qa[:, :, None], topology).cpu().numpy()[:, :, 0],
            rnea_mujoco(model, qpos, qvel, qacc),
        ),
        f"{prefix}/mass": _metric(
            f"{prefix}/mass",
            mass_matrix_fp64_npu(qp, topology).cpu().numpy(),
            mass_matrix_mujoco(model, qpos),
        ),
    }
    return rows


def run_d1(pack: Path, policy: torch.nn.Module, device: str, xml: Path = DEFAULT_XML) -> dict:
    from q1_ascend.kernels.ppo_ops import gae_advantages

    with np.load(pack / "d1_op_isolated.npz", allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
    rows = {}
    with torch.inference_mode():
        for batch in BATCHES:
            obs = torch.from_numpy(data[f"batch_{batch}_input"]).to(device)
            actual = policy(obs).cpu().numpy()
            rows[f"policy_b{batch}_vs_cpu"] = _metric(
                f"policy_b{batch}_vs_cpu", actual, data[f"batch_{batch}_cpu"]
            )
            rows[f"policy_b{batch}_vs_cuda"] = _metric(
                f"policy_b{batch}_vs_cuda", actual, data[f"batch_{batch}_cuda"]
            )
        for edge in ("zero", "extreme", "noncontig"):
            obs = torch.from_numpy(data[f"edge_{edge}_input"]).to(device)
            actual = policy(obs).cpu().numpy()
            rows[f"edge_{edge}_vs_cpu"] = _metric(
                f"edge_{edge}_vs_cpu", actual, data[f"edge_{edge}_cpu"]
            )
        gae_inputs = [
            torch.from_numpy(data[name]).to(device)
            for name in ("gae_rewards", "gae_dones", "gae_values", "gae_last_value")
        ]
        adv, ret = gae_advantages(
            *gae_inputs,
            0.99,
            0.95,
            backend="triton" if device.startswith("npu") else "torch",
        )
        rows["gae_adv_vs_cpu"] = _metric("gae_adv_vs_cpu", adv.cpu().numpy(), data["gae_adv_cpu"])
        rows["gae_ret_vs_cpu"] = _metric("gae_ret_vs_cpu", ret.cpu().numpy(), data["gae_ret_cpu"])

    # The frozen pack's reset files are not used: derive a fresh default reset from
    # the pinned XML and generate the native MuJoCo FK/sensors at that same state.
    reset = {
        "status": "BLOCKED",
        "reason": "t1_pinned_xml_invalid",
        "expected_path": str(xml),
        "upstream_sha": UPSTREAM_SHA,
        "xml_sha256": XML_SHA,
        "reset_source": "model.qpos0 with qvel=0 and deterministic nonzero qacc",
        "reset_npz_used": False,
    }
    physics = {}
    if xml.is_file() and _sha256(xml) == XML_SHA:
        model, topology, dimensions = _load_pinned_model(xml)
        native = mujoco.MjData(model)
        native.qpos[:] = model.qpos0
        native.qvel[:] = 0.0
        native.ctrl[:] = 0.0
        mujoco.mj_forward(model, native)
        qpos = np.asarray(model.qpos0, dtype=np.float64)[None].copy()
        qvel = np.zeros((1, model.nv), dtype=np.float64)
        qacc = np.random.default_rng(20261227).normal(scale=0.1, size=qvel.shape)
        with torch.inference_mode():
            physics = _physics_rows(model, topology, device, "reset", qpos, qvel, qacc)
        sensors = native.sensordata.copy()
        sensor_check = {
            "shape": list(sensors.shape),
            "finite": bool(np.isfinite(sensors).all()),
            "pass": sensors.shape == (model.nsensordata,) and bool(np.isfinite(sensors).all()),
            "comparison": "Native MuJoCo reference generated; no NPU sensor operator is claimed.",
        }
        reset.update(
            {
                "status": "PASS" if _all(physics) and sensor_check["pass"] else "FAIL",
                "reason": None,
                "path": str(xml),
                "xml_sha256": _sha256(xml),
                "dimensions": dimensions,
                "sensors": sensor_check,
                "metrics": physics,
            }
        )
    return {
        "pass": _all(rows) and reset["status"] == "PASS",
        "policy_pass": _all(rows),
        "gae_backend": "triton" if device.startswith("npu") else "torch",
        "metrics": rows,
        "reset": reset,
    }


def run_d2(pack: Path, device: str) -> dict:
    from q1_ascend.training.ppo import (
        ActorCritic,
        EmpiricalNormalizer,
        PPOConfig,
        ppo_loss,
    )

    with np.load(pack / "d2_ppo_short_update.npz", allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
    init_state = {
        name.removeprefix("init_parameter_"): torch.from_numpy(value).to(device)
        for name, value in data.items()
        if name.startswith("init_parameter_")
    }
    rows = {}
    cfg = PPOConfig()
    with torch.enable_grad():
        for opt_name, opt_cls in (("sgd", torch.optim.SGD), ("adam", torch.optim.Adam)):
            net = ActorCritic(OBS_DIM, ACT_DIM).to(device)
            net.load_state_dict(init_state)
            optimizer = opt_cls(net.parameters(), lr=1e-3)
            for step in range(3):
                tensors = [
                    torch.from_numpy(data[f"step_{step}_{name}"]).to(device)
                    for name in ("obs", "actions", "old_logp", "advantages", "returns", "old_values")
                ]
                loss, _ = ppo_loss(net, *tensors, cfg)
                optimizer.zero_grad()
                loss.backward()
                for name, parameter in net.named_parameters():
                    key = f"{opt_name}_step_{step}_gradient_{name}"
                    rows[key] = _metric(key, parameter.grad.detach().cpu().numpy(), data[key])
                optimizer.step()
                for name, parameter in net.named_parameters():
                    key = f"{opt_name}_step_{step}_parameter_{name}"
                    rows[key] = _metric(key, parameter.detach().cpu().numpy(), data[key])
                loss_key = f"{opt_name}_step_{step}_loss_cpu"
                rows[loss_key] = _metric(loss_key, loss.detach().cpu().numpy().reshape(1), data[loss_key])
    normalizer = EmpiricalNormalizer(OBS_DIM, device=device)
    normalizer.update_local(torch.from_numpy(data["welford_xa"]).to(device))
    normalizer.update_local(torch.from_numpy(data["welford_xb"]).to(device))
    normalizer._merge_global(normalizer._local_count, normalizer._local_mean, normalizer._local_m2)
    rows["welford_mean"] = _metric("welford_mean", normalizer.mean.cpu().numpy(), data["welford_ref_mean"])
    rows["welford_var"] = _metric("welford_var", normalizer.var.cpu().numpy(), data["welford_ref_var"])
    return {"pass": _all(rows), "metrics": rows}


def run_d3_d4(pack: Path, device: str = "npu:0", xml: Path = DEFAULT_XML) -> dict:
    regimes = {
        "t1_quadruped_stand": ("zero", "pd_hold"),
        "t1_wheel_drive": ("wheel_spin",),
        "t1_mode_transition_adversarial": ("adversarial",),
    }
    backends = ("warp_cuda", "warp_cpu", "native_mujoco")
    pairs = (("warp_cuda", "warp_cpu"), ("warp_cpu", "native_mujoco"), ("warp_cuda", "native_mujoco"))
    frames = (0, 19, 99, 199, 499)
    divergence_rows = {}
    for regime, modes in regimes.items():
        for mode in modes:
            states = {}
            for backend in backends:
                path = pack / "dynamics" / regime / f"{mode}_{backend}_500.npz"
                with np.load(path, allow_pickle=False) as archive:
                    states[backend] = (
                        np.stack([archive["qpos"][frame] for frame in frames]).astype(np.float64),
                        np.stack([archive["qvel"][frame] for frame in frames]).astype(np.float64),
                    )
            for left, right in pairs:
                key = f"{regime}/{mode}/{left}_vs_{right}"
                divergence_rows[key] = {
                    "qpos": _metric(f"{key}/qpos", states[left][0], states[right][0]),
                    "qvel": _metric(f"{key}/qvel", states[left][1], states[right][1]),
                    "note": "Cross-backend trajectory divergence is reported, not attributed to NPU operator error.",
                }
    result = {
        "pass": False,
        "status": "BLOCKED",
        "reason": "t1_pinned_xml_invalid",
        "expected_path": str(xml),
        "upstream_sha": UPSTREAM_SHA,
        "xml_sha256": XML_SHA,
        "cross_backend_divergence": divergence_rows,
        "frames": list(frames),
        "metrics": {},
    }
    if not xml.is_file() or _sha256(xml) != XML_SHA:
        return result
    model, topology, dimensions = _load_pinned_model(xml)
    rows = {}
    with torch.inference_mode():
        for regime, modes in regimes.items():
            for mode in modes:
                states = {}
                for backend in backends:
                    path = pack / "dynamics" / regime / f"{mode}_{backend}_500.npz"
                    with np.load(path, allow_pickle=False) as archive:
                        states[backend] = (
                            np.stack([archive["qpos"][frame] for frame in frames]).astype(np.float64),
                            np.stack([archive["qvel"][frame] for frame in frames]).astype(np.float64),
                        )
                _qpos, qvel = states["native_mujoco"]
                # Same generated acceleration for every backend and frozen frame.
                qacc = np.random.default_rng(499).normal(scale=0.1, size=qvel.shape)
                for backend in backends:
                    rows.update(
                        _physics_rows(
                            model,
                            topology,
                            device,
                            f"{regime}/{mode}/{backend}",
                            states[backend][0],
                            states[backend][1],
                            qacc,
                        )
                    )
    result.update(
        {
            "pass": _all(rows),
            "status": "PASS" if _all(rows) else "FAIL",
            "reason": None,
            "path": str(xml),
            "xml_sha256": _sha256(xml),
            "dimensions": dimensions,
            "metrics": rows,
            "same_state_reference": "Native MuJoCo RNEA/CRBA/FK at each backend's frozen qpos/qvel and a shared deterministic qacc.",
        }
    )
    return result


def run_d5(pack: Path, policy: torch.nn.Module, device: str) -> dict:
    with np.load(pack / "d5_onnx_export.npz", allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
    session = ort.InferenceSession(str(pack / "policy.onnx"), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    rows = {}
    with torch.inference_mode():
        for batch in BATCHES:
            obs = data[f"b{batch}_input"]
            npu = policy(torch.from_numpy(obs).to(device)).cpu().numpy()
            cpu = data[f"b{batch}_torch_cpu"]
            ort_cpu = session.run([session.get_outputs()[0].name], {input_name: obs})[0]
            rows[f"b{batch}_npu_vs_torch_cpu"] = _metric(f"b{batch}_npu_vs_torch_cpu", npu, cpu)
            rows[f"b{batch}_npu_vs_ort_cpu"] = _metric(f"b{batch}_npu_vs_ort_cpu", npu, ort_cpu)
            rows[f"b{batch}_ort_cpu_vs_golden"] = _metric(
                f"b{batch}_ort_cpu_vs_golden", ort_cpu, data[f"b{batch}_CPUExecutionProvider"]
            )
    return {"pass": _all(rows), "metrics": rows, "npu_provider_claimed": False}


def _validate_s08_report(report_path: Path | None) -> dict:
    if report_path is None:
        return {"status": "BLOCKED", "reason": "t1_s08_report_not_supplied", "pass": False}
    try:
        report = json.loads(report_path.read_text())
        throughput = float(report["hybrid"]["env_steps_per_sec"])
        report_xml = Path(report.get("xml", ""))
        valid = (
            report.get("schema") == "t1-npu-s08-v1"
            and report.get("status") == "PASS"
            and report.get("pass") is True
            and report.get("upstream_sha") == UPSTREAM_SHA
            and report.get("xml_sha256") == XML_SHA
            and report_xml.is_file()
            and _sha256(report_xml) == XML_SHA
            and report.get("num_envs") == 2304
            and report.get("policy_device", "").startswith("npu:")
            and report.get("native_backend") == "mujoco_mj_step_per_env"
            and bool(np.isfinite(throughput))
            and throughput > 0
        )
        return {
            "status": "PASS" if valid else "FAIL",
            "reason": "valid_measured_report" if valid else "t1_s08_report_invalid",
            "pass": valid,
            "path": str(report_path),
            "env_steps_per_sec": throughput,
            "report": report,
        }
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {"status": "BLOCKED", "reason": f"t1_s08_report_unreadable: {exc}", "pass": False}


def run_d6(pack: Path, policy: torch.nn.Module, device: str, s08_report: Path | None = None) -> dict:
    golden = json.loads((pack / "d6_invariants_and_s08_perf.json").read_text())
    with np.load(pack / "d1_op_isolated.npz", allow_pickle=False) as archive:
        batch1 = archive["batch_1_input"]
        batch64 = archive["batch_64_input"]
    with torch.inference_mode():
        actual1 = policy(torch.from_numpy(batch1).to(device)).cpu().numpy()
        actual64 = policy(torch.from_numpy(batch64).to(device)).cpu().numpy()
    baseline = golden["s08_gpu_throughput"]["env_sweep"]["4096"]["env_steps_per_sec"]
    rows = {
        "d1_all_finite": {"pass": bool(golden["d6_invariants"]["d1_all_finite"])},
        "batch1_vs_batch64_slice": _metric("batch1_vs_batch64_slice", actual1, actual64[:1]),
        "s08_gpu_baseline_preserved": {
            "pass": abs(baseline - 12877.883846504259) < 1e-6,
            "env_steps_per_sec": baseline,
        },
    }
    s08 = _validate_s08_report(s08_report)
    rows["npu_s08_report"] = {"pass": s08["pass"]}
    invariants_pass = _all({key: row for key, row in rows.items() if key != "npu_s08_report"})
    return {
        "pass": invariants_pass and s08["pass"],
        "invariants_pass": invariants_pass,
        "metrics": rows,
        "npu_s08_status": s08["status"],
        "npu_s08_reason": s08["reason"],
        "npu_s08": s08,
    }


def run(args) -> dict:
    sys.path.insert(0, str(REPO / "ascend/src"))
    pack = args.pack.resolve()
    _verify_pack(pack)
    xml = args.xml or Path(os.environ.get("T1_XML", str(args.t1_urdf / "xml/T1-V2.xml")))
    policy = _load_policy(pack / "checkpoint.pt", args.device)
    result = {
        "schema": "t1-goldenpack-npu-alignment-v2",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "device": args.device,
        "pack": str(pack),
        "mc_repo": str(args.mc_repo),
        "t1_urdf": str(args.t1_urdf),
        "xml": str(xml),
        "D1": run_d1(pack, policy, args.device, xml),
        "D2": run_d2(pack, args.device),
        "D3_D4": run_d3_d4(pack, args.device, xml),
        "D5": run_d5(pack, policy, args.device),
        "D6_S08": run_d6(pack, policy, args.device, args.s08_report),
        "non_claims": [
            "T1 obs_dim remains None in embodiments/t1.py; 58 is inferred only from this GoldenPack checkpoint.",
            "No full NPU T1 contact/constraint physics is claimed.",
            "No ONNX NPU provider is claimed.",
            "T1 NPU S08 uses native MuJoCo mj_step per env with explicit host/NPU policy boundaries; it is not full NPU simulation.",
            "Booster T1 assets are never substituted for the pinned Qyro T1-V2 model.",
        ],
    }
    result["overall_pass"] = all(result[name]["pass"] for name in ("D1", "D2", "D3_D4", "D5", "D6_S08"))
    output = args.output / "summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--mc-repo", type=Path, default=DEFAULT_MC_REPO)
    parser.add_argument("--t1-urdf", type=Path, default=DEFAULT_T1_URDF)
    parser.add_argument("--xml", type=Path, default=None)
    parser.add_argument("--s08-report", type=Path, default=None)
    args = parser.parse_args()
    result = run(args)
    print(json.dumps({name: result[name]["pass"] for name in ("D1", "D2", "D3_D4", "D5", "D6_S08")} | {"overall_pass": result["overall_pass"]}, indent=2))
    if not result["overall_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
