"""Offline NPU alignment against the frozen Q1 6D GoldenPack."""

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
VARIANTS = {
    "trained": {"checkpoint": "checkpoint.pt", "key_prefix": "", "onnx": "policy.onnx"},
    "random_init": {
        "checkpoint": "init_checkpoint.pt",
        "key_prefix": "init_",
        "onnx": "policy_init.onnx",
    },
}


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False))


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


def _quat_align(actual: np.ndarray, expected: np.ndarray) -> np.ndarray:
    flip = np.sum(actual * expected, axis=-1, keepdims=True) < 0
    return np.where(flip, -actual, actual)


def _ort_inputs(session: ort.InferenceSession, batch: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed + batch)
    type_map = {
        "tensor(float)": np.float32,
        "tensor(float16)": np.float16,
        "tensor(double)": np.float64,
        "tensor(int64)": np.int64,
        "tensor(int32)": np.int32,
    }
    feed: dict[str, np.ndarray] = {}
    for inp in session.get_inputs():
        dtype = type_map.get(inp.type, np.float32)
        shape = [
            batch if i == 0 and (isinstance(dim, str) or dim is None) else (int(dim) if isinstance(dim, int) and dim > 0 else 1)
            for i, dim in enumerate(inp.shape)
        ]
        if np.issubdtype(dtype, np.floating):
            feed[inp.name] = rng.standard_normal(shape).astype(dtype)
        else:
            feed[inp.name] = np.zeros(shape, dtype=dtype)
    return feed


def run_d1(pack: Path, policies: dict[str, torch.nn.Module], device: str) -> dict:
    from q1_ascend.envs.q1_model import build_q1_model
    from q1_ascend.kernels.ppo_ops import gae_advantages
    from q1_ascend.physics.dynamics import jacobian_npu, mass_matrix_npu, rnea_npu
    from q1_ascend.physics.operators import batched_fk_npu
    from q1_ascend.physics.reference import (
        jacobian_mujoco,
        mass_matrix_mujoco,
        rnea_mujoco,
    )
    from q1_ascend.physics.topology import Q1Topology

    with np.load(pack / "d1_op_isolated.npz", allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
    rows = {}
    with torch.inference_mode():
        for variant, policy in policies.items():
            prefix = VARIANTS[variant]["key_prefix"]
            for batch in BATCHES:
                obs = torch.from_numpy(data[f"{prefix}batch_{batch}_input"]).to(device)
                actual = policy(obs).cpu().numpy()
                key = f"{variant}/policy_b{batch}"
                rows[f"{key}_vs_cpu"] = _metric(f"{key}_vs_cpu", actual, data[f"{prefix}batch_{batch}_cpu"])
                rows[f"{key}_vs_cuda"] = _metric(f"{key}_vs_cuda", actual, data[f"{prefix}batch_{batch}_cuda"])
            for edge in ("zero", "extreme", "noncontig"):
                obs = torch.from_numpy(data[f"{prefix}edge_{edge}_input"]).to(device)
                actual = policy(obs).cpu().numpy()
                key = f"{variant}/edge_{edge}"
                rows[f"{key}_vs_cpu"] = _metric(f"{key}_vs_cpu", actual, data[f"{prefix}edge_{edge}_cpu"])
        gae_inputs = [
            torch.from_numpy(data[name]).to(device)
            for name in ("gae_rewards", "gae_dones", "gae_values", "gae_last_value")
        ]
        adv, ret = gae_advantages(*gae_inputs, 0.99, 0.95, backend="triton")
        rows["gae_adv_vs_cpu"] = _metric("gae_adv_vs_cpu", adv.cpu().numpy(), data["gae_adv_cpu"])
        rows["gae_ret_vs_cpu"] = _metric("gae_ret_vs_cpu", ret.cpu().numpy(), data["gae_ret_cpu"])

    xml = Path(os.environ["Q1_XML"])
    model = build_q1_model(str(xml))
    terrain_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "terrain")
    body_ids = tuple(i for i in range(1, model.nbody) if i != terrain_id)
    topology = Q1Topology.from_model(model, body_ids)
    with np.load(pack / "reset_native_mujoco.npz", allow_pickle=False) as archive:
        qpos = archive["qpos"][0].astype(np.float32)
        qvel = archive["qvel"][0].astype(np.float32)
        qacc = archive["qacc"][0].astype(np.float32)
        robot_xpos = archive["robot_xpos"][0]
        robot_xquat = archive["robot_xquat"][0]
    qp = torch.from_numpy(qpos[None]).to(device)
    qv = torch.from_numpy(qvel[None]).to(device)
    qa = torch.from_numpy(qacc[None]).to(device)
    fk = batched_fk_npu(qp, topology).cpu().numpy()[0]
    rows["reset_fk_pos"] = _metric("reset_fk_pos", fk[:, :3], robot_xpos)
    rows["reset_fk_quat"] = _metric("reset_fk_quat", _quat_align(fk[:, 3:], robot_xquat), robot_xquat)
    rows["reset_rnea"] = _metric(
        "reset_rnea",
        rnea_npu(qp, qv, qa, topology).cpu().numpy()[0],
        rnea_mujoco(model, qpos[None], qvel[None], qacc[None])[0],
    )
    rows["reset_mass"] = _metric(
        "reset_mass",
        mass_matrix_npu(qp, topology).cpu().numpy()[0],
        mass_matrix_mujoco(model, qpos[None])[0],
    )
    jacp, jacr = jacobian_npu(qp, topology)
    ref_jacp, ref_jacr = jacobian_mujoco(model, body_ids, qpos[None])
    rows["reset_jacp"] = _metric("reset_jacp", jacp.cpu().numpy()[0], ref_jacp[0])
    rows["reset_jacr"] = _metric("reset_jacr", jacr.cpu().numpy()[0], ref_jacr[0])
    return {"pass": _all(rows), "metrics": rows}


def run_d2(pack: Path, device: str) -> dict:
    from q1_ascend.training.ppo import (
        ActorCritic,
        EmpiricalNormalizer,
        PPOConfig,
        ppo_loss,
    )

    with np.load(pack / "d2_ppo_short_update.npz", allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
    rows = {}
    cfg = PPOConfig()
    variants = (
        ("random_init", "init_parameter_", ""),
        ("trained_init", "trained_init_parameter_", "trained_"),
    )
    with torch.enable_grad():
        for variant, init_prefix, golden_prefix in variants:
            init_state = {
                name.removeprefix(init_prefix): torch.from_numpy(value).to(device)
                for name, value in data.items()
                if name.startswith(init_prefix)
            }
            for opt_name, opt_cls in (("sgd", torch.optim.SGD), ("adam", torch.optim.Adam)):
                net = ActorCritic(119, 22).to(device)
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
                        key = f"{variant}/{opt_name}/step_{step}/gradient/{name}"
                        golden_key = f"{golden_prefix}{opt_name}_step_{step}_gradient_{name}"
                        rows[key] = _metric(key, parameter.grad.detach().cpu().numpy(), data[golden_key])
                    optimizer.step()
                    for name, parameter in net.named_parameters():
                        key = f"{variant}/{opt_name}/step_{step}/parameter/{name}"
                        golden_key = f"{golden_prefix}{opt_name}_step_{step}_parameter_{name}"
                        rows[key] = _metric(key, parameter.detach().cpu().numpy(), data[golden_key])
                    loss_key = f"{variant}/{opt_name}/step_{step}/loss_cpu"
                    golden_key = f"{golden_prefix}{opt_name}_step_{step}_loss_cpu"
                    rows[loss_key] = _metric(loss_key, loss.detach().cpu().numpy().reshape(1), data[golden_key])

    normalizer = EmpiricalNormalizer(119, device=device)
    normalizer.update_local(torch.from_numpy(data["welford_xa"]).to(device))
    normalizer.update_local(torch.from_numpy(data["welford_xb"]).to(device))
    normalizer._merge_global(normalizer._local_count, normalizer._local_mean, normalizer._local_m2)
    rows["welford_mean"] = _metric("welford_mean", normalizer.mean.cpu().numpy(), data["welford_ref_mean"])
    rows["welford_var"] = _metric("welford_var", normalizer.var.cpu().numpy(), data["welford_ref_var"])
    return {"pass": _all(rows), "metrics": rows}


def run_d3_d4(
    pack: Path,
    policies: dict[str, torch.nn.Module],
    cpu_policies: dict[str, torch.nn.Module],
    device: str,
) -> dict:
    from q1_ascend.envs.q1_model import build_q1_model
    from q1_ascend.physics.dynamics import jacobian_npu
    from q1_ascend.physics.fp64_rnea import mass_matrix_fp64_npu, rnea_fp64_npu
    from q1_ascend.physics.operators import batched_fk_npu
    from q1_ascend.physics.reference import (
        batched_fk_mujoco,
        jacobian_mujoco,
        mass_matrix_mujoco,
        rnea_mujoco,
    )
    from q1_ascend.physics.topology import Q1Topology

    xml = Path(os.environ["Q1_XML"])
    model = build_q1_model(str(xml))
    terrain_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "terrain")
    body_ids = tuple(i for i in range(1, model.nbody) if i != terrain_id)
    topology = Q1Topology.from_model(model, body_ids)
    regimes = {
        "q1_getUp": ("zero", "script", "policy_init", "policy"),
        "q1_lie": ("zero", "script", "policy"),
        "q1_getUp_adversarial_ood": ("adversarial",),
    }
    backends = ("warp_cuda", "warp_cpu", "native_mujoco")
    frames = (0, 19, 99, 199, 499)
    operator_rows = {}
    action_rows = {}
    action_diagnostics = {}
    capture_rows = {}
    divergence_rows = {}
    for regime, modes in regimes.items():
        for mode in modes:
            backend_states = {}
            for backend in backends:
                path = pack / "dynamics" / regime / f"{mode}_{backend}_500.npz"
                with np.load(path, allow_pickle=False) as archive:
                    qpos = np.stack([archive["qpos"][frame, 0] for frame in frames]).astype(np.float32)
                    qvel = np.stack([archive["qvel"][frame, 0] for frame in frames]).astype(np.float32)
                    qacc = np.stack([archive["qacc"][frame, 0] for frame in frames]).astype(np.float32)
                    robot_xpos = np.stack([archive["robot_xpos"][frame, 0] for frame in frames])
                    robot_xquat = np.stack([archive["robot_xquat"][frame, 0] for frame in frames])
                    done = archive["done"][:, 0]
                    done_indices = np.flatnonzero(done)
                    first_done = int(done_indices[0]) if done_indices.size else 500
                    policy_frames = tuple(frame for frame in (1, 5, 19, 99, 199, 499) if frame - 1 < first_done)
                    policy_obs = np.stack([archive["obs"][frame - 1, 0] for frame in policy_frames]).astype(np.float32)
                    policy_action = np.stack([archive["action"][frame, 0] for frame in policy_frames]).astype(np.float32)
                    script_recorded_action = np.stack([archive["action"][frame, 0] for frame in frames]).astype(np.float32)
                backend_states[backend] = (qpos, qvel, qacc, robot_xpos, robot_xquat)
                qp = torch.from_numpy(qpos).to(device)
                qp64 = torch.from_numpy(qpos.astype(np.float64)).to(device)
                qv64 = torch.from_numpy(qvel.astype(np.float64)).to(device)
                qa64 = torch.from_numpy(qacc.astype(np.float64)).to(device)
                fk = batched_fk_npu(qp, topology).cpu().numpy()
                fk_ref = batched_fk_mujoco(model, body_ids, qpos)
                prefix = f"{regime}/{mode}/{backend}"
                operator_rows[f"{prefix}/fk_pos"] = _metric(f"{prefix}/fk_pos", fk[:, :, :3], fk_ref[:, :, :3])
                operator_rows[f"{prefix}/fk_quat"] = _metric(
                    f"{prefix}/fk_quat",
                    _quat_align(fk[:, :, 3:], fk_ref[:, :, 3:]),
                    fk_ref[:, :, 3:],
                )
                rnea = rnea_fp64_npu(qp64, qv64, qa64[:, :, None], topology)[:, :, 0].cpu().numpy()
                operator_rows[f"{prefix}/rnea"] = _metric(
                    f"{prefix}/rnea", rnea, rnea_mujoco(model, qpos, qvel, qacc)
                )
                mass = mass_matrix_fp64_npu(qp64, topology).cpu().numpy()
                operator_rows[f"{prefix}/mass"] = _metric(f"{prefix}/mass", mass, mass_matrix_mujoco(model, qpos))
                capture_rows[f"{prefix}/fk_pos"] = _metric(f"{prefix}/fk_pos", fk_ref[:, :, :3], robot_xpos)
                capture_rows[f"{prefix}/fk_quat"] = _metric(
                    f"{prefix}/fk_quat",
                    _quat_align(fk_ref[:, :, 3:], robot_xquat),
                    robot_xquat,
                )
                jacp, jacr = jacobian_npu(qp, topology)
                ref_jacp, ref_jacr = jacobian_mujoco(model, body_ids, qpos)
                operator_rows[f"{prefix}/jacp"] = _metric(f"{prefix}/jacp", jacp.cpu().numpy(), ref_jacp)
                operator_rows[f"{prefix}/jacr"] = _metric(f"{prefix}/jacr", jacr.cpu().numpy(), ref_jacr)
                if mode in ("policy", "policy_init"):
                    variant = "trained" if mode == "policy" else "random_init"
                    with torch.inference_mode():
                        actual_action = policies[variant](torch.from_numpy(policy_obs).to(device)).cpu().numpy()
                        cpu_action = cpu_policies[variant](torch.from_numpy(policy_obs)).numpy()
                    action_rows[f"{prefix}/npu_vs_cpu_policy_action"] = _metric(
                        f"{prefix}/npu_vs_cpu_policy_action", actual_action, cpu_action
                    )
                    action_diagnostics[f"{prefix}/recorded_gpu_vs_cpu_policy_action"] = _metric(
                        f"{prefix}/recorded_gpu_vs_cpu_policy_action", cpu_action, policy_action
                    )
                elif mode == "script":
                    t = np.asarray(frames, dtype=np.float32)[:, None]
                    j = np.arange(22, dtype=np.float32)[None]
                    script_action = (0.15 * np.sin(0.07 * t + 0.31 * j) + 0.03 * np.cos(0.13 * t - 0.17 * j)).astype(np.float32)
                    action_rows[f"{prefix}/smooth_open_loop_action"] = _metric(
                        f"{prefix}/smooth_open_loop_action", script_action, script_recorded_action
                    )
            for left, right in (("warp_cuda", "warp_cpu"), ("warp_cpu", "native_mujoco")):
                key = f"{regime}/{mode}/{left}_vs_{right}"
                divergence_rows[key] = {
                    "reported": True,
                    "qpos": _metric(f"{key}/qpos", backend_states[left][0], backend_states[right][0]),
                    "qvel": _metric(f"{key}/qvel", backend_states[left][1], backend_states[right][1]),
                    "note": "Cross-backend physics divergence is reported, not attributed to NPU operator error.",
                }
    return {
        "pass": _all(operator_rows) and _all(action_rows),
        "operator_metrics": operator_rows,
        "action_metrics": action_rows,
        "action_capture_diagnostics": {
            "gating": False,
            "note": "Recorded GPU actions can differ from CPU re-evaluation after backend/capture timing divergence; NPU policy parity is gated against CPU on identical frozen observations.",
            "metrics": action_diagnostics,
        },
        "capture_kinematics_diagnostics": {
            "gating": False,
            "note": "Native GoldenPack xpos/xquat precede mj_step while qpos is post-step; same-state MuJoCo FK is the NPU oracle.",
            "metrics": capture_rows,
        },
        "cross_backend_divergence": divergence_rows,
        "frames": list(frames),
    }


def _official_onnx_candidates(official: Path, mc_repo: Path | None = None) -> dict[str, Path]:
    mc_repo = mc_repo or Path(os.environ.get("Q1_MC_REPO", "/root/mc_framework_q1"))
    return {
        "q1_getUp_os": official / "logs/rsl_rl/q1_tracking/2026-10-10_17-46-17/q1_getUp_os.onnx",
        "q1_tracking_20261010": official / "logs/rsl_rl/q1_tracking/2026-10-10_17-46-17/2026-10-10_17-46-17.onnx",
        "q1_getUp_v4_0": mc_repo / "examples/configs/assets/rl_models/q1_getUp_v4.0_20260708.onnx",
        "q1_lie_v1_1": mc_repo / "examples/configs/assets/rl_models/q1_lie_v1.1_20260709.onnx",
    }


def run_d5(pack: Path, policies: dict[str, torch.nn.Module], official: Path, device: str, mc_repo: Path | None = None) -> dict:
    with np.load(pack / "d5_onnx_export.npz", allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
    manifest = json.loads((pack / "manifest.json").read_text())
    suite_meta = manifest["summaries"]["d5"]["official_onnx_suite"]
    with np.load(pack / "d5_official_onnx_suite.npz", allow_pickle=False) as archive:
        suite = {name: archive[name] for name in archive.files}
    rows = {}
    with torch.inference_mode():
        for variant, policy in policies.items():
            prefix = VARIANTS[variant]["key_prefix"]
            session = ort.InferenceSession(str(pack / VARIANTS[variant]["onnx"]), providers=["CPUExecutionProvider"])
            input_name = session.get_inputs()[0].name
            for batch in BATCHES:
                obs = data[f"{prefix}b{batch}_input"]
                npu = policy(torch.from_numpy(obs).to(device)).cpu().numpy()
                cpu = data[f"{prefix}b{batch}_torch_cpu"]
                ort_cpu = session.run([session.get_outputs()[0].name], {input_name: obs})[0]
                key = f"{variant}/b{batch}"
                rows[f"{key}_npu_vs_torch_cpu"] = _metric(f"{key}_npu_vs_torch_cpu", npu, cpu)
                rows[f"{key}_npu_vs_ort_cpu"] = _metric(f"{key}_npu_vs_ort_cpu", npu, ort_cpu)
                rows[f"{key}_ort_cpu_vs_golden"] = _metric(
                    f"{key}_ort_cpu_vs_golden", ort_cpu, data[f"{prefix}b{batch}_CPUExecutionProvider"]
                )

    official_rows = {}
    for name, path in _official_onnx_candidates(official, mc_repo).items():
        key = f"official/{name}"
        meta = suite_meta[name]
        if not path.exists():
            official_rows[key] = {
                "pass": False,
                "reason": "model_missing",
                "expected_path": str(path),
                "expected_sha256": meta["sha256"],
            }
            continue
        actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual_sha != meta["sha256"]:
            official_rows[key] = {
                "pass": False,
                "reason": "sha256_mismatch",
                "path": str(path),
                "expected_sha256": meta["sha256"],
                "actual_sha256": actual_sha,
            }
            continue
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        feed = _ort_inputs(session, 1, 842)
        actual = session.run([session.get_outputs()[0].name], feed)[0]
        official_rows[f"{key}/ort_cpu_vs_golden_cpu"] = _metric(
            f"{key}/ort_cpu_vs_golden_cpu", actual, suite[f"{name}_b1_cpu"]
        )
        official_rows[f"{key}/ort_cpu_vs_golden_cuda"] = _metric(
            f"{key}/ort_cpu_vs_golden_cuda", actual, suite[f"{name}_b1_cuda"]
        )
    return {
        "pass": _all(rows) and _all(official_rows),
        "core_pass": _all(rows),
        "metrics": rows,
        "official_onnx_metrics": official_rows,
        "npu_provider_claimed": False,
    }


def run_d6(pack: Path, policies: dict[str, torch.nn.Module], device: str) -> dict:
    golden = json.loads((pack / "d6_invariants_and_s08_perf.json").read_text())
    with np.load(pack / "d1_op_isolated.npz", allow_pickle=False) as archive:
        inputs = {
            variant: (
                archive[f"{VARIANTS[variant]['key_prefix']}batch_1_input"],
                archive[f"{VARIANTS[variant]['key_prefix']}batch_64_input"],
            )
            for variant in policies
        }
    rows = {"d1_all_finite": {"pass": bool(golden["d6_invariants"]["d1_all_finite"])}}
    with torch.inference_mode():
        for variant, policy in policies.items():
            batch1, batch64 = inputs[variant]
            actual1 = policy(torch.from_numpy(batch1).to(device)).cpu().numpy()
            actual64 = policy(torch.from_numpy(batch64).to(device)).cpu().numpy()
            rows[f"{variant}/batch1_vs_batch64_slice"] = _metric(
                f"{variant}/batch1_vs_batch64_slice", actual1, actual64[:1]
            )
    baseline = golden["s08_gpu_throughput"]["env_sweep"]["4096"]["env_steps_per_sec"]
    rows["s08_gpu_baseline_preserved"] = {
        "pass": abs(baseline - 91747.38035407194) < 1e-6,
        "env_steps_per_sec": baseline,
    }
    return {"pass": _all(rows), "metrics": rows, "npu_s08_status": "measured_separately_in_l4"}


def run(args) -> dict:
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "ascend/src"))
    from benchmark.gpu_precision import load_official_policy

    pack = args.pack.resolve()
    policies = {
        variant: load_official_policy(str(pack / meta["checkpoint"]), args.device).eval()
        for variant, meta in VARIANTS.items()
    }
    cpu_policies = {
        variant: load_official_policy(str(pack / meta["checkpoint"]), "cpu").eval()
        for variant, meta in VARIANTS.items()
    }
    result = {
        "schema": "q1-goldenpack-npu-alignment-v2",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "device": args.device,
        "pack": str(pack),
        "D1": run_d1(pack, policies, args.device),
        "D2": run_d2(pack, args.device),
        "D3_D4": run_d3_d4(pack, policies, cpu_policies, args.device),
        "D5": run_d5(pack, policies, args.official.resolve(), args.device, args.mc_repo.resolve()),
        "D6_S08": run_d6(pack, policies, args.device),
        "non_claims": [
            "D3/D4 NPU checks are operator and policy-action parity on frozen backend states, not full NPU contact dynamics.",
            "Cross-backend trajectory divergence is reported separately and is not NPU error.",
            "No ONNX NPU provider is claimed; D5 uses Torch NPU and ORT CPUExecutionProvider.",
            "Missing official ONNX files are explicit D5 blockers and are never replaced by other models.",
        ],
    }
    result["overall_pass"] = all(result[name]["pass"] for name in ("D1", "D2", "D3_D4", "D5", "D6_S08"))
    _write(args.output / "summary.json", result)
    return result


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, default=repo / "golden_packs/q1/c03c9c76358d2a75c425200f4cef80fd4f02e8a6")
    parser.add_argument("--official", type=Path, default=Path("/workspace/q1/repos/primebot_rl_mjlab"))
    parser.add_argument("--mc-repo", type=Path, default=Path(os.environ.get("Q1_MC_REPO", "/root/mc_framework_q1")))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="npu:0")
    args = parser.parse_args()
    os.environ.setdefault("Q1_XML", str(args.official / "src/assets/robots/q1_v3/xml/q1_v3_mc_without_scene.xml"))
    os.environ.setdefault("Q1_MOTION", str(args.official / "src/assets/motions/q1/q1_getUp.npz"))
    args.output.mkdir(parents=True, exist_ok=True)
    result = run(args)
    print(json.dumps({name: result[name]["pass"] for name in ("D1", "D2", "D3_D4", "D5", "D6_S08")} | {"overall_pass": result["overall_pass"]}, indent=2))
    if not result["overall_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
