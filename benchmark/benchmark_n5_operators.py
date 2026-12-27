"""N5 SC-03: real Ascend 910B physics/RL operator benchmark.

Q1 FP32 Triton kernels are kept separate from the topology-generic eager FP64
Torch/NPU path used for T1. Unsupported fused T1 operators are recorded, never
silently replaced or labelled as fused. Timings include warmup and a device
synchronization on every measured iteration; CPU references are outside timing.
"""

# ruff: noqa: B023 - timing lambdas execute synchronously within their loop iteration

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import mujoco
import numpy as np
import torch

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

REPO = Path(__file__).resolve().parents[1]
BATCHES = (64, 256, 1024, 2304, 4096)
Q1_PACK = REPO / "golden_packs/q1/c03c9c76358d2a75c425200f4cef80fd4f02e8a6"
T1_PACK = REPO / "golden_packs/t1/fcf05c563dc6fad857f4c6f15acc1864de0214fc"
T1_XML_SHA256 = "9428d55a868705afea1d8638a9c310ea71d14d167caef5bf14bc0db577c89267"
STEPS = 24


def metric(actual, expected, atol=1e-5, rtol=1e-2):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape:
        return {"pass": False, "reason": "shape_mismatch", "actual": list(actual.shape), "expected": list(expected.shape)}
    if actual.size == 0:
        return {"pass": False, "reason": "empty"}
    diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    tolerance = atol + rtol * np.abs(expected.astype(np.float64))
    failed = ~np.isfinite(diff) | (diff > tolerance)
    return {
        "pass": not bool(failed.any()), "finite": bool(np.isfinite(actual).all()),
        "max_abs": float(diff.max()), "rmse": float(np.sqrt(np.mean(diff**2))),
        "max_scaled_error": float((diff / tolerance).max()),
        "failed_elements": int(failed.sum()), "elements": int(actual.size),
        "atol": atol, "rtol": rtol,
    }


def unsupported(reason):
    return {"status": "UNSUPPORTED", "reason": reason, "pass": None,
            "non_claim": "No timing or precision is reported for this path."}


def timed(function, device, warmup, repeats):
    samples = []
    with torch.inference_mode():
        for _ in range(warmup):
            result = function()
        torch.npu.synchronize(device)
        for _ in range(repeats):
            torch.npu.synchronize(device)
            started = time.perf_counter()
            result = function()
            torch.npu.synchronize(device)
            samples.append((time.perf_counter() - started) * 1000.0)
    return result, {
        "status": "MEASURED", "warmup": warmup, "repeats": repeats,
        "mean_ms": float(np.mean(samples)), "p50_ms": float(np.median(samples)),
        "min_ms": float(np.min(samples)), "max_ms": float(np.max(samples)),
        "samples_ms": samples, "synchronized": True,
        "peak_npu_memory_mib": float(torch.npu.max_memory_allocated(device) / 1024**2),
    }


def integration_torch(qpos, qvel, dt):
    """Generic explicit free-base/hinge integration; a Torch reference, not Triton."""
    result = qpos.clone()
    result[:, :3] += qvel[:, :3] * dt
    omega = qvel[:, 3:6]
    speed = torch.linalg.vector_norm(omega, dim=-1)
    safe = torch.where(speed > 1e-8, speed, torch.ones_like(speed))
    scale = torch.where(speed > 1e-8, torch.sin(speed * dt * 0.5) / safe,
                        torch.full_like(speed, 0.5 * dt))
    dw = torch.cos(speed * dt * 0.5)
    delta = torch.cat((dw[:, None], omega * scale[:, None]), dim=-1)
    a, b = qpos[:, 3:7], delta
    result[:, 3:7] = torch.stack((
        a[:, 0] * b[:, 0] - a[:, 1] * b[:, 1] - a[:, 2] * b[:, 2] - a[:, 3] * b[:, 3],
        a[:, 0] * b[:, 1] + a[:, 1] * b[:, 0] + a[:, 2] * b[:, 3] - a[:, 3] * b[:, 2],
        a[:, 0] * b[:, 2] - a[:, 1] * b[:, 3] + a[:, 2] * b[:, 0] + a[:, 3] * b[:, 1],
        a[:, 0] * b[:, 3] + a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1] + a[:, 3] * b[:, 0],
    ), dim=-1)
    result[:, 3:7] /= torch.linalg.vector_norm(result[:, 3:7], dim=-1, keepdim=True)
    result[:, 7:] += qvel[:, 6:] * dt
    return result


def load_models(args):
    from q1_ascend.envs.q1_model import build_q1_model
    from q1_ascend.physics.topology import Q1Topology

    from benchmark.replay_t1_golden_pack_npu import _load_pinned_model

    q1_xml = args.q1_xml or Path(os.environ.get(
        "Q1_XML", "/workspace/q1/repos/primebot_rl_mjlab/src/assets/robots/q1_v3/xml/q1_v3_mc_without_scene.xml"))
    q1 = build_q1_model(str(q1_xml))
    q1_bodies = tuple(i for i in range(1, q1.nbody) if i != mujoco.mj_name2id(q1, mujoco.mjtObj.mjOBJ_BODY, "terrain"))
    q1_topology = Q1Topology.from_model(q1, q1_bodies)
    t1_xml = args.t1_xml
    if t1_xml is None:
        import hashlib
        raw = args.t1_urdf / "xml/T1-V2.xml"
        if hashlib.sha256(raw.read_bytes()).hexdigest() != T1_XML_SHA256:
            raise ValueError("Pinned T1 XML SHA256 mismatch")
    t1, t1_topology, _ = _load_pinned_model(t1_xml or raw)
    assert (q1.nq, q1.nv) == (29, 28) and (t1.nq, t1.nv) == (21, 20)
    return {"q1": (q1, q1_topology), "t1": (t1, t1_topology)}, {"q1_xml": str(q1_xml), "t1_xml": str(t1_xml or raw), "t1_xml_sha256": T1_XML_SHA256}


def reference_physics(model, topology, qpos, qvel, qacc):
    from q1_ascend.physics.reference import (
        batched_fk_mujoco,
        mass_matrix_mujoco,
        rnea_mujoco,
    )
    qpos = qpos.astype(np.float64)
    return {
        "fk": batched_fk_mujoco(model, topology.body_ids, qpos),
        "rnea": rnea_mujoco(model, qpos, qvel, qacc),
        "mass": mass_matrix_mujoco(model, qpos),
    }


def run_embodiment(name, model, topology, args, device):
    from q1_ascend.kernels.ppo_ops import gae_advantages, gae_torch
    from q1_ascend.physics.fp64_rnea import (
        fk_fp64_npu,
        mass_matrix_fp64_npu,
        rnea_fp64_npu,
    )
    from q1_ascend.physics.reference import explicit_integrate_positions_cpu
    from q1_ascend.training.ppo import EmpiricalNormalizer

    fused = name == "q1"
    if fused:
        from q1_ascend.physics.dynamics import jacobian_npu, mass_matrix_npu, rnea_npu
        from q1_ascend.physics.operators import (
            batched_fk_npu,
            explicit_integrate_positions_npu,
        )
    pack = Q1_PACK if fused else T1_PACK
    trajectory = (pack / ("dynamics/q1_getUp/policy_native_mujoco_500.npz" if fused else
                          "dynamics/t1_quadruped_stand/pd_hold_native_mujoco_500.npz"))
    with np.load(trajectory, allow_pickle=False) as archive:
        pool_qpos = archive["qpos"].reshape(-1, model.nq)
        pool_qvel = archive["qvel"].reshape(-1, model.nv)
        if fused and "qacc" in archive:
            pool_qacc = archive["qacc"].reshape(-1, model.nv)
        else:
            pool_qacc = None
    metrics = {}
    rows = []
    for batch in BATCHES:
        rng = np.random.default_rng(20261227 + batch)
        ids = rng.choice(len(pool_qpos), size=batch, replace=batch > len(pool_qpos))
        qpos = np.ascontiguousarray(pool_qpos[ids])
        qvel = np.ascontiguousarray(pool_qvel[ids] * 0.5)
        qacc = np.ascontiguousarray(pool_qacc[ids] * 0.25 if pool_qacc is not None else
                                     rng.normal(scale=0.2, size=(batch, model.nv)))
        # All batches are sampled from the same frozen D3 pool, with fixed seeds.
        refs = reference_physics(model, topology, qpos, qvel, qacc)
        prefix = f"{name}/b{batch}"
        qp64 = torch.from_numpy(qpos).to(device=device, dtype=torch.float64)
        qv64 = torch.from_numpy(qvel).to(device=device, dtype=torch.float64)
        qa64 = torch.from_numpy(qacc).to(device=device, dtype=torch.float64)
        qp32, qv32, qa32 = qp64.float(), qv64.float(), qa64.float()

        functions = {
            "fk": lambda: fk_fp64_npu(qp64, topology),
            "rnea": lambda: rnea_fp64_npu(qp64, qv64, qa64[:, :, None], topology)[:, :, 0],
            "mass": lambda: mass_matrix_fp64_npu(qp64, topology),
        }
        ref_keys = {"fk": "fk", "rnea": "rnea", "mass": "mass"}
        if fused:
            functions.update({
                "fk_fused_fp32": lambda: batched_fk_npu(qp32, topology),
                "rnea_fused_fp32": lambda: rnea_npu(qp32, qv32, qa32, topology),
                "mass_fused_rnea_fp32": lambda: mass_matrix_npu(qp32, topology),
            })
            ref_keys.update({"fk_fused_fp32": "fk", "rnea_fused_fp32": "rnea", "mass_fused_rnea_fp32": "mass"})
            expected_jacp = np.empty((batch, topology.num_bodies, 3, model.nv))
            expected_jacr = np.empty_like(expected_jacp)
            data = mujoco.MjData(model)
            for i in range(batch):
                data.qpos[:] = qpos[i]
                mujoco.mj_forward(model, data)
                for j, body in enumerate(topology.body_ids):
                    mujoco.mj_jacBody(model, data, expected_jacp[i, j], expected_jacr[i, j], body)
            functions["jacobian_fused_fp32"] = lambda: jacobian_npu(qp32, topology)
            refs.update({"jacobian_fused_fp32": (expected_jacp, expected_jacr)})
        else:
            rows.extend([{"embodiment": name, "batch": batch, "operator": op,
                          "backend": "fused_triton", **unsupported("Existing fused kernels are Q1-hardcoded; T1 uses the generic eager FP64 path.")}
                         for op in ("fk_fused_fp32", "rnea_fused_fp32", "mass_fused_rnea_fp32", "jacobian_fused_fp32", "integration_fused_fp32")])

        for op, function in functions.items():
            output, timing = timed(function, device, args.warmup, args.repeats)
            if op.startswith("jacobian"):
                actual = (output[0].cpu().numpy(), output[1].cpu().numpy())
                expected = refs[op]
                check = {key: metric(a, b) for key, a, b in zip(("jacp", "jacr"), actual, expected)}
                precision = {"pass": all(v["pass"] for v in check.values()), **check}
            else:
                precision = metric(output.cpu().numpy(), refs[ref_keys[op]])
                if op.startswith("fk"):
                    a, b = output.cpu().numpy(), refs[ref_keys[op]]
                    precision["position"] = metric(a[..., :3], b[..., :3])
                    flip = np.sum(a[..., 3:] * b[..., 3:], axis=-1, keepdims=True) < 0
                    precision["quaternion_sign_aligned"] = metric(np.where(flip, -a[..., 3:], a[..., 3:]), b[..., 3:])
                    precision["pass"] = precision["position"]["pass"] and precision["quaternion_sign_aligned"]["pass"]
            metrics[f"{prefix}/{op}"] = precision
            rows.append({"embodiment": name, "batch": batch, "operator": op,
                         "backend": "fused_triton_fp32" if "fused" in op else "generic_eager_torch_npu_fp64",
                         "timing": timing, "precision": precision})
            del output

        # Integration reference is computed on CPU and NPU outputs are compared at full batch.
        qpi, qvi = qp32, qv32
        cpu_integration = explicit_integrate_positions_cpu(qpos, qvel, model.opt.timestep)
        if fused:
            integ = lambda: explicit_integrate_positions_npu(qpi, qvi, model.opt.timestep)
            backend = "fused_triton_fp32"
        else:
            integ = lambda: integration_torch(qp64, qv64, model.opt.timestep)
            backend = "generic_eager_torch_npu_fp64"
        output, timing = timed(integ, device, args.warmup, args.repeats)
        metrics[f"{prefix}/integration"] = metric(output.cpu().numpy(), cpu_integration)
        rows.append({"embodiment": name, "batch": batch, "operator": "integration", "backend": backend,
                     "timing": timing, "precision": metrics[f"{prefix}/integration"]})
        if not fused:
            rows.append({"embodiment": name, "batch": batch, "operator": "integration_fused_fp32",
                         "backend": "fused_triton", **unsupported("The explicit integration kernel is Q1 29/28-hardcoded.")})

        rng = torch.Generator().manual_seed(4100 + batch)
        rewards = torch.randn(STEPS, batch, generator=rng)
        dones = (torch.rand(STEPS, batch, generator=rng) < 0.03).float()
        values = torch.randn(STEPS, batch, generator=rng)
        last = torch.randn(batch, generator=rng)
        ref_adv, ref_ret = gae_torch(rewards, dones, values, last, 0.99, 0.95)
        inputs = [x.to(device) for x in (rewards, dones, values, last)]
        output, timing = timed(lambda: gae_advantages(*inputs, 0.99, 0.95, backend="triton"), device, args.warmup, args.repeats)
        check = {"advantage": metric(output[0].cpu().numpy(), ref_adv.numpy()),
                 "return": metric(output[1].cpu().numpy(), ref_ret.numpy())}
        check["pass"] = all(v["pass"] for v in check.values())
        metrics[f"{prefix}/gae"] = check
        rows.append({"embodiment": name, "batch": batch, "operator": "gae", "backend": "triton_fp32_dynamic_shape",
                     "timing": timing, "precision": check})

        obs = torch.randn(batch, 119 if fused else 58, generator=rng)
        normalizer = EmpiricalNormalizer(obs.shape[1], device="cpu")
        normalizer.mean = torch.linspace(-0.5, 0.5, obs.shape[1])
        normalizer.var = torch.linspace(0.5, 1.5, obs.shape[1])
        obs_npu = obs.to(device)
        npu_normalizer = EmpiricalNormalizer(obs.shape[1], device=device)
        npu_normalizer.mean = normalizer.mean.to(device)
        npu_normalizer.var = normalizer.var.to(device)
        output, timing = timed(lambda: npu_normalizer.normalize_only(obs_npu), device, args.warmup, args.repeats)
        check = metric(output.cpu().numpy(), normalizer.normalize_only(obs).numpy())
        metrics[f"{prefix}/obs_normalizer"] = check
        rows.append({"embodiment": name, "batch": batch, "operator": "obs_normalizer_normalize_only", "backend": "eager_torch_npu_fp32",
                     "timing": timing, "precision": check})
        print(f"{name} batch={batch} complete", flush=True)

    return {
        "status": "PASS" if all(m["pass"] for m in metrics.values()) else "BLOCKED",
        "model": {"nq": model.nq, "nv": model.nv, "nu": model.nu, "timestep": model.opt.timestep},
        "fused_physics_claimed": fused,
        "eager_fp64_note": "Q1 also runs the generic eager FP64 path for comparison; T1 uses only that path.",
        "precision_sample": "Every NPU batch output compared with references at the same full batch; no single-batch extrapolation.",
        "metrics": metrics,
        "rows": rows,
    }


def _review(source: Path, args) -> int:
    report = json.loads(source.read_text())
    if report.get("status") != "PASS" or report.get("device") != args.device:
        raise ValueError("N5 operator source report is not PASS on the requested device")
    if report.get("batches") != list(BATCHES):
        raise ValueError("N5 operator source batch coverage mismatch")
    if not all(report.get("embodiments", {}).get(name, {}).get("status") == "PASS" for name in ("q1", "t1")):
        raise ValueError("N5 operator source embodiment coverage mismatch")
    if not report.get("metrics"):
        raise ValueError("N5 operator source metrics are empty")
    report = dict(report)
    report["gate_review"] = {
        "status": "PASS",
        "scope": "schema/provenance/batch-coverage review of the complete standalone NPU operator report",
        "source_report": str(source.resolve()),
        "source_report_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report["gate_review"], indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--q1-xml", type=Path)
    parser.add_argument("--t1-xml", type=Path)
    parser.add_argument("--t1-urdf", type=Path, default=Path("/root/qyro-t1-urdf"))
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--embodiments", nargs="+", choices=("q1", "t1"), default=["q1", "t1"])
    parser.add_argument("--review", type=Path, help="Validate a complete standalone report without rerunning long operator sweeps")
    args = parser.parse_args()
    if not torch.npu.is_available():
        raise RuntimeError("Real NPU is required; no CPU fallback is permitted")
    if torch.npu.get_device_name(0) not in {"Ascend910_9382", "Ascend910B"}:
        raise RuntimeError(f"Unsupported SoC: {torch.npu.get_device_name(0)}")
    if args.repeats < 1 or args.warmup < 0:
        parser.error("repeats must be positive and warmup nonnegative")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.review is not None:
        return _review(args.review.resolve(), args)
    models, provenance = load_models(args)
    report = {
        "schema": "n5-operators-v1", "generated_at_utc": datetime.now(UTC).isoformat(),
        "device": args.device, "device_name": torch.npu.get_device_name(0),
        "torch_version": torch.__version__, "python": sys.version, "batches": list(BATCHES),
        "timing_policy": "Warmup followed by synchronized wall timings; CPU/MuJoCo references excluded. Peak memory is device allocator high-water mark.",
        "non_claims": [
            "Q1 fused FP32 kernels are Q1-hardcoded and are not claimed for T1.",
            "T1 eager FP64 Torch/NPU execution is not a fused Triton implementation.",
            "No NPU collision detection, friction, full mj_step, or end-to-end training speedup is claimed.",
            "ObsNormalizer measures normalize_only, not distributed Welford update or merge.",
        ],
        "provenance": provenance, "embodiments": {},
    }
    for name in args.embodiments:
        torch.npu.reset_peak_memory_stats()
        report["embodiments"][name] = run_embodiment(name, *models[name], args, args.device)
    report["status"] = "PASS" if all(v["status"] == "PASS" for v in report["embodiments"].values()) else "BLOCKED"
    report["metrics"] = {f"{name}/{key}": value for name, result in report["embodiments"].items() for key, value in result["metrics"].items()}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"status": report["status"], "device": report["device_name"],
                      "embodiments": {k: v["status"] for k, v in report["embodiments"].items()},
                      "output": str(args.output / "summary.json")}, indent=2))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
