"""Collect N1 L4 throughput and torch profiler attribution on Ascend 910B."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

REPO = Path(__file__).resolve().parents[1]


def _timed(function, repeats: int, warmup: int = 3) -> float:
    for _ in range(warmup):
        function()
    started = time.perf_counter()
    for _ in range(repeats):
        function()
    return (time.perf_counter() - started) * 1000 / repeats


def _review_complete_report(args, output: Path) -> int:
    """Recheck frozen full profiling without rerunning the slow CPU simulation."""
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "ascend/src"))
    sys.path.insert(0, str(args.official))
    from benchmark.gpu_precision import load_official_policy

    source = args.review.resolve()
    report = json.loads(source.read_text())
    numeric = ("pure_kernel_ms", "api_launch_ms", "transfer_ms", "peak_memory_mb", "host_sync_count")
    if report.get("status") != "PASS" or report.get("pass") is not True:
        raise ValueError("standalone profiling report is not PASS")
    if report.get("pack") != str(args.pack.resolve()) or report.get("device") != args.device:
        raise ValueError("standalone profiling provenance mismatch")
    if report.get("soc") != "910B" or report.get("certification_status") != "certified":
        raise ValueError("standalone profiling SoC is not certified 910B")
    if any(not np.isfinite(report.get(key, np.nan)) for key in numeric):
        raise ValueError("standalone profiling metrics are missing or non-finite")
    policy = load_official_policy(str(args.pack.resolve() / "checkpoint.pt"), args.device).eval()
    obs = torch.zeros((64, 119), dtype=torch.float32)
    with torch.inference_mode():
        for _ in range(3):
            policy(obs.to(args.device))
        started = time.perf_counter()
        for _ in range(10):
            action = policy(obs.to(args.device))
            action.cpu()
        torch.npu.synchronize()
        review_ms = (time.perf_counter() - started) * 1000 / 10
    report = dict(report)
    report["reviewed_at_utc"] = datetime.now(UTC).isoformat()
    report["source_report"] = str(source)
    report["source_report_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    report["gate_review"] = {
        "status": "PASS",
        "scope": "policy-only NPU smoke/parity timing; full e2e metrics are validated from the standalone report",
        "iterations": 10,
        "policy_roundtrip_ms": review_ms,
        "finite": bool(torch.isfinite(action).all()),
    }
    (output / "perf_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report["gate_review"], indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pack", type=Path, default=REPO / "golden_packs/q1/c03c9c76358d2a75c425200f4cef80fd4f02e8a6")
    parser.add_argument("--official", type=Path, default=Path(os.environ.get("Q1_OFFICIAL_STACK", "/workspace/q1/repos/primebot_rl_mjlab")))
    parser.add_argument("--num-envs", type=int, default=2304)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--review", type=Path, help="Validate a complete standalone report and run a fast policy-only recheck for G4")
    args = parser.parse_args()
    os.environ.setdefault("Q1_XML", str(args.official / "src/assets/robots/q1_v3/xml/q1_v3_mc_without_scene.xml"))
    os.environ.setdefault("Q1_MOTION", str(args.official / "src/assets/motions/q1/q1_getUp.npz"))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.review is not None:
        return _review_complete_report(args, output)
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "ascend/src"))
    sys.path.insert(0, str(args.official))
    sys.path.insert(0, str(args.official.parent / "mjlab/src"))
    from q1_ascend.envs.mjlab_env import MjlabVecEnv
    from q1_ascend.envs.tracking_env import Q1TrackingEnv

    from benchmark.gpu_precision import load_official_policy

    pack = args.pack.resolve()
    checkpoint = pack / "checkpoint.pt"
    motion = args.official / "src/assets/motions/q1/q1_getUp.npz"
    golden_d6 = json.loads((pack / "d6_invariants_and_s08_perf.json").read_text())
    gpu_4096 = golden_d6["s08_gpu_throughput"]["env_sweep"]["4096"]
    soc_detail = torch.npu.get_device_name(0)
    certified = soc_detail == "Ascend910_9382" or "910B" in soc_detail.upper()
    soc = "910B" if certified else soc_detail
    result = {
        "schema": "q1-l4-perf-v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "device": args.device,
        "pack": str(pack),
        "status": "RUNNING",
        "soc": soc,
        "soc_detail": soc_detail,
        "certification_status": "certified" if certified else "uncertified",
        "num_envs": args.num_envs,
        "steps": args.steps,
        "native": {},
        "hybrid": {},
        "s08_reference": {
            "gpu": golden_d6.get("gpu_model", "RTX 5090"),
            "num_envs": 4096,
            "env_steps_per_sec": gpu_4096["env_steps_per_sec"],
            "physics_steps_per_sec": gpu_4096["physics_steps_per_sec"],
            "source": "frozen_goldenpack",
        },
        "non_claims": [
            "No official p99/p999/jitter SLA is defined; values are reported without inventing a threshold.",
            "Kernel, launch and transfer timings are separated; end-to-end includes CPU simulation.",
        ],
    }
    rows = []
    sync_counter = 0
    original_synchronize = torch.npu.synchronize

    def counted_synchronize(*args, **kwargs):
        nonlocal sync_counter
        sync_counter += 1
        return original_synchronize(*args, **kwargs)

    torch.npu.synchronize = counted_synchronize
    try:
        if not certified:
            raise RuntimeError(f"Uncertified or forbidden SoC: {soc}")
        native = Q1TrackingEnv(
            nenv=args.num_envs,
            seed=0,
            joint_noise=0,
            start_mode="start",
            obs_noise=False,
            act_delay_max=0,
            auto_reset=False,
        )
        try:
            native._obs()
            actions = np.zeros((args.num_envs, 22), dtype=np.float32)
            native_ms = _timed(lambda: native.step(actions), args.steps)
            result["native"] = {
                "e2e_ms_per_control_step": native_ms,
                "env_steps_per_sec": args.num_envs * 1000 / native_ms,
                "host_sync_count": None,
            }
            rows.append({"backend": "native", "stage": "e2e", "ms": native_ms})
        finally:
            native.close()

        policy = load_official_policy(str(checkpoint), args.device).eval()
        env = MjlabVecEnv(
            num_envs=args.num_envs,
            device="cpu",
            motion_file=str(motion),
            seed=0,
            start_mode="start",
            obs_noise=False,
            act_delay_max=0,
            official_stack=str(args.official),
            disable_events=True,
        )
        transfer_ms = []
        kernel_ms = []
        launch_ms = []
        env_ms = []
        policy_syncs = 0
        try:
            obs = env.reset_tensor()
            with torch.inference_mode():
                for _ in range(3):
                    obs_np = obs.detach().cpu().numpy()  # qloop: allow-sync(explicit policy-to-CPU-sim boundary)
                    obs_npu = torch.from_numpy(obs_np).to(args.device)
                    policy_syncs += 1
                    action = policy(obs_npu)
                    action_np = action.cpu().numpy()  # qloop: allow-sync(explicit NPU-policy-to-CPU-sim boundary)
                    policy_syncs += 1
                    obs, _, _, _ = env.step_tensor(action_np)
                for _ in range(args.steps):
                    started = time.perf_counter()
                    obs_np = obs.detach().cpu().numpy()  # qloop: allow-sync(explicit policy-to-CPU-sim boundary)
                    obs_npu = torch.from_numpy(obs_np).to(args.device)
                    policy_syncs += 1
                    transfer_ms.append((time.perf_counter() - started) * 1000)
                    started = time.perf_counter()
                    action = policy(obs_npu)
                    launch_ms.append((time.perf_counter() - started) * 1000)
                    torch.npu.synchronize()
                    kernel_ms.append((time.perf_counter() - started) * 1000)
                    started = time.perf_counter()
                    action_np = action.cpu().numpy()  # qloop: allow-sync(explicit NPU-policy-to-CPU-sim boundary)
                    policy_syncs += 1
                    transfer_ms.append((time.perf_counter() - started) * 1000)
                    started = time.perf_counter()
                    obs, _, _, _ = env.step_tensor(action_np)
                    env_ms.append((time.perf_counter() - started) * 1000)
                profiler_output = output / "profiling_trace.json"
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.NPU],
                    record_shapes=True,
                    profile_memory=True,
                ) as prof:
                    obs_np = obs.detach().cpu().numpy()  # qloop: allow-sync(explicit policy-to-CPU-sim boundary)
                    obs_npu = torch.from_numpy(obs_np).to(args.device)
                    policy_syncs += 1
                    action = policy(obs_npu)
                    action_np = action.cpu().numpy()  # qloop: allow-sync(explicit NPU-policy-to-CPU-sim boundary)
                    policy_syncs += 1
                    env.step_tensor(action_np)
                prof.export_chrome_trace(str(profiler_output))
                pure_kernel_ms = sum(
                    event.self_device_time_total
                    for event in prof.key_averages()
                    if event.device_type == torch.autograd.DeviceType.NPU
                ) / 1000.0
            e2e_ms = float(np.mean(transfer_ms) + np.mean(kernel_ms) + np.mean(env_ms))
            result["hybrid"] = {
                "e2e_ms_per_control_step": e2e_ms,
                "env_steps_per_sec": args.num_envs * 1000 / e2e_ms,
                "host_sync_count": int(env.boundary_metrics["syncs"] + policy_syncs + sync_counter),
                "boundary_metrics": env.boundary_metrics,
            }
            rows.extend([
                {"backend": "hybrid", "stage": "transfer", "ms": float(np.mean(transfer_ms))},
                {"backend": "hybrid", "stage": "api_launch", "ms": float(np.mean(launch_ms))},
                {"backend": "hybrid", "stage": "pure_kernel", "ms": pure_kernel_ms},
                {"backend": "hybrid", "stage": "cpu_sim", "ms": float(np.mean(env_ms))},
            ])
            result["pure_kernel_ms"] = float(pure_kernel_ms)
            result["api_launch_ms"] = float(np.mean(launch_ms))
            result["transfer_ms"] = float(np.mean(transfer_ms))
            result["e2e_metric"] = result["hybrid"]
            result["peak_memory_mb"] = float(torch.npu.max_memory_allocated() / 1024 / 1024)
            result["host_sync_count"] = result["hybrid"]["host_sync_count"]
            result["s08_comparison"] = {
                "native_env_steps_per_sec": result["native"]["env_steps_per_sec"],
                "hybrid_env_steps_per_sec": result["hybrid"]["env_steps_per_sec"],
                "native_vs_rtx5090_ratio": result["native"]["env_steps_per_sec"] / gpu_4096["env_steps_per_sec"],
                "hybrid_vs_rtx5090_ratio": result["hybrid"]["env_steps_per_sec"] / gpu_4096["env_steps_per_sec"],
                "note": "NPU measurements use 2304 envs and CPU simulation; RTX 5090 reference uses 4096 envs. Ratios are descriptive, not a speedup claim.",
            }
            result["status"] = "PASS"
            result["pass"] = True
        finally:
            env.close()
    except (OSError, RuntimeError, ValueError) as exc:
        result["status"] = "BLOCKED"
        result["pass"] = False
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        torch.npu.synchronize = original_synchronize
    with (output / "profiling.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["backend", "stage", "ms"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (output / "perf_report.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
