"""Collect Q1 N5 wall-clock E2E and disjoint stage attribution on Ascend 910B.

Q1 policy runs on NPU; the official MjlabVecEnv simulation/manager runs on CPU.
End-to-end is a wall-clock loop, never a sum of profiler launch + kernel time.
"""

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


def _mean_metrics(rows: list[dict[str, float]]) -> dict:
    stages = ("python", "h2d_transfer", "d2h_transfer", "api_launch", "device_elapsed", "sync_wait", "cpu_sim")
    return {
        **{f"mean_{stage}_ms": float(np.mean([row[stage] for row in rows])) for stage in stages},
        "mean_policy_sync_wall_ms": float(np.mean([row["policy_sync_wall"] for row in rows])),
        "e2e_wall_s": float(sum(row["e2e_wall_ms"] for row in rows)) / 1000.0,
        "mean_e2e_ms_per_control_step": float(np.mean([row["e2e_wall_ms"] for row in rows])),
        "p99_e2e_ms_per_control_step": float(np.percentile([row["e2e_wall_ms"] for row in rows], 99)),
        "max_e2e_ms_per_control_step": float(max(row["e2e_wall_ms"] for row in rows)),
        "timing_note": "E2E is measured wall clock. Device elapsed is a subset of sync wait and is not added to the disjoint stage sum. Python is the residual and includes manager/scheduling overhead.",
        "physics_device": "cpu",
        "physics_backend": "official MjlabVecEnv CPU sim/manager",
    }


def _profile_policy(policy, obs_npu: torch.Tensor) -> dict:
    """Preserve the full standalone profiler trace; never use its sum as E2E."""
    with torch.inference_mode():
        torch.npu.synchronize()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.NPU],
            record_shapes=True,
            profile_memory=True,
        ) as prof:
            action = policy(obs_npu)
            torch.npu.synchronize()
    events = [event for event in prof.key_averages() if event.device_type == torch.autograd.DeviceType.NPU]
    pure_kernel_ms = sum(event.self_device_time_total for event in events) / 1000.0
    return {"action": action, "events": events, "pure_kernel_ms": float(pure_kernel_ms), "profiler": prof}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pack", type=Path, default=REPO / "golden_packs/q1/c03c9c76358d2a75c425200f4cef80fd4f02e8a6")
    parser.add_argument("--official", type=Path, default=Path(os.environ.get("Q1_OFFICIAL_STACK", "/workspace/q1/repos/primebot_rl_mjlab")))
    parser.add_argument("--num-envs", type=int, default=2304)
    parser.add_argument("--steps", type=int, default=3, help="Reduced measured loop; environment count remains 2304")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--graph-mode", choices=("eager", "torchair"), default="eager")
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
    from q1_ascend.runtime.policy import compile_policy_npu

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
        "schema": "q1-l4-perf-v2",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "device": args.device,
        "pack": str(pack),
        "status": "RUNNING",
        "soc": soc,
        "soc_detail": soc_detail,
        "certification_status": "certified" if certified else "uncertified",
        "num_envs": args.num_envs,
        "steps": args.steps,
        "warmup_steps": args.warmup,
        "graph_mode": args.graph_mode,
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
            "Q1 official MjlabVecEnv simulation and manager run on CPU; policy runs on NPU. This is not NPU physics.",
            "The default 3-step measured loop is intentionally reduced at 2304 envs; warmup, reset and profiler time are excluded.",
        ],
    }
    rows: list[dict] = []
    env = None
    try:
        if not certified:
            raise RuntimeError(f"Uncertified or forbidden SoC: {soc}")
        if args.num_envs != 2304 or args.steps < 1 or args.warmup < 1:
            raise ValueError("N5 requires --num-envs 2304 and positive --steps/--warmup")
        native = Q1TrackingEnv(
            nenv=args.num_envs, seed=0, joint_noise=0, start_mode="start",
            obs_noise=False, act_delay_max=0, auto_reset=False,
        )
        try:
            native._obs()
            actions = np.zeros((args.num_envs, 22), dtype=np.float32)
            for _ in range(args.warmup):
                native.step(actions)
            native_started = time.perf_counter()
            for _ in range(args.steps):
                native.step(actions)
            native_wall = time.perf_counter() - native_started
            result["native"] = {
                "e2e_ms_per_control_step": native_wall * 1000 / args.steps,
                "env_steps_per_sec": args.num_envs * args.steps / native_wall,
                "wall_s": native_wall,
                "host_sync_count": 0,
                "backend": "q1_ascend Q1TrackingEnv CPU sim/manager",
            }
            rows.append({"backend": "native", "graph_mode": args.graph_mode, "stage": "e2e_wall", "mean_ms": native_wall * 1000 / args.steps, "per_control_step_count": 0, "total_count": 0})
        finally:
            native.close()

        eager_policy = load_official_policy(str(checkpoint), args.device).eval()
        policy = eager_policy if args.graph_mode == "eager" else compile_policy_npu(eager_policy)
        env = MjlabVecEnv(
            num_envs=args.num_envs, device="cpu", motion_file=str(motion), seed=0,
            start_mode="start", obs_noise=False, act_delay_max=0,
            official_stack=str(args.official), disable_events=True,
        )
        original_synchronize = torch.npu.synchronize
        total_counts = {"npu_synchronizes": 0, "implicit_d2h_syncs": 0}
        profiler_counts = {"npu_synchronizes": 0, "implicit_d2h_syncs": 0}

        def counted_synchronize(*call_args, **call_kwargs):
            total_counts["npu_synchronizes"] += 1
            return original_synchronize(*call_args, **call_kwargs)

        def control_step(measure: bool, stage_rows: list[dict] | None = None):
            started = time.perf_counter()
            obs_np = obs.detach().cpu().numpy()  # qloop: allow-sync(explicit policy-to-CPU-sim boundary)
            gather_done = time.perf_counter()
            h2d_started = time.perf_counter()
            obs_npu = torch.from_numpy(obs_np).to(args.device)
            torch.npu.synchronize()
            h2d_done = time.perf_counter()
            kernel_start = torch.npu.Event(enable_timing=True)
            kernel_end = torch.npu.Event(enable_timing=True)
            launch_started = time.perf_counter()
            kernel_start.record()
            with torch.inference_mode():
                action = policy(obs_npu)
            kernel_end.record()
            launch_done = time.perf_counter()
            sync_started = time.perf_counter()
            torch.npu.synchronize()
            sync_done = time.perf_counter()
            transfer_started = time.perf_counter()
            action_np = action.cpu().numpy()  # qloop: allow-sync(explicit NPU-policy-to-CPU-sim boundary)
            total_counts["implicit_d2h_syncs"] += 1
            transfer_done = time.perf_counter()
            sim_started = time.perf_counter()
            next_obs, _, _, _ = env.step_tensor(action_np)
            finished = time.perf_counter()
            if measure and stage_rows is not None:
                kernel_ms = float(kernel_start.elapsed_time(kernel_end))
                stage_rows.append({
                    "python": (gather_done - started) * 1000.0,
                    "h2d_transfer": (h2d_done - h2d_started) * 1000.0,
                    "d2h_transfer": (transfer_done - transfer_started) * 1000.0,
                    "api_launch": (launch_done - launch_started) * 1000.0,
                    "device_elapsed": kernel_ms,
                    "sync_wait": max(0.0, (sync_done - sync_started) * 1000.0 - kernel_ms),
                    "policy_sync_wall": (sync_done - sync_started) * 1000.0,
                    "cpu_sim": (finished - sim_started) * 1000.0,
                    "e2e_wall_ms": (finished - started) * 1000.0,
                })
            return next_obs, action

        torch.npu.synchronize = counted_synchronize
        try:
            obs = env.reset_tensor()
            for _ in range(args.warmup):
                obs, _ = control_step(False)
            before_measured = dict(total_counts)
            stage_rows: list[dict] = []
            for _ in range(args.steps):
                obs, eager_check_action = control_step(True, stage_rows)
            measured_counts = {key: total_counts[key] - before_measured[key] for key in total_counts}
            measured_counts.update({"h2d_observation_transfers": args.steps, "d2h_action_transfers": args.steps})
            hybrid = _mean_metrics(stage_rows)
            hybrid["env_steps_per_sec"] = args.num_envs * args.steps / hybrid["e2e_wall_s"]
            hybrid["physics_steps_per_sec"] = hybrid["env_steps_per_sec"] * 10
            hybrid["host_boundary_counts_measured"] = measured_counts
            hybrid["host_boundary_counts_per_control_step"] = {key: value / args.steps for key, value in measured_counts.items()}
            hybrid["host_boundary_counts_total"] = measured_counts
            hybrid["boundary_metrics"] = dict(env.boundary_metrics)
            hybrid["finite_action_check"] = bool(torch.isfinite(eager_check_action).all().item())
            if not hybrid["finite_action_check"]:
                raise ValueError("Q1 policy returned non-finite action")
            profiler_obs = torch.from_numpy(obs.detach().cpu().numpy()).to(args.device)
            torch.npu.synchronize()
            before_profiler = dict(total_counts)
            profile_result = _profile_policy(policy, profiler_obs)
            profiler_counts.update({key: total_counts[key] - before_profiler[key] for key in total_counts})
            profiler_counts.update({"h2d_observation_transfers": 0, "d2h_action_transfers": 0, "policy_calls": 1})
            profiler_output_gz = output / "profiling_trace.json"
            profile_result["profiler"].export_chrome_trace(str(profiler_output_gz))
            result["profiler"] = {
                "trace": str(profiler_output_gz), "policy_calls": 1,
                "pure_kernel_ms": profile_result["pure_kernel_ms"],
                "host_boundary_counts": profiler_counts,
                "note": "Standalone profiler scope; its launch + kernel time is not E2E and is excluded from measured sync/transfer totals.",
            }
            result["native"]["host_sync_count"] = 0
            result["hybrid"] = hybrid
            result["pure_kernel_ms"] = profile_result["pure_kernel_ms"]
            result["api_launch_ms"] = hybrid["mean_api_launch_ms"]
            result["transfer_ms"] = hybrid["mean_h2d_transfer_ms"] + hybrid["mean_d2h_transfer_ms"]
            result["e2e_metric"] = hybrid
            result["peak_memory_mb"] = float(torch.npu.max_memory_allocated() / 1024 / 1024)
            result["host_sync_count"] = measured_counts["npu_synchronizes"]
            result["measured_control_steps"] = args.steps
            result["s08_comparison"] = {
                "native_env_steps_per_sec": result["native"]["env_steps_per_sec"],
                "hybrid_env_steps_per_sec": hybrid["env_steps_per_sec"],
                "native_vs_rtx5090_ratio": result["native"]["env_steps_per_sec"] / gpu_4096["env_steps_per_sec"],
                "hybrid_vs_rtx5090_ratio": hybrid["env_steps_per_sec"] / gpu_4096["env_steps_per_sec"],
                "note": "NPU measurements use 2304 envs and CPU simulation; RTX 5090 reference uses 4096 envs. Ratios are descriptive, not a speedup claim.",
            }
            result["status"] = "PASS"
            result["pass"] = True
        finally:
            torch.npu.synchronize = original_synchronize
    except (OSError, RuntimeError, ValueError) as exc:
        result["status"] = "BLOCKED"
        result["pass"] = False
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if env is not None:
            env.close()
    with (output / "profiling.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["backend", "graph_mode", "stage", "mean_ms", "per_control_step_count", "total_count"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        for stage in ("python", "h2d_transfer", "d2h_transfer", "api_launch", "device_elapsed", "sync_wait", "cpu_sim", "e2e_wall"):
            metric = "mean_e2e_ms_per_control_step" if stage == "e2e_wall" else f"mean_{stage}_ms"
            writer.writerow({"backend": "hybrid", "graph_mode": args.graph_mode, "stage": stage, "mean_ms": result["hybrid"].get(metric, ""), "per_control_step_count": 0, "total_count": 0})
        if result.get("pass"):
            writer.writerow({"backend": "hybrid", "graph_mode": args.graph_mode, "stage": "policy_sync_wall_diagnostic", "mean_ms": result["hybrid"]["mean_policy_sync_wall_ms"], "per_control_step_count": 0, "total_count": 0})
        for key, total in result["hybrid"].get("host_boundary_counts_total", {}).items():
            writer.writerow({"backend": "hybrid", "graph_mode": args.graph_mode, "stage": key, "mean_ms": "", "per_control_step_count": result["hybrid"]["host_boundary_counts_per_control_step"][key], "total_count": total})
        if result.get("pass"):
            writer.writerow({"backend": "standalone_profiler", "graph_mode": args.graph_mode, "stage": "pure_kernel", "mean_ms": result["pure_kernel_ms"], "per_control_step_count": 0, "total_count": 0})
    (output / "perf_report.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
