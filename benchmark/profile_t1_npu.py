#!/usr/bin/env python3
"""Measure T1 NPU-policy/native-MuJoCo S08 with explicit host boundaries.

This is a hybrid throughput measurement, not NPU contact or simulation physics.
Every environment is advanced by a real mujoco.mj_step loop on the CPU.
"""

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
DEFAULT_T1_URDF = Path("/root/qyro-t1-urdf")
DEFAULT_MC_REPO = Path("/root/mc_framework_q1")
DEFAULT_XML = DEFAULT_T1_URDF / "xml/T1-V2.xml"
DEFAULT_PACK = REPO / "golden_packs/t1/fcf05c563dc6fad857f4c6f15acc1864de0214fc"
RTX5090_BASELINE = 12877.883846504259


def _native_step(datas: list[mujoco.MjData], model: mujoco.MjModel, actions: np.ndarray, decimation: int) -> None:
    """Apply one control step and advance every env with native MuJoCo."""
    for data, action in zip(datas, actions):
        data.ctrl[:] = action
        for _ in range(decimation):
            mujoco.mj_step(model, data)


def _timed(function, repeats: int, warmup: int) -> tuple[float, float]:
    for _ in range(warmup):
        function()
    started = time.perf_counter()
    for _ in range(repeats):
        function()
    elapsed = time.perf_counter() - started
    return elapsed, elapsed * 1000.0 / repeats


def run(args) -> dict:
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "ascend/src"))
    from benchmark.replay_t1_golden_pack_npu import _load_pinned_model, _load_policy

    xml = args.xml or Path(os.environ.get("T1_XML", str(args.t1_urdf / "xml/T1-V2.xml")))
    model, _, dimensions = _load_pinned_model(xml)
    if model.nsensordata != 58:
        raise ValueError(f"T1 policy requires the frozen pack's 58 sensordata, got {model.nsensordata}")
    if model.opt.timestep != 0.002:
        raise ValueError(f"unexpected pinned T1 timestep: {model.opt.timestep}")
    policy = _load_policy(args.pack / "checkpoint.pt", args.device).eval()
    datas = [mujoco.MjData(model) for _ in range(args.num_envs)]
    for data in datas:
        data.qpos[:] = model.qpos0
        data.qvel[:] = 0.0
        data.ctrl[:] = 0.0
        mujoco.mj_forward(model, data)

    zero_actions = np.zeros((args.num_envs, model.nu), dtype=np.float32)
    native_wall, native_ms = _timed(
        lambda: _native_step(datas, model, zero_actions, args.decimation),
        args.steps,
        args.warmup,
    )

    transfer_ms: list[float] = []
    launch_ms: list[float] = []
    sync_ms: list[float] = []
    native_ms_hybrid: list[float] = []
    boundary_counts = {"h2d_observation_transfers": 0, "d2h_action_transfers": 0, "npu_synchronizes": 0}
    wall_rows: list[float] = []

    def control_step() -> None:
        started = time.perf_counter()
        # Explicit host -> NPU boundary, synchronized before timing policy launch.
        obs_npu = torch.from_numpy(np.stack([data.sensordata for data in datas]).astype(np.float32)).to(args.device)
        boundary_counts["h2d_observation_transfers"] += 1
        torch.npu.synchronize()
        boundary_counts["npu_synchronizes"] += 1
        boundary = time.perf_counter()
        transfer_ms.append((boundary - started) * 1000.0)

        launched = time.perf_counter()
        with torch.inference_mode():
            action_npu = policy(obs_npu)
        launch_ms.append((time.perf_counter() - launched) * 1000.0)

        synchronized = time.perf_counter()
        torch.npu.synchronize()
        boundary_counts["npu_synchronizes"] += 1
        sync_ms.append((time.perf_counter() - synchronized) * 1000.0)

        # Explicit NPU -> host boundary; native MuJoCo owns all state integration.
        actions = action_npu.cpu().numpy().astype(np.float32, copy=False)
        boundary_counts["d2h_action_transfers"] += 1
        transfer_ms.append((time.perf_counter() - synchronized) * 1000.0)
        sim_started = time.perf_counter()
        _native_step(datas, model, actions, args.decimation)
        native_ms_hybrid.append((time.perf_counter() - sim_started) * 1000.0)

    for _ in range(args.warmup):
        control_step()
    transfer_ms.clear()
    launch_ms.clear()
    sync_ms.clear()
    native_ms_hybrid.clear()
    boundary_counts.update({"h2d_observation_transfers": 0, "d2h_action_transfers": 0, "npu_synchronizes": 0})
    started = time.perf_counter()
    for _ in range(args.steps):
        step_started = time.perf_counter()
        control_step()
        wall_rows.append((time.perf_counter() - step_started) * 1000.0)
    hybrid_wall = time.perf_counter() - started
    hybrid_ms = hybrid_wall * 1000.0 / args.steps
    control_steps = args.steps
    environment_steps = control_steps * args.num_envs
    hybrid = {
        "env_steps_per_sec": environment_steps / hybrid_wall,
        "physics_steps_per_sec": environment_steps * args.decimation / hybrid_wall,
        "wall_s": hybrid_wall,
        "mean_ms_per_control_step": hybrid_ms,
        "p99_ms_per_control_step": float(np.percentile(wall_rows, 99)),
        "max_ms_per_control_step": float(max(wall_rows)),
        "timing_note": "Per-step wall times include native CPU physics and host scheduling; max/p99 expose transient outliers.",
        "mean_h2d_observation_ms": float(np.mean(transfer_ms[0::2])),
        "mean_d2h_action_ms": float(np.mean(transfer_ms[1::2])),
        "mean_policy_api_launch_ms": float(np.mean(launch_ms)),
        "mean_policy_sync_ms": float(np.mean(sync_ms)),
        "mean_native_mujoco_ms": float(np.mean(native_ms_hybrid)),
        "host_boundaries_per_control_step": 4,
        "host_boundary_counts_measured": dict(boundary_counts),
        "control_step_definition": "one 58-dim observation and 14-dim action per env; 10 native mj_step calls",
    }
    native = {
        "backend": "mujoco_mj_step_per_env",
        "env_steps_per_sec": args.num_envs * args.steps / native_wall,
        "physics_steps_per_sec": args.num_envs * args.steps * args.decimation / native_wall,
        "mean_ms_per_control_step": native_ms,
        "control": "zero actions; no policy inference",
    }
    result = {
        "schema": "t1-npu-s08-v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": "PASS",
        "pass": True,
        "pack": str(args.pack.resolve()),
        "mc_repo": str(args.mc_repo.resolve()),
        "t1_urdf": str(args.t1_urdf.resolve()),
        "xml": str(xml.resolve()),
        "xml_sha256": hashlib.sha256(xml.read_bytes()).hexdigest(),
        "upstream_sha": "fcf05c563dc6fad857f4c6f15acc1864de0214fc",
        "device": args.device,
        "policy_device": args.device,
        "native_backend": "mujoco_mj_step_per_env",
        "num_envs": args.num_envs,
        "warmup_steps": args.warmup,
        "measured_steps": control_steps,
        "decimation": args.decimation,
        "model_dimensions": dimensions,
        "native": native,
        "hybrid": hybrid,
        "rtx5090_reference": {
            "env_steps_per_sec": RTX5090_BASELINE,
            "num_envs": 4096,
            "source": "frozen T1 GoldenPack d6_invariants_and_s08_perf.json",
        },
        "comparison": {
            "npu_policy_native_physics_vs_rtx5090_ratio": hybrid["env_steps_per_sec"] / RTX5090_BASELINE,
            "note": "Descriptive ratio only: NPU run uses 2304 envs; RTX5090 uses 4096 and GPU simulation. No speedup claim.",
        },
        "non_claims": [
            "No full NPU contact, constraint solve, or simulation step is claimed.",
            "Native MuJoCo mj_step runs per environment on CPU inside the measured wall time.",
            "The native zero-action baseline excludes policy inference and is not an equivalent GPU S08 implementation.",
        ],
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True, help="S08 JSON report path")
    parser.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    parser.add_argument("--mc-repo", type=Path, default=DEFAULT_MC_REPO)
    parser.add_argument("--t1-urdf", type=Path, default=DEFAULT_T1_URDF)
    parser.add_argument("--xml", type=Path, default=None)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--num-envs", type=int, default=2304)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--decimation", type=int, default=10)
    args = parser.parse_args()
    if args.num_envs != 2304:
        raise ValueError("S08 report contract requires --num-envs 2304")
    result = run(args)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
