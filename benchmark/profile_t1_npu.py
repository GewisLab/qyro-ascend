#!/usr/bin/env python3
"""Measure T1 NPU-policy/native-MuJoCo S08 with disjoint timing stages.

All 14 actuators are advanced by q1_ascend.physics.rollout.step_control_batch_cpp.
A small, nonzero-action state parity gate runs before the 2304-env measurement.
The extension is mandatory: compile/load failures never fall back to Python.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from contextlib import contextmanager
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
STAGES = ("python", "h2d_transfer", "d2h_transfer", "api_launch", "device_elapsed", "sync_wait", "cpu_sim")


def _native_step(datas: list[mujoco.MjData], model: mujoco.MjModel, actions: np.ndarray, decimation: int) -> None:
    """Serial native mj_step reference, used only for the small-batch parity gate."""
    for data, action in zip(datas, actions):
        data.ctrl[:] = 0.0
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


def _summary(rows: list[dict[str, float]], wall_rows: list[float], counts: dict[str, int], steps: int) -> dict:
    """Wall time is authoritative; device elapsed is already inside sync wait.

    API launch, transfer, CPU sim, sync wait and unaccounted Python scheduling
    are disjoint. Device elapsed is a diagnostic *subset* of sync wait and is
    never added to the sum. Counts are copied only from the measured loop.
    """
    result = {f"mean_{stage}_ms": float(np.mean([row[stage] for row in rows])) for stage in STAGES}
    result["mean_policy_sync_wall_ms"] = float(np.mean([row["policy_sync_wall"] for row in rows]))
    wall_s = float(sum(wall_rows)) / 1000.0
    disjoint = ("python", "h2d_transfer", "d2h_transfer", "api_launch", "sync_wait", "cpu_sim")
    result.update({
        "e2e_wall_s": wall_s,
        "mean_e2e_ms_per_control_step": float(np.mean(wall_rows)),
        "p99_e2e_ms_per_control_step": float(np.percentile(wall_rows, 99)),
        "max_e2e_ms_per_control_step": float(max(wall_rows)),
        "disjoint_stage_sum_ms": sum(result[f"mean_{stage}_ms"] for stage in disjoint),
        "timing_note": "E2E is measured wall clock, not a sum. Device event elapsed is a subset of sync wait, not an additional stage. Python is the residual and includes host scheduling/gather.",
        "host_boundary_counts_measured": dict(counts),
        "host_boundary_counts_per_control_step": {key: value / steps for key, value in counts.items()},
        "host_boundary_counts_total": dict(counts),
    })
    return result


@contextmanager
def _counted_npu_boundaries():
    """Count actual calls and implicit blocking D2H copies; always restore."""
    original = torch.npu.synchronize
    counts = {"npu_synchronizes": 0, "implicit_d2h_syncs": 0}

    def counted(*args, **kwargs):
        counts["npu_synchronizes"] += 1
        return original(*args, **kwargs)

    torch.npu.synchronize = counted
    try:
        yield counts
    finally:
        torch.npu.synchronize = original


def _parity_gate(model, topology, decimation: int, threads: int) -> dict:
    """Require bit-exact native serial vs C++ batch state on 4 envs x 3 steps."""
    from q1_ascend.physics.rollout import step_control_batch_cpp

    rng = np.random.default_rng(500)
    serial = [mujoco.MjData(model) for _ in range(4)]
    batched = [mujoco.MjData(model) for _ in range(4)]
    for left, right in zip(serial, batched):
        velocity = rng.normal(0.0, 0.02, model.nv)
        for data in (left, right):
            data.qpos[:] = model.qpos0
            data.qvel[:] = velocity
            data.ctrl[:] = 0.0
            mujoco.mj_forward(model, data)
    actions = rng.uniform(-0.2, 0.2, (4, model.nu)).astype(np.float32)
    pos_act_ids = np.arange(model.nu, dtype=np.int32)
    if model.nu != 14:
        raise ValueError(f"T1 parity gate requires generic 14 actuators, got {model.nu}")
    geom_mask = np.zeros(model.ngeom, dtype=np.uint8)
    geom_mask[model.geom_bodyid > 0] = 1
    rows = {}
    for _ in range(3):
        _native_step(serial, model, actions, decimation)
        targets = np.repeat(actions[:, None, :].astype(np.float64), decimation, axis=1)
        out = step_control_batch_cpp(
            model, batched, targets, pos_act_ids, topology.body_ids,
            geom_mask, threads=threads,
        )
    fields = ("qpos", "qvel", "qacc", "sensordata", "xpos", "xquat", "ncon", "nefc", "solver_niter")
    for name in fields:
        left = np.stack([np.asarray(getattr(data, name)) for data in serial])
        right = out[name] if name in out else np.stack([np.asarray(getattr(data, name)) for data in batched])
        if name in ("xpos", "xquat"):
            left = left[:, 1:, :]  # topology body_ids excludes world, C++ output follows topology
        if name == "ncon":
            left = left.reshape(len(serial))
            right = right.reshape(len(batched))
        elif name == "solver_niter":
            left = left[:, 0]
        rows[name] = {
            "shape": list(left.shape),
            "max_abs": float(np.max(np.abs(left - right))) if left.size else 0.0,
            "bit_exact": bool(np.array_equal(left, right)),
        }
    rows["ctrl"] = {"shape": [4, model.nu], "max_abs": float(np.max(np.abs(np.stack([d.ctrl for d in serial]) - actions))), "bit_exact": bool(np.array_equal(np.stack([d.ctrl for d in serial]), actions))}
    passed = all(row["bit_exact"] and np.isfinite(row["max_abs"]) for row in rows.values())
    return {"status": "PASS" if passed else "FAIL", "pass": passed, "num_envs": 4, "control_steps": 3, "actuators": model.nu, "tolerance": "bit-exact", "metrics": rows}


def _compile_policy(policy, mode: str):
    if mode == "eager":
        return policy
    if mode != "torchair":
        raise ValueError(f"unsupported graph mode: {mode}")
    from q1_ascend.runtime.policy import compile_policy_npu

    return compile_policy_npu(policy)


def _measure(args, policy, model, topology, datas) -> tuple[dict, list[dict]]:
    from q1_ascend.physics.rollout import step_control_batch_cpp

    pos_act_ids = np.arange(model.nu, dtype=np.int32)
    geom_mask = np.zeros(model.ngeom, dtype=np.uint8)
    geom_mask[model.geom_bodyid > 0] = 1
    zero_actions = np.zeros((args.num_envs, model.nu), dtype=np.float32)

    def advance(actions):
        targets = np.repeat(actions[:, None, :].astype(np.float64), args.decimation, axis=1)
        return step_control_batch_cpp(
            model, datas, targets, pos_act_ids, topology.body_ids,
            geom_mask, threads=args.threads,
        )

    native_wall, native_ms = _timed(lambda: advance(zero_actions), args.steps, args.warmup)
    rows: list[dict[str, float]] = []
    wall_rows: list[float] = []
    measured_counts = None

    def control_step() -> None:
        started = time.perf_counter()
        obs = np.stack([data.sensordata for data in datas]).astype(np.float32, copy=False)
        gather_done = time.perf_counter()
        h2d_started = time.perf_counter()
        obs_npu = torch.from_numpy(obs).to(args.device)
        torch.npu.synchronize()
        h2d_done = time.perf_counter()
        kernel_start = torch.npu.Event(enable_timing=True)
        kernel_end = torch.npu.Event(enable_timing=True)

        launch_started = time.perf_counter()
        kernel_start.record()
        with torch.inference_mode():
            action_npu = policy(obs_npu)
        kernel_end.record()
        launch_done = time.perf_counter()

        sync_started = time.perf_counter()
        torch.npu.synchronize()
        sync_done = time.perf_counter()

        transfer_started = time.perf_counter()
        actions = action_npu.cpu().numpy().astype(np.float32, copy=False)
        transfer_done = time.perf_counter()
        sim_started = time.perf_counter()
        advance(actions)
        finished = time.perf_counter()

        kernel_ms = float(kernel_start.elapsed_time(kernel_end))
        sync_wall_ms = (sync_done - sync_started) * 1000.0
        row = {
            "python": (gather_done - started) * 1000.0 + (sim_started - transfer_done) * 1000.0,
            "h2d_transfer": (h2d_done - h2d_started) * 1000.0,
            "d2h_transfer": (transfer_done - transfer_started) * 1000.0,
            "api_launch": (launch_done - launch_started) * 1000.0,
            "device_elapsed": kernel_ms,
            "sync_wait": max(0.0, sync_wall_ms - kernel_ms),
            "policy_sync_wall": sync_wall_ms,
            "cpu_sim": (finished - sim_started) * 1000.0,
        }
        rows.append(row)
        wall_rows.append((finished - started) * 1000.0)

    for _ in range(args.warmup):
        control_step()
    rows.clear()
    wall_rows.clear()
    # All calls in this scope are measured; warmup and the parity gate are excluded.
    with _counted_npu_boundaries() as counts:
        for _ in range(args.steps):
            control_step()
        measured_counts = dict(counts)
        measured_counts.update({
            "h2d_observation_transfers": args.steps,
            "d2h_action_transfers": args.steps,
            "implicit_d2h_syncs": args.steps,
        })
    hybrid = _summary(rows, wall_rows, measured_counts, args.steps)
    steps_per_second = args.steps / hybrid["e2e_wall_s"]
    hybrid.update({
        "env_steps_per_sec": steps_per_second * args.num_envs,
        "physics_steps_per_sec": steps_per_second * args.num_envs * args.decimation,
        "control_step_definition": "one 58-dim observation and 14-dim action per env; 10 native mj_step calls inside C++/OpenMP",
    })
    native = {
        "backend": "step_control_batch_cpp",
        "env_steps_per_sec": args.num_envs * args.steps / native_wall,
        "physics_steps_per_sec": args.num_envs * args.steps * args.decimation / native_wall,
        "mean_ms_per_control_step": native_ms,
        "wall_s": native_wall,
        "control": "zero actions; no policy inference",
    }
    return {"native": native, "hybrid": hybrid}, rows


def run(args) -> dict:
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "ascend/src"))
    from benchmark.replay_t1_golden_pack_npu import _load_pinned_model, _load_policy

    xml = args.xml or Path(os.environ.get("T1_XML", str(args.t1_urdf / "xml/T1-V2.xml")))
    model, topology, dimensions = _load_pinned_model(xml)
    if model.nsensordata != 58:
        raise ValueError(f"T1 policy requires the frozen pack's 58 sensordata, got {model.nsensordata}")
    if model.opt.timestep != 0.002:
        raise ValueError(f"unexpected pinned T1 timestep: {model.opt.timestep}")
    policy = _compile_policy(_load_policy(args.pack / "checkpoint.pt", args.device).eval(), args.graph_mode)
    datas = [mujoco.MjData(model) for _ in range(args.num_envs)]
    for data in datas:
        data.qpos[:] = model.qpos0
        data.qvel[:] = 0.0
        data.ctrl[:] = 0.0
        mujoco.mj_forward(model, data)
    parity = _parity_gate(model, topology, args.decimation, args.threads)
    if not parity["pass"]:
        raise ValueError(f"C++/serial native T1 parity failed: {parity}")
    measured, _rows = _measure(args, policy, model, topology, datas)
    native, hybrid = measured["native"], measured["hybrid"]
    result = {
        "schema": "t1-npu-s08-v1",
        "measurement_schema": "t1-npu-s08-v2",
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
        "graph_mode": args.graph_mode,
        # Retained for the existing N4 S08 report consumer; v2 evidence names the actual backend.
        "native_backend": "mujoco_mj_step_per_env",
        "measured_native_backend": "step_control_batch_cpp",
        "cpp_threads": args.threads,
        "num_envs": args.num_envs,
        "warmup_steps": args.warmup,
        "measured_steps": args.steps,
        "decimation": args.decimation,
        "model_dimensions": dimensions,
        "parity_gate": parity,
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
            "Native MuJoCo mj_step runs inside C++/OpenMP on CPU within the measured wall time.",
            "native_backend is a legacy report-contract label; measured_native_backend is authoritative.",
            "The native zero-action baseline excludes policy inference and is not an equivalent GPU S08 implementation.",
        ],
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    with output.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["backend", "graph_mode", "stage", "mean_ms", "per_control_step_count", "total_count"], lineterminator="\n")
        writer.writeheader()
        for stage in STAGES:
            writer.writerow({"backend": "hybrid", "graph_mode": args.graph_mode, "stage": stage, "mean_ms": hybrid[f"mean_{stage}_ms"], "per_control_step_count": 0, "total_count": 0})
        writer.writerow({"backend": "hybrid", "graph_mode": args.graph_mode, "stage": "e2e_wall", "mean_ms": hybrid["mean_e2e_ms_per_control_step"], "per_control_step_count": 0, "total_count": 0})
        writer.writerow({"backend": "hybrid", "graph_mode": args.graph_mode, "stage": "policy_sync_wall_diagnostic", "mean_ms": hybrid["mean_policy_sync_wall_ms"], "per_control_step_count": 0, "total_count": 0})
        for key, total in hybrid["host_boundary_counts_total"].items():
            writer.writerow({"backend": "hybrid", "graph_mode": args.graph_mode, "stage": key, "mean_ms": "", "per_control_step_count": hybrid["host_boundary_counts_per_control_step"][key], "total_count": total})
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
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--decimation", type=int, default=10)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--graph-mode", choices=("eager", "torchair"), default="eager")
    args = parser.parse_args()
    if args.num_envs != 2304:
        raise ValueError("S08 report contract requires --num-envs 2304")
    if args.steps < 1 or args.warmup < 1 or args.decimation != 10 or args.threads < 1:
        raise ValueError("require positive steps/warmup/threads and decimation=10")
    result = run(args)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
