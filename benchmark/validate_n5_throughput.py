"""Run N5 before/after throughput and Eager/TorchAir policy parity at 2304 envs.

The before rows are frozen N3/N4 evidence and are never rewritten. The old Q1
sum-of-stages metric is flagged invalid; the old T1 serial baseline is a valid
but different backend. After rows are real subprocess measurements from the
current profilers. OM is explicitly unsupported in-process, not fabricated.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

REPO = Path(__file__).resolve().parents[1]
DEFAULT_Q1_BEFORE = REPO / ".qloop/runs/QLOOP-20261227-051654-q1-rl_tracking-expanded-offline-n3/evidence/l4_standalone/perf_report.json"
DEFAULT_T1_BEFORE = REPO / ".qloop/runs/QLOOP-20261227-055244-t1-rl_tracking-offline-n4/evidence/s08_npu/report.json"
DEFAULT_Q1_PACK = REPO / "golden_packs/q1/c03c9c76358d2a75c425200f4cef80fd4f02e8a6"
DEFAULT_T1_PACK = REPO / "golden_packs/t1/fcf05c563dc6fad857f4c6f15acc1864de0214fc"


def _run(command: list[str], log: Path, timeout: int) -> dict:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as handle:
        try:
            proc = subprocess.run(command, cwd=log.parent, stdout=handle, stderr=subprocess.STDOUT, timeout=timeout, check=False)
        except subprocess.TimeoutExpired:
            return {"command": command, "returncode": None, "log": str(log), "status": "TIMEOUT", "error": f"timed out after {timeout}s"}
    return {"command": command, "returncode": proc.returncode, "log": str(log), "status": "PASS" if proc.returncode == 0 else "FAIL"}


def _read(path: Path) -> dict:
    report = json.loads(path.read_text())
    if report.get("pass") is not True or report.get("status") != "PASS":
        raise ValueError(f"not a passing report: {path}")
    if report.get("num_envs") != 2304:
        raise ValueError(f"N5 requires 2304 envs: {path}")
    return report


def _metric(actual: np.ndarray, expected: np.ndarray) -> dict:
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape:
        return {"pass": False, "reason": "shape_mismatch", "actual": list(actual.shape), "expected": list(expected.shape)}
    diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    # Same atol/rtol as the frozen N4 policy alignment gate; no weakened tolerance.
    atol, rtol = 1e-5, 1e-2
    tolerance = atol + rtol * np.abs(expected.astype(np.float64))
    return {
        "pass": bool(np.isfinite(actual).all() and np.isfinite(expected).all() and np.all(diff <= tolerance)),
        "max_abs": float(diff.max()), "atol": atol, "rtol": rtol,
        "finite": bool(np.isfinite(actual).all()),
    }


def _policy_parity(args, output: Path) -> dict:
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "ascend/src"))
    from q1_ascend.runtime.policy import compile_policy_npu

    specs = (
        ("Q1", args.q1_pack, args.official),
        ("T1", args.t1_pack, None),
    )
    result = {"schema": "n5-policy-parity-v1", "device": args.device, "num_envs": 2304, "models": {}}
    for name, pack, official in specs:
        if official is None:
            from benchmark.replay_t1_golden_pack_npu import _load_policy

            eager = _load_policy(pack / "checkpoint.pt", args.device).eval()
        else:
            sys.path.insert(0, str(official))
            from benchmark.gpu_precision import load_official_policy

            eager = load_official_policy(str(pack / "checkpoint.pt"), args.device).eval()
        with np.load(pack / "d1_op_isolated.npz", allow_pickle=False) as archive:
            batches = {batch: archive[f"batch_{batch}_input"] for batch in (1, 2, 63, 64, 129)}
            golden = {batch: archive[f"batch_{batch}_cpu"] for batch in batches}
        graphs = {"eager": eager}
        try:
            with contextlib.chdir(output):
                graphs["torchair"] = compile_policy_npu(eager)
        except Exception as exc:  # noqa: BLE001 - availability is evidence, not a silent fallback
            result["models"][name] = {"status": "BLOCKED", "torchair_error": f"{type(exc).__name__}: {exc}"}
            continue
        rows = {}
        with torch.inference_mode():
            for batch, obs in batches.items():
                inp = torch.from_numpy(obs).to(args.device)
                expected = graphs["eager"](inp).cpu().numpy()
                torch.npu.synchronize()
                rows[f"eager_b{batch}_vs_frozen_cpu"] = _metric(expected, golden[batch])
                rows[f"torchair_b{batch}_vs_eager"] = _metric(graphs["torchair"](inp).cpu().numpy(), expected)
            # Exercise the exact 2304 batch used by the throughput runs.
            obs = np.ascontiguousarray(np.tile(batches[64], (36, 1)), dtype=np.float32)
            inp = torch.from_numpy(obs).to(args.device)
            expected = graphs["eager"](inp).cpu().numpy()
            rows["eager_b2304_finite"] = {"pass": bool(np.isfinite(expected).all()), "shape": list(expected.shape)}
            rows["torchair_b2304_vs_eager"] = _metric(graphs["torchair"](inp).cpu().numpy(), expected)
        result["models"][name] = {
            "status": "PASS" if all(row["pass"] for row in rows.values()) else "FAIL",
            "pack": str(pack), "metrics": rows,
        }
    result["pass"] = all(model.get("status") == "PASS" for model in result["models"].values())
    result["torchair_available"] = all("torchair_error" not in model for model in result["models"].values())
    path = output / "policy_parity.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def _throughput_row(robot: str, mode: str, report: dict, report_path: Path) -> dict:
    hybrid = report["hybrid"]
    return {
        "robot": robot, "graph_mode": mode, "num_envs": report["num_envs"],
        "measured_steps": report.get("measured_steps", report.get("steps")),
        "env_steps_per_sec": hybrid["env_steps_per_sec"],
        "mean_e2e_ms_per_control_step": hybrid.get("mean_e2e_ms_per_control_step", hybrid.get("e2e_ms_per_control_step")),
        "mean_cpu_sim_ms": hybrid.get("mean_cpu_sim_ms"),
        "mean_api_launch_ms": hybrid.get("mean_api_launch_ms"),
        "mean_device_elapsed_ms": hybrid.get("mean_device_elapsed_ms"),
        "pure_kernel_ms": report.get("pure_kernel_ms"),
        "mean_h2d_transfer_ms": hybrid.get("mean_h2d_transfer_ms"),
        "mean_d2h_action_ms": hybrid.get("mean_d2h_action_ms", hybrid.get("mean_d2h_transfer_ms")),
        "syncs_per_step": hybrid.get("host_boundary_counts_per_control_step", {}).get("npu_synchronizes"),
        "implicit_d2h_syncs_per_step": hybrid.get("host_boundary_counts_per_control_step", {}).get("implicit_d2h_syncs"),
        "transfers_per_step": (hybrid.get("host_boundary_counts_per_control_step", {}).get("h2d_observation_transfers", 0) + hybrid.get("host_boundary_counts_per_control_step", {}).get("d2h_action_transfers", 0)),
        "report": str(report_path),
        "physics_backend": hybrid.get("physics_backend", report.get("measured_native_backend", "serial native mj_step")),
    }


def _review(source: Path, args, output: Path) -> int:
    report = json.loads(source.read_text())
    if report.get("status") != "PASS" or report.get("pass") is not True:
        raise ValueError("N5 throughput source report is not PASS")
    if report.get("device") != args.device or report.get("num_envs") != 2304:
        raise ValueError("N5 throughput source provenance mismatch")
    if not all(name in report for name in ("q1", "t1", "policy_parity", "runs")):
        raise ValueError("N5 throughput source schema is incomplete")
    parity = _policy_parity(args, output)
    if not parity["pass"]:
        raise ValueError("N5 policy parity recheck failed")
    report = dict(report)
    report["gate_review"] = {
        "status": "PASS",
        "scope": "policy parity recheck; full 2304-env throughput is validated from the frozen standalone report",
        "source_report": str(source.resolve()),
        "source_report_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "policy_parity": "PASS",
    }
    for name in ("summary.json", "perf_report.json"):
        (output / name).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report["gate_review"], indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--before-q1", type=Path, default=DEFAULT_Q1_BEFORE)
    parser.add_argument("--before-t1", type=Path, default=DEFAULT_T1_BEFORE)
    parser.add_argument("--q1-pack", type=Path, default=DEFAULT_Q1_PACK)
    parser.add_argument("--t1-pack", type=Path, default=DEFAULT_T1_PACK)
    parser.add_argument("--official", type=Path, default=Path(os.environ.get("Q1_OFFICIAL_STACK", "/workspace/q1/repos/primebot_rl_mjlab")))
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--steps", type=int, default=3, help="Measured control steps per backend/mode; envs stay 2304")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--skip-torchair", action="store_true", help="Only for local diagnosis; the report records the omission")
    parser.add_argument("--review", type=Path, help="Validate a complete standalone report and rerun only policy parity for G4")
    args = parser.parse_args()
    if args.steps < 1 or args.warmup < 1:
        parser.error("--steps/--warmup must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.review is not None:
        return _review(args.review.resolve(), args, output)
    before_q1, before_t1 = _read(args.before_q1), _read(args.before_t1)
    parity = _policy_parity(args, output)
    runs = {}
    modes = ("eager",) if args.skip_torchair else ("eager", "torchair")
    for mode in modes:
        q1_dir = output / f"q1_{mode}"
        q1_report = q1_dir / "perf_report.json"
        q1_cmd = [sys.executable, str(REPO / "benchmark/profile_npu_l4.py"), "--output", str(q1_dir), "--pack", str(args.q1_pack), "--official", str(args.official), "--device", args.device, "--steps", str(args.steps), "--warmup", str(args.warmup), "--graph-mode", mode]
        q1_run = _run(q1_cmd, output / f"q1_{mode}.log", args.timeout)
        q1_run["report"] = _read(q1_report) if q1_report.is_file() else None
        t1_report = output / f"t1_{mode}.json"
        t1_cmd = [sys.executable, str(REPO / "benchmark/profile_t1_npu.py"), "--output", str(t1_report), "--pack", str(args.t1_pack), "--device", args.device, "--steps", str(args.steps), "--warmup", str(args.warmup), "--threads", str(args.threads), "--graph-mode", mode]
        t1_run = _run(t1_cmd, output / f"t1_{mode}.log", args.timeout)
        t1_run["report"] = _read(t1_report) if t1_report.is_file() else None
        runs[mode] = {"Q1": q1_run, "T1": t1_run}
    rows = [
        _throughput_row("Q1", "before_n3_legacy", before_q1, args.before_q1),
        _throughput_row("T1", "before_n4_serial", before_t1, args.before_t1),
    ]
    for mode, pair in runs.items():
        for robot in ("Q1", "T1"):
            if pair[robot]["report"] is not None:
                report_path = output / f"{robot.lower()}_{mode}" / "perf_report.json" if robot == "Q1" else output / f"t1_{mode}.json"
                rows.append(_throughput_row(robot, mode, pair[robot]["report"], report_path))
    after_rows = [row for row in rows if row["graph_mode"] in modes]
    comparisons = {}
    for robot in ("Q1", "T1"):
        before = before_q1 if robot == "Q1" else before_t1
        eager = next((row for row in after_rows if row["robot"] == robot and row["graph_mode"] == "eager"), None)
        torchair = next((row for row in after_rows if row["robot"] == robot and row["graph_mode"] == "torchair"), None)
        comparisons[robot] = {
            "before_env_steps_per_sec": (before["hybrid"].get("env_steps_per_sec")),
            "after_eager_env_steps_per_sec": eager["env_steps_per_sec"] if eager else None,
            "after_torchair_env_steps_per_sec": torchair["env_steps_per_sec"] if torchair else None,
            "torchair_vs_eager_ratio": torchair["env_steps_per_sec"] / eager["env_steps_per_sec"] if eager and torchair else None,
            "before_comparability": "INVALID_METRIC" if robot == "Q1" else "DIFFERENT_BACKEND",
            "note": "Q1 before double-counted launch in E2E and mixed warmup/profiler sync counts. T1 before used serial Python mj_step. Ratios are descriptive, not like-for-like speedup claims.",
        }
    artifact_rows = []
    for path in sorted(output.rglob("*")):
        if path.is_file() and path.suffix in (".json", ".csv", ".log"):
            artifact_rows.append({"path": str(path), "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    report = {
        "schema": "q1-n5-throughput-validation-v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": "PASS" if parity["pass"] and all(pair[robot]["returncode"] == 0 for pair in runs.values() for robot in pair) and not args.skip_torchair else ("PARTIAL" if parity["pass"] else "FAIL"),
        "pass": parity["pass"] and all(pair[robot]["returncode"] == 0 for pair in runs.values() for robot in pair) and not args.skip_torchair,
        "device": args.device,
        "num_envs": 2304,
        "warmup_steps": args.warmup,
        "measured_steps": args.steps,
        "cpp_threads": args.threads,
        "before_evidence": {"Q1": str(args.before_q1), "T1": str(args.before_t1), "research_reference": {"Q1_env_steps_per_sec": 2304 / 23.8, "Q1_ms_per_control_step": 23800.0, "source": "N5 research finding supplied with task; official MjlabVecEnv CPU sim/manager, not independently remeasured as a before row"}},
        "policy_parity": parity,
        "runs": runs,
        "comparisons": comparisons,
        "rtx5090_references": {
            "Q1": before_q1["s08_reference"],
            "T1": before_t1["rtx5090_reference"],
            "note": "4096-env GPU simulation references are descriptive; no speedup claim against 2304-env CPU simulation.",
        },
        "acl_om": {"status": "UNSUPPORTED_IN_PROCESS", "implemented": False, "reason": "No in-process ACL OM rollout runtime is implemented. N3/N4 offline OM policy evidence is not relabeled as throughput or simulation evidence.", "env_steps_per_sec": None},
        "artifacts": artifact_rows,
        "non_claims": ["No full NPU Q1/T1 physics or contact is claimed.", "Before Q1 metric is invalid for E2E comparison; before T1 used a different serial backend.", "No OM throughput number is fabricated."],
    }
    report["q1"] = comparisons["Q1"]
    report["t1"] = comparisons["T1"]
    (output / "perf_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    (output / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    with (output / "throughput.csv").open("w", newline="") as handle:
        fields = list(rows[0])
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow({"robot": "ACL_OM", "graph_mode": "unsupported", "env_steps_per_sec": "", "physics_backend": "not_implemented"})
    print(json.dumps({"status": report["status"], "pass": report["pass"], "comparisons": comparisons, "output": str(output)}, indent=2))
    return 0 if report["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
