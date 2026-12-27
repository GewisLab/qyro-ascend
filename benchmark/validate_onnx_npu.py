"""Validate Q1 GoldenPack ONNX and ATC-OM inference on Ascend NPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

REPO = Path(__file__).resolve().parents[1]
BATCHES = (1, 2, 63, 64, 129)


def _metric(actual: np.ndarray, expected: np.ndarray, atol: float, rtol: float) -> dict:
    if actual.shape != expected.shape or actual.size == 0:
        return {"max_abs": None, "rmse": None, "failed_elements": max(actual.size, expected.size), "pass": False}
    diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    tolerance = atol + rtol * np.abs(expected.astype(np.float64))
    failed = ~np.isfinite(diff) | (diff > tolerance)
    return {
        "max_abs": float(diff.max()) if diff.size else 0.0,
        "rmse": float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0,
        "failed_elements": int(np.count_nonzero(failed)),
        "pass": not bool(np.any(failed)),
    }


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


def _official_candidates(official: Path, mc_repo: Path | None = None) -> dict[str, Path]:
    mc_repo = mc_repo or Path(os.environ.get("Q1_MC_REPO", "/root/mc_framework_q1"))
    return {
        "q1_getUp_os": official / "logs/rsl_rl/q1_tracking/2026-10-10_17-46-17/q1_getUp_os.onnx",
        "q1_tracking_20261010": official / "logs/rsl_rl/q1_tracking/2026-10-10_17-46-17/2026-10-10_17-46-17.onnx",
        "q1_getUp_v4_0": mc_repo / "examples/configs/assets/rl_models/q1_getUp_v4.0_20260708.onnx",
        "q1_lie_v1_1": mc_repo / "examples/configs/assets/rl_models/q1_lie_v1.1_20260709.onnx",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pack", type=Path, default=REPO / "golden_packs/q1/c03c9c76358d2a75c425200f4cef80fd4f02e8a6")
    parser.add_argument("--official", type=Path, default=Path("/workspace/q1/repos/primebot_rl_mjlab"))
    parser.add_argument("--mc-repo", type=Path, default=Path(os.environ.get("Q1_MC_REPO", "/root/mc_framework_q1")))
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-2)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    pack = args.pack.resolve()
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "ascend/src"))
    from benchmark.gpu_precision import load_official_policy

    with np.load(pack / "d5_onnx_export.npz", allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
    with np.load(pack / "d5_official_onnx_suite.npz", allow_pickle=False) as archive:
        suite = {name: archive[name] for name in archive.files}
    manifest = json.loads((pack / "manifest.json").read_text())
    suite_meta = manifest["summaries"]["d5"]["official_onnx_suite"]
    atc = shutil.which("atc")
    result = {
        "schema": "q1-onnx-npu-parity-v2",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "device": "npu:0",
        "status": "RUNNING",
        "pack": str(pack),
        "toolchain": {
            "atc": atc,
            "onnxruntime_providers": ort.get_available_providers(),
            "acl": True,
        },
        "models": {},
        "non_claims": [
            "Static OM models are used per batch; this is not a single dynamic-batch OM.",
            "CPU ONNX Runtime provider is not an NPU provider.",
            "Missing official ONNX files are explicit blockers and are never substituted.",
        ],
    }
    npu_policies = {
        "trained": load_official_policy(str(pack / "checkpoint.pt"), "npu:0").eval(),
        "random_init": load_official_policy(str(pack / "init_checkpoint.pt"), "npu:0").eval(),
    }
    model_specs = []
    for variant, prefix, onnx_name in (
        ("trained", "", "policy.onnx"),
        ("random_init", "init_", "policy_init.onnx"),
    ):
        model_specs.append({
            "name": variant,
            "path": pack / onnx_name,
            "prefix": prefix,
            "batches": BATCHES,
            "expected": {str(batch): data[f"{prefix}b{batch}_CPUExecutionProvider"] for batch in BATCHES},
            "npu_policy": npu_policies[variant],
            "expected_sha256": None,
        })
    for name, path in _official_candidates(args.official.resolve(), args.mc_repo.resolve()).items():
        model_specs.append({
            "name": f"official/{name}",
            "path": path,
            "prefix": None,
            "batches": (1,),
            "expected": {"1": suite[f"{name}_b1_cpu"]},
            "npu_policy": None,
            "expected_sha256": suite_meta[name]["sha256"],
        })

    overall = True
    with torch.inference_mode():
        for spec in model_specs:
            name = spec["name"]
            row = {"path": str(spec["path"]), "batches": {}}
            result["models"][name] = row
            if not spec["path"].exists():
                row["status"] = "BLOCKED"
                row["reason"] = "model_missing"
                if spec["expected_sha256"]:
                    row["expected_sha256"] = spec["expected_sha256"]
                overall = False
                continue
            actual_sha = hashlib.sha256(spec["path"].read_bytes()).hexdigest()
            row["sha256"] = actual_sha
            if spec["expected_sha256"] and actual_sha != spec["expected_sha256"]:
                row["status"] = "BLOCKED"
                row["reason"] = "sha256_mismatch"
                row["expected_sha256"] = spec["expected_sha256"]
                overall = False
                continue
            session = ort.InferenceSession(str(spec["path"]), providers=["CPUExecutionProvider"])
            for batch in spec["batches"]:
                batch_row = {}
                row["batches"][str(batch)] = batch_row
                if spec["prefix"] is not None:
                    obs = data[f"{spec['prefix']}b{batch}_input"]
                    feed = {session.get_inputs()[0].name: obs}
                    npu_action = spec["npu_policy"](torch.from_numpy(obs).to("npu:0")).cpu().numpy()
                    batch_row["cpu_vs_npu"] = _metric(
                        npu_action, data[f"{spec['prefix']}b{batch}_torch_cpu"], args.atol, args.rtol
                    )
                else:
                    feed = _ort_inputs(session, batch, 842)
                cpu_outputs = session.run([item.name for item in session.get_outputs()], feed)
                batch_row["ort_cpu_vs_golden"] = _metric(
                    cpu_outputs[0], spec["expected"][str(batch)], args.atol, args.rtol
                )
                if atc is None:
                    batch_row["conversion"] = {"status": "BLOCKED", "reason": "atc not found"}
                    overall = False
                    continue
                input_shapes = []
                for inp in session.get_inputs():
                    dims = [
                        batch if i == 0 and (isinstance(dim, str) or dim is None)
                        else (int(dim) if isinstance(dim, int) and dim > 0 else 1)
                        for i, dim in enumerate(inp.shape)
                    ]
                    input_shapes.append(f"--input_shape={inp.name}:{','.join(map(str, dims))}")
                om_base = Path(tempfile.mkdtemp(prefix=f"q1_om_{name.replace('/', '_')}_b{batch}_")) / f"policy_b{batch}"
                command = [
                    atc,
                    f"--model={spec['path']}",
                    "--framework=5",
                    *input_shapes,
                    f"--output={om_base}",
                    "--soc_version=Ascend910_9382",
                    "--precision_mode=must_keep_origin_dtype",
                ]
                converted = subprocess.run(command, check=False, capture_output=True, text=True, timeout=300, cwd=om_base.parent)
                (output / f"atc_{name.replace('/', '_')}_b{batch}.log").write_text(converted.stdout + converted.stderr)
                batch_row["conversion"] = {
                    "command": command,
                    "returncode": converted.returncode,
                    "om_path": str(om_base.with_suffix(".om")),
                }
                if converted.returncode != 0:
                    overall = False
                    continue
                input_path = output / f"input_{name.replace('/', '_')}_b{batch}.npz"
                om_output_path = output / f"om_output_{name.replace('/', '_')}_b{batch}.npz"
                np.savez(input_path, **feed)
                infer_command = [
                    sys.executable,
                    str(REPO / "benchmark/acl_om_infer.py"),
                    "--model",
                    str(om_base.with_suffix(".om")),
                    "--output",
                    str(om_output_path),
                    "--batch",
                    str(batch),
                ]
                for inp in session.get_inputs():
                    infer_command.extend(["--input", str(input_path), "--input-name", inp.name])
                inferred = subprocess.run(infer_command, check=False, capture_output=True, text=True, timeout=120)
                (output / f"acl_{name.replace('/', '_')}_b{batch}.log").write_text(inferred.stdout + inferred.stderr)
                batch_row["inference"] = {"command": infer_command, "returncode": inferred.returncode}
                if inferred.returncode != 0:
                    overall = False
                    continue
                with np.load(om_output_path, allow_pickle=False) as archive:
                    om_outputs = [archive[name] for name in archive.files]
                if len(om_outputs) != len(session.get_outputs()):
                    raise RuntimeError("OM output count does not match ONNX")
                om_action = om_outputs[0]
                batch_row["om_vs_cpu"] = _metric(om_action, cpu_outputs[0], args.atol, args.rtol)
                batch_row["om_all_outputs_vs_cpu"] = all(
                    _metric(actual, expected, args.atol, args.rtol)["pass"]
                    for item, actual, expected in zip(session.get_outputs(), om_outputs, cpu_outputs, strict=True)
                )
                if spec["npu_policy"] is not None:
                    batch_row["om_vs_npu"] = _metric(om_action, npu_action, args.atol, args.rtol)
                overall = overall and batch_row["ort_cpu_vs_golden"]["pass"] and batch_row["om_vs_cpu"]["pass"]
                overall = overall and batch_row["om_all_outputs_vs_cpu"]
                if spec["npu_policy"] is not None:
                    overall = overall and batch_row["cpu_vs_npu"]["pass"] and batch_row["om_vs_npu"]["pass"]
            if "status" not in row:
                row["status"] = "PASS" if all(
                    batch.get("conversion", {}).get("returncode") == 0
                    and batch.get("inference", {}).get("returncode") == 0
                    and batch.get("om_vs_cpu", {}).get("pass", False)
                    for batch in row["batches"].values()
                ) else "BLOCKED"
    result["status"] = "PASS" if overall else "BLOCKED"
    result["pass"] = overall
    (output / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if overall else 2


if __name__ == "__main__":
    raise SystemExit(main())
