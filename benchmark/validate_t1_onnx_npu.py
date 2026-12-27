"""Validate T1 GoldenPack ONNX and ATC-OM inference on Ascend NPU."""

from __future__ import annotations

import argparse
import json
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, default=REPO / "golden_packs/t1/fcf05c563dc6fad857f4c6f15acc1864de0214fc")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-2)
    args = parser.parse_args()
    pack = args.pack.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "ascend/src"))
    from benchmark.replay_t1_golden_pack_npu import _load_policy, _verify_pack

    _verify_pack(pack)
    with np.load(pack / "d5_onnx_export.npz", allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
    policy = _load_policy(pack / "checkpoint.pt", "npu:0")
    session = ort.InferenceSession(str(pack / "policy.onnx"), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    atc = shutil.which("atc")
    result = {
        "schema": "t1-onnx-npu-parity-v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "device": "npu:0",
        "pack": str(pack),
        "status": "RUNNING",
        "toolchain": {"atc": atc, "onnxruntime_providers": ort.get_available_providers(), "acl": True},
        "models": {"t1_policy": {"path": str(pack / "policy.onnx"), "batches": {}}},
        "non_claims": [
            "Static OM models are used per batch; this is not a single dynamic-batch OM.",
            "CPU ONNX Runtime provider is not an NPU provider.",
            "T1 obs_dim remains None in embodiments/t1.py; 58 is pack-inferred only.",
        ],
    }
    overall = True
    with torch.inference_mode():
        for batch in BATCHES:
            row = {}
            result["models"]["t1_policy"]["batches"][str(batch)] = row
            obs = data[f"b{batch}_input"]
            npu = policy(torch.from_numpy(obs).to("npu:0")).cpu().numpy()
            cpu = session.run([session.get_outputs()[0].name], {input_name: obs})[0]
            row["cpu_vs_npu"] = _metric(npu, data[f"b{batch}_torch_cpu"], args.atol, args.rtol)
            row["ort_cpu_vs_golden"] = _metric(cpu, data[f"b{batch}_CPUExecutionProvider"], args.atol, args.rtol)
            if atc is None:
                row["conversion"] = {"status": "BLOCKED", "reason": "atc not found"}
                overall = False
                continue
            om_base = Path(tempfile.mkdtemp(prefix=f"t1_om_b{batch}_")) / f"policy_b{batch}"
            command = [
                atc,
                f"--model={pack / 'policy.onnx'}",
                "--framework=5",
                f"--input_shape={input_name}:{batch},58",
                f"--output={om_base}",
                "--soc_version=Ascend910_9382",
                "--precision_mode=must_keep_origin_dtype",
            ]
            converted = subprocess.run(command, check=False, capture_output=True, text=True, timeout=300, cwd=om_base.parent)
            (output / f"atc_b{batch}.log").write_text(converted.stdout + converted.stderr)
            row["conversion"] = {"command": command, "returncode": converted.returncode, "om_path": str(om_base.with_suffix(".om"))}
            if converted.returncode != 0:
                overall = False
                continue
            input_path = output / f"input_b{batch}.npy"
            om_output_path = output / f"om_output_b{batch}.npy"
            np.save(input_path, obs)
            infer_command = [
                sys.executable,
                str(REPO / "benchmark/acl_om_infer.py"),
                "--model",
                str(om_base.with_suffix(".om")),
                "--input",
                str(input_path),
                "--output",
                str(om_output_path),
                "--batch",
                str(batch),
                "--obs-dim",
                "58",
                "--act-dim",
                "14",
            ]
            inferred = subprocess.run(infer_command, check=False, capture_output=True, text=True, timeout=120)
            (output / f"acl_b{batch}.log").write_text(inferred.stdout + inferred.stderr)
            row["inference"] = {"command": infer_command, "returncode": inferred.returncode}
            if inferred.returncode != 0:
                overall = False
                continue
            om_action = np.load(om_output_path)
            row["om_vs_cpu"] = _metric(om_action, cpu, args.atol, args.rtol)
            row["om_vs_npu"] = _metric(om_action, npu, args.atol, args.rtol)
            overall = overall and row["cpu_vs_npu"]["pass"] and row["ort_cpu_vs_golden"]["pass"]
            overall = overall and row["om_vs_cpu"]["pass"] and row["om_vs_npu"]["pass"]
    result["models"]["t1_policy"]["status"] = "PASS" if overall else "BLOCKED"
    result["status"] = "PASS" if overall else "BLOCKED"
    result["pass"] = overall
    (output / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if overall else 2


if __name__ == "__main__":
    raise SystemExit(main())
