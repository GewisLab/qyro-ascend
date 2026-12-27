"""Real short N5 Q1 PPO run, final-policy ONNX export and static ACL OM parity.

The existing trainer is invoked through its public CLI entry via ``python -c``.
Observation-only wrappers capture real tensors; no training, physics or backend
code is modified. Failures are recorded as BLOCKED with subprocess evidence.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OFFICIAL = Path("/workspace/q1/repos/primebot_rl_mjlab")
OBS_DIM = 119
ACT_DIM = 22


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(_json_safe(payload), indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _cann_env() -> dict[str, str]:
    """Propagate CANN Python modules even when the caller overrides PYTHONPATH."""
    env = os.environ.copy()
    home = Path(env.get("ASCEND_HOME_PATH", "/usr/local/Ascend/cann-9.2.0"))
    latest = Path(env.get("ASCEND_TOOLKIT_LATEST_HOME", "/usr/local/Ascend/ascend-toolkit/latest"))
    paths = [str(home / "python/site-packages"), str(home / "opp/built-in/op_impl/ai_core/tbe"),
             str(latest / "python/site-packages"), str(latest / "opp/built-in/op_impl/ai_core/tbe"),
             env.get("PYTHONPATH", "")]
    env["PYTHONPATH"] = os.pathsep.join(path for path in paths if path)
    env["ASCEND_HOME_PATH"] = str(home)
    return env


def _finite(values) -> bool:
    import numpy as np

    return bool(np.isfinite(np.asarray(values)).all())


def _metric(actual, expected, atol: float, rtol: float) -> dict:
    import numpy as np

    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    if actual.shape != expected.shape or not actual.size:
        return {"pass": False, "reason": "shape mismatch or empty", "max_abs": None}
    diff = np.abs(actual - expected)
    failed = ~np.isfinite(diff) | (diff > atol + rtol * np.abs(expected))
    return {
        "pass": not bool(failed.any()),
        "atol": atol,
        "rtol": rtol,
        "max_abs": float(diff.max()),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "failed_elements": int(failed.sum()),
    }


def _training_child(output: Path, iterations: int, num_envs: int, steps: int, workers: int,
                    cpp_threads: int, logdir: Path, seed: int) -> int:
    """Instrument, then call the unmodified training CLI main()."""
    import numpy as np
    import torch

    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "ascend/src"))
    sys.path.insert(0, str(OFFICIAL))
    sys.path.insert(0, str(OFFICIAL.parent / "mjlab/src"))
    from q1_ascend.training import ppo
    from q1_ascend.training.cli import main

    if not torch.npu.is_available() or torch.npu.get_device_name(0) != "Ascend910_9382":
        raise RuntimeError("a real Ascend 910B NPU is required; no fallback is permitted")
    torch.npu.set_device(0)
    stop = threading.Event()
    samples: list[dict] = []

    def sample_memory() -> None:
        while not stop.is_set():
            try:
                samples.append({
                    "time": time.time(),
                    "allocated_bytes": int(torch.npu.memory_allocated(0)),
                    "reserved_bytes": int(torch.npu.memory_reserved(0)),
                })
            except Exception as exc:  # noqa: BLE001 - retained as evidence, not hidden
                samples.append({"time": time.time(), "error": str(exc)})
                return
            stop.wait(0.2)

    sampler = threading.Thread(target=sample_memory, name="n5-npu-memory", daemon=True)
    sampler.start()
    state: dict = {"iteration_count": 0, "checkpoint_metrics": [], "observations": [],
                   "errors": [], "checkpoint_paths": []}
    current: dict = {}
    original_normalizer = ppo.EmpiricalNormalizer.__call__
    original_loss = ppo.ppo_loss
    from q1_ascend.kernels import ppo_ops
    from q1_ascend.runtime import checkpoint as checkpoint_module

    original_gae = ppo_ops.gae_advantages
    original_step = torch.optim.Adam.step

    @torch.no_grad()
    def normalizer_call(self, obs):
        result = original_normalizer(self, obs)
        # Copy actual observations before normalization for an independent oracle.
        state["observations"].append(obs.detach().cpu().numpy().astype(np.float64))
        current["normalizer"] = {
            "count": float(self.count),
            "mean_finite": _finite(self.mean.detach().cpu().numpy()),
            "var_finite": _finite(self.var.detach().cpu().numpy()),
            "var_nonnegative": bool((self.var.detach().cpu().numpy() >= 0).all()),
            "normalized_finite": _finite(result.detach().cpu().numpy()),
        }
        return result

    def observed_loss(*args, **kwargs):
        loss, metrics = original_loss(*args, **kwargs)
        rows = current.setdefault("updates", [])
        rows.append({
            "batch_size": int(args[1].shape[0]),
            "obs_shape": list(args[1].shape),
            "action_shape": list(args[2].shape),
            "loss": float(loss.detach().cpu()),
            "loss_finite": _finite(loss.detach().cpu().numpy()),
            **{key: float(value.detach().cpu()) for key, value in metrics.items()},
        })
        return loss, metrics

    def observed_gae(rew, done, values, last_value, *args, **kwargs):
        adv, returns = original_gae(rew, done, values, last_value, *args, **kwargs)
        batch = rew.detach().cpu().numpy()
        current.update({
            "iteration": state["iteration_count"] + 1,
            "rollout_shape": list(rew.shape),
            "env_steps": int(rew.numel()),
            "reward_mean": float(batch.mean()),
            "reward_std": float(batch.std()),
            "reward_min": float(batch.min()),
            "reward_max": float(batch.max()),
            "reward_finite": _finite(batch),
            "done_finite": _finite(done.detach().cpu().numpy()),
            "advantages_finite": _finite(adv.detach().cpu().numpy()),
            "returns_finite": _finite(returns.detach().cpu().numpy()),
            "updates": [],
        })
        state["iteration_count"] = current["iteration"]
        return adv, returns

    def observed_step(self, *args, **kwargs):
        gradients = [p.grad.detach().cpu().numpy() for group in self.param_groups
                     for p in group["params"] if p.grad is not None]
        finite = bool(gradients) and all(_finite(g) for g in gradients)
        grad_norm = float(np.sqrt(sum(np.sum(g.astype(np.float64) ** 2) for g in gradients))) if gradients else None
        current.setdefault("gradients", []).append({
            "count": len(gradients), "finite": finite, "grad_norm": grad_norm,
            "grad_norm_finite": grad_norm is not None and math.isfinite(grad_norm),
        })
        result = original_step(self, *args, **kwargs)
        parameter_finite = all(_finite(p.detach().cpu().numpy()) for group in self.param_groups
                               for p in group["params"])
        current["gradients"][-1]["parameters_finite_after_step"] = parameter_finite
        return result

    original_csv_writer = csv.writer

    def finalize_iteration(checkpoint: Path | None = None) -> None:
        row = dict(current)
        row["iteration"] = int(row["iteration"])
        if checkpoint is not None:
            row["checkpoint"] = str(checkpoint.resolve())
            row["checkpoint_iteration"] = row["iteration"]
        row["updates_finite"] = bool(row.get("updates")) and all(
            u["loss_finite"] and all(math.isfinite(u[k]) for k in
                                    ("policy", "value", "entropy", "kl", "clip_frac"))
            for u in row["updates"])
        row["gradients_finite"] = bool(row.get("gradients")) and all(
            g["finite"] and g["grad_norm_finite"] and g["parameters_finite_after_step"]
            for g in row["gradients"])
        row["finite"] = all(row[k] for k in (
            "reward_finite", "done_finite", "advantages_finite", "returns_finite",
            "updates_finite", "gradients_finite")) and all(
            row["normalizer"][k] for k in
            ("mean_finite", "var_finite", "var_nonnegative", "normalized_finite"))
        rows = state["checkpoint_metrics"]
        if rows and rows[-1]["iteration"] == row["iteration"]:
            rows[-1] = row
        else:
            rows.append(row)
        _write_json(output / "training_metrics.partial.json",
                    {key: value for key, value in state.items() if key != "observations"})

    class ObservedCsvWriter:
        def __init__(self, *args, **kwargs):
            self.writer = original_csv_writer(*args, **kwargs)

        def writerow(self, values):
            self.writer.writerow(values)
            # The existing trainer emits one 11-column row per completed PPO
            # iteration, after rollout and all optimizer updates.
            if current and len(values) == 11 and current.get("iteration") == int(values[0]):
                finalize_iteration()

    def observed_save(path, model, normalizer, iteration, config, **kwargs):
        checkpoint_module._original_n5_save_checkpoint(
            path, model, normalizer, iteration, config, **kwargs)
        checkpoint = Path(path).resolve()
        state["checkpoint_paths"].append(str(checkpoint))
        finalize_iteration(checkpoint)

    checkpoint_module._original_n5_save_checkpoint = checkpoint_module.save_checkpoint
    ppo.EmpiricalNormalizer.__call__ = normalizer_call
    ppo.ppo_loss = observed_loss
    ppo_ops.gae_advantages = observed_gae
    torch.optim.Adam.step = observed_step
    checkpoint_module.save_checkpoint = observed_save
    csv.writer = ObservedCsvWriter
    argv = ["run_n5_ppo", "--num-envs", str(num_envs), "--workers", str(workers),
            "--iterations", str(iterations), "--steps-per-env", str(steps),
            "--device", "npu:0", "--backend", "native", "--physics-backend", "cpp",
            "--cpp-threads", str(cpp_threads), "--post-devices", "npu:0",
            "--post-mode", "main", "--gae-backend", "torch", "--save-every", str(iterations),
            "--logdir", str(logdir), "--seed", str(seed)]
    started = time.time()
    try:
        sys.argv = argv
        main()
        state["status"] = "PASS" if state["iteration_count"] == iterations else "BLOCKED"
    except BaseException as exc:  # noqa: BLE001 - preserve failures in evidence
        state["status"] = "BLOCKED"
        state["errors"].append({"type": type(exc).__name__, "message": str(exc),
                                "traceback": traceback.format_exc()})
        traceback.print_exc()
    finally:
        stop.set()
        sampler.join(timeout=5)
        ppo.EmpiricalNormalizer.__call__ = original_normalizer
        ppo.ppo_loss = original_loss
        ppo_ops.gae_advantages = original_gae
        torch.optim.Adam.step = original_step
        checkpoint_module.save_checkpoint = checkpoint_module._original_n5_save_checkpoint
        csv.writer = original_csv_writer
        state["npu_memory"] = {"interval_seconds": 0.2, "samples": samples}
        if samples and all("allocated_bytes" in s for s in samples):
            state["npu_memory"].update({
                "allocated_max_bytes": max(s["allocated_bytes"] for s in samples),
                "reserved_max_bytes": max(s["reserved_bytes"] for s in samples),
                "sample_count": len(samples),
            })
        state["elapsed_seconds"] = time.time() - started
        state["cli_argv"] = argv
        # Preserve the actual raw rollout observations for independent Welford.
        if state["observations"]:
            np.savez(output / "rollout_observations.npz",
                     **{f"step_{i:04d}": obs for i, obs in enumerate(state.pop("observations"))})
        _write_json(output / "training_metrics.json", state)
    return 0 if state["status"] == "PASS" else 2


def _export_policy(output: Path, checkpoint: Path, metrics_path: Path, batch: int,
                   atol: float, rtol: float) -> dict:
    """Export normalizer+actor as float32 static ONNX, convert with ATC, run ACL."""
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch

    try:
        import torch_npu  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("torch_npu is required for real NPU parity") from exc

    sys.path.insert(0, str(REPO / "ascend/src"))
    from q1_ascend.runtime.checkpoint import load_checkpoint
    from q1_ascend.training.ppo import ActorCritic, EmpiricalNormalizer

    ck = load_checkpoint(checkpoint, map_location="cpu")
    hidden = tuple(ck.config["hidden"])
    net = ActorCritic(OBS_DIM, ACT_DIM, hidden)
    net.load_state_dict(ck.model_state, strict=True)
    net.eval()
    if ck.normalizer is None:
        raise ValueError("checkpoint has no normalizer")
    normalizer = EmpiricalNormalizer(OBS_DIM, "cpu")
    normalizer.mean = ck.normalizer["mean"].float()
    normalizer.var = ck.normalizer["var"].float()
    normalizer.count = float(ck.normalizer["count"])

    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mean = torch.nn.Parameter(normalizer.mean.clone(), requires_grad=False)
            self.var = torch.nn.Parameter(normalizer.var.clone(), requires_grad=False)
            self.eps = normalizer.eps
            self.actor = torch.nn.Sequential(*list(net.actor.children()))

        def forward(self, obs):
            return self.actor((obs - self.mean) / torch.sqrt(self.var + self.eps))

    policy = Policy().eval()
    if not all(_finite(p.detach().numpy()) for p in policy.parameters()):
        raise ValueError("non-finite policy parameters")
    with np.load(metrics_path.parent / "rollout_observations.npz", allow_pickle=False) as data:
        keys = sorted(data.files)
        obs = np.concatenate([data[keys[0]], data[keys[len(keys) // 2]], data[keys[-1]]])
    obs = np.ascontiguousarray(obs[:batch], dtype=np.float32)
    if obs.shape != (batch, OBS_DIM):
        raise ValueError(f"real rollout obs shape {obs.shape}")
    if not _finite(obs):
        raise ValueError("non-finite real rollout observations")
    np.save(output / "parity_input.npy", obs)
    with torch.inference_mode():
        expected = policy(torch.from_numpy(obs)).numpy()
    np.save(output / "parity_torch.npy", expected)
    onnx_path = output / "policy.onnx"
    torch.onnx.export(policy, torch.from_numpy(obs), str(onnx_path), opset_version=17,
                      input_names=["obs"], output_names=["action"], dynamic_axes=None,
                      do_constant_folding=True)
    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)
    dims = [[d.dim_value for d in i.type.tensor_type.shape.dim] for i in model.graph.input]
    out_dims = [[d.dim_value for d in o.type.tensor_type.shape.dim] for o in model.graph.output]
    if dims != [[batch, OBS_DIM]] or out_dims != [[batch, ACT_DIM]]:
        raise ValueError(f"unexpected ONNX dimensions: {dims} -> {out_dims}")
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_output = session.run(["action"], {"obs": obs})[0]
    parity = {
        "onnx_vs_torch": _metric(ort_output, expected, atol, rtol),
        "input": {"shape": list(obs.shape), "dtype": "float32", "source": "actual_rollout_observations"},
        "onnx_input_dims": dims,
        "onnx_output_dims": out_dims,
        "onnx_opset": 17,
    }
    atc = shutil.which("atc")
    if atc is None:
        latest = Path("/usr/local/Ascend/ascend-toolkit/latest/bin/atc")
        atc = str(latest) if latest.exists() else None
    om_path = output / "policy.om"
    if atc is None:
        parity["conversion"] = {"status": "BLOCKED", "reason": "atc not found"}
        return parity
    command = [atc, f"--model={onnx_path}", "--framework=5", f"--input_shape=obs:{batch},{OBS_DIM}",
               f"--output={output / 'policy'}", "--soc_version=Ascend910_9382",
               "--precision_mode=must_keep_origin_dtype"]
    converted = subprocess.run(command, check=False, capture_output=True, text=True, timeout=300,
                               cwd=output, env=_cann_env())
    (output / "atc.log").write_text(converted.stdout + converted.stderr)
    parity["conversion"] = {"command": command, "returncode": converted.returncode,
                            "om": str(om_path), "log": str(output / "atc.log"),
                            "precision_mode": "must_keep_origin_dtype"}
    if converted.returncode != 0 or not om_path.exists():
        parity["conversion"]["status"] = "BLOCKED"
        return parity
    parity["conversion"]["status"] = "PASS"
    with torch.inference_mode():
        npu_expected = policy.to("npu:0")(torch.from_numpy(obs).to("npu:0")).cpu().numpy()
    parity["torch_npu_vs_cpu"] = _metric(npu_expected, expected, atol, rtol)
    acl_output = output / "parity_om.npy"
    infer = [sys.executable, str(REPO / "benchmark/acl_om_infer.py"), "--model", str(om_path),
             "--input", str(output / "parity_input.npy"), "--output", str(acl_output),
             "--batch", str(batch), "--obs-dim", str(OBS_DIM), "--act-dim", str(ACT_DIM)]
    inferred = subprocess.run(infer, check=False, capture_output=True, text=True, timeout=180,
                              cwd=output, env=_cann_env())
    (output / "acl.log").write_text(inferred.stdout + inferred.stderr)
    parity["acl"] = {"command": infer, "returncode": inferred.returncode,
                     "log": str(output / "acl.log")}
    if inferred.returncode != 0 or not acl_output.exists():
        parity["acl"]["status"] = "BLOCKED"
        return parity
    parity["acl"]["status"] = "PASS"
    om_output = np.load(acl_output, allow_pickle=False)
    if om_output.shape != (batch, ACT_DIM) or om_output.dtype != np.float32:
        raise ValueError(f"unexpected OM output {om_output.shape}/{om_output.dtype}")
    parity["om_vs_onnx"] = _metric(om_output, ort_output, atol, rtol)
    parity["om_vs_torch"] = _metric(om_output, expected, atol, rtol)
    parity["om_vs_torch_npu"] = _metric(om_output, npu_expected, atol, rtol)
    parity["om_dtype"] = str(om_output.dtype)
    return parity


def _welford(metrics_path: Path) -> dict:
    """Independent float64 Welford over the captured real rollout observations."""
    import numpy as np

    count = 0
    mean = np.zeros(OBS_DIM, dtype=np.float64)
    m2 = np.zeros(OBS_DIM, dtype=np.float64)
    with np.load(metrics_path.parent / "rollout_observations.npz", allow_pickle=False) as data:
        for key in sorted(data.files):
            for row in data[key]:
                count += 1
                delta = row - mean
                mean += delta / count
                m2 += delta * (row - mean)
    metrics = json.loads(metrics_path.read_text())
    checkpoints = metrics.get("checkpoint_paths", [])
    if not checkpoints:
        return {"status": "BLOCKED", "count": count, "reason": "no checkpoint"}
    import torch

    # The trainer normalizes every actual rollout step; the final bootstrap uses
    # normalize_only and must not increment the count.
    ck = torch.load(checkpoints[-1], map_location="cpu", weights_only=False)
    nd = ck["normalizer"]
    expected_count = float(nd["count"])
    expected_mean = np.asarray(nd["mean"], dtype=np.float64)
    expected_var = np.asarray(nd["var"], dtype=np.float64)
    mean_metric = _metric(mean, expected_mean, 1e-5, 0.01)
    var_metric = _metric(m2 / count, expected_var, 1e-5, 0.01)
    passed = count == expected_count and mean_metric["pass"] and var_metric["pass"]
    return {"status": "PASS" if passed else "BLOCKED", "count": count,
            "checkpoint_count": expected_count, "mean": mean.tolist(),
            "var": (m2 / count).tolist(), "mean_vs_checkpoint": mean_metric,
            "var_vs_checkpoint": var_metric}


def _run_training(args, output: Path) -> dict:
    logdir = output / "training_logs"
    logdir.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-c",
               ("from benchmark.run_n5_ppo import _training_child; "
                "from pathlib import Path; raise SystemExit(_training_child("
                f"Path({str(output)!r}), {args.iterations}, {args.num_envs}, {args.steps}, "
                f"{args.workers}, {args.cpp_threads}, Path({str(logdir)!r}), {args.seed}))"),
               "--device", "npu:0"]
    env = _cann_env()
    env["PYTHONPATH"] = os.pathsep.join([str(REPO), str(REPO / "ascend/src"), str(OFFICIAL),
                                       str(OFFICIAL.parent / "mjlab/src"), env["PYTHONPATH"]])
    env.update({"PRIMEBOT_DEVICE": "npu:0", "Q1_XML": str(OFFICIAL / "src/assets/robots/q1_v3/xml/q1_v3_mc_without_scene.xml"),
                "Q1_MOTION": str(OFFICIAL / "src/assets/motions/q1/q1_getUp.npz"),
                "OMP_NUM_THREADS": str(args.cpp_threads), "MKL_NUM_THREADS": str(args.cpp_threads)})
    started = time.time()
    completed = subprocess.run(command, check=False, capture_output=True, text=True, env=env, cwd=REPO,
                               timeout=args.timeout)
    (output / "training.log").write_text(completed.stdout + completed.stderr)
    return {"command": command, "returncode": completed.returncode,
            "elapsed_seconds": time.time() - started, "log": str(output / "training.log"),
            "status": "PASS" if completed.returncode == 0 else "BLOCKED"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=20, choices=range(20, 31))
    parser.add_argument("--num-envs", type=int, default=64, choices=range(64, 257))
    parser.add_argument("--steps", type=int, default=8, choices=range(8, 17))
    parser.add_argument("--workers", type=int, default=2, choices=range(1, 5))
    parser.add_argument("--cpp-threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch", type=int, default=64, choices=(1, 2, 16, 64, 256))
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=0.01)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "schema": "n5-ppo-e2e-v1", "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": "RUNNING", "device": "npu:0", "iterations": 0, "finite": False,
        "checkpoint": None, "onnx": None, "om": None, "errors": [],
        "configuration": {"iterations": args.iterations, "num_envs": args.num_envs,
                          "steps_per_env": args.steps, "workers": args.workers,
                          "cpp_threads": args.cpp_threads, "seed": args.seed,
                          "physics_backend": "cpp", "backend": "native",
                          "static_batch": args.batch, "atol": args.atol, "rtol": args.rtol},
        "non_claims": ["CPU C++ MuJoCo physics; not NPU contact/constraint physics.",
                       "Static-batch OM only; no dynamic-batch OM claim.",
                       "Short PPO smoke validates optimization, not locomotion convergence."],
    }
    metrics_path = output / "training_metrics.json"
    try:
        summary["training"] = _run_training(args, output)
        if not metrics_path.exists():
            raise RuntimeError("training produced no metrics evidence")
        metrics = json.loads(metrics_path.read_text())
        summary["iterations"] = metrics.get("iteration_count", 0)
        checkpoint_metrics = metrics.get("checkpoint_metrics", [])
        summary["finite"] = bool(checkpoint_metrics) and all(
            row["finite"] for row in checkpoint_metrics)
        summary["metrics"] = metrics
        summary["welford"] = _welford(metrics_path)
        checkpoints = metrics.get("checkpoint_paths", [])
        summary["checkpoint"] = checkpoints[-1] if checkpoints else None
        if summary["training"]["returncode"] != 0:
            raise RuntimeError(f"training failed; see {output / 'training.log'}")
        if summary["iterations"] != args.iterations or not summary["finite"]:
            raise RuntimeError("training did not produce all finite iterations")
        if summary["welford"]["status"] != "PASS":
            raise RuntimeError("independent Welford checkpoint verification failed")
        summary["onnx"] = str(output / "policy.onnx")
        summary["om"] = str(output / "policy.om") if (output / "policy.om").exists() else None
        parity = _export_policy(output, Path(summary["checkpoint"]), metrics_path, args.batch,
                                args.atol, args.rtol)
        summary["parity"] = parity
        checks = [parity.get("onnx_vs_torch", {}).get("pass", False),
                  parity.get("torch_npu_vs_cpu", {}).get("pass", False),
                  parity.get("om_vs_onnx", {}).get("pass", False),
                  parity.get("om_vs_torch", {}).get("pass", False),
                  parity.get("om_vs_torch_npu", {}).get("pass", False),
                  parity.get("conversion", {}).get("status") == "PASS",
                  parity.get("acl", {}).get("status") == "PASS"]
        if not all(checks):
            raise RuntimeError("ONNX/OM/ACL parity failed; see summary parity evidence")
        summary["status"] = "PASS"
    except Exception as exc:  # noqa: BLE001 - failures become BLOCKED evidence
        summary["status"] = "BLOCKED"
        summary["errors"].append({"type": type(exc).__name__, "message": str(exc),
                                  "traceback": traceback.format_exc()})
    summary["generated_at_utc"] = datetime.now(UTC).isoformat()
    summary["pass"] = summary["status"] == "PASS"
    _write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False))
    return 0 if summary["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
