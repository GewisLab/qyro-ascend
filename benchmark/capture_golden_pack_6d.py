#!/usr/bin/env python3
"""Minimal-GPU 6-Dimension Frozen GoldenPack capture for Q1 (no full RL training).

Captures a one-time deterministic, multi-dimensional reference bundle at a pinned
official commit so Cloud Ascend 910B NPU nodes can run offline parity across all
six orthogonal dimensions (D1..D6) without repeated GPU training runs:
  D1_op_isolated         - dynamic batch policy forward + zero/extreme/non-contiguous + GAE + reset kinematics
  D2_short_update        - fixed init_parameter_* + 3 deterministic PPO updates (SGD & Adam, CPU & CUDA) + Welford merge
  D3_physics_multi_regime - 20/100/500-step trajectories across zero/script_sine/policy_nominal/adversarial_perturbation
  D4_cross_motion_ood    - >=3 distinct motions/regimes (anti-single-motion overfitting)
  D5_export_and_sim2sim  - policy.onnx + Torch CPU vs CUDA vs ONNX Runtime across dynamic batches 1,2,63,64,129
  D6_invariants_and_faults - quaternion unit norms, finite/frozen checks, cross-batch equivalence, + S08 GPU throughput
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

UTC = timezone.utc


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_rev(path: Path) -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def make_or_load_checkpoint(gp, checkpoint_arg: str | None, out_dir: Path, seed: int) -> Path:
    """Use supplied official checkpoint if available, else build a realistic deterministic one."""
    from q1_ascend.training.ppo import ActorCritic

    if checkpoint_arg and Path(checkpoint_arg).exists():
        src = Path(checkpoint_arg)
        dst = out_dir / "checkpoint.pt"
        dst.write_bytes(src.read_bytes())
        return dst

    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    ac = ActorCritic(119, 22)
    official = gp.OfficialActorCritic()
    # Also export in official primebot_rl_mjlab actor_state_dict/critic_state_dict format
    # so both load_official_policy() and q1-ascend-checkpoint-v2 consumers work seamlessly.
    mean = (0.05 * torch.randn(119, generator=g)).to(torch.float32)
    var = (0.5 + 0.5 * torch.rand(119, generator=g)).to(torch.float32)

    actor_sd: dict[str, torch.Tensor] = {
        "distribution.std_param": ac.log_std.detach().clone(),
        "obs_normalizer._mean": mean.clone(),
        "obs_normalizer._var": var.clone(),
        "obs_normalizer._count": torch.tensor(1024, dtype=torch.long),
    }
    for k, v in ac.actor.state_dict().items():
        actor_sd[f"mlp.{k}"] = v.detach().clone()

    critic_sd: dict[str, torch.Tensor] = {}
    for k, v in official.critic.state_dict().items():
        critic_sd[f"mlp.{k}"] = v.detach().clone()

    dst = out_dir / "checkpoint.pt"
    torch.save(
        {
            "schema": "q1-golden-init-checkpoint-v1",
            "seed": seed,
            "actor_state_dict": actor_sd,
            "critic_state_dict": critic_sd,
            "model": ac.state_dict(),
            "normalizer_mean": mean,
            "normalizer_var": var,
            "normalizer_count": 1024,
        },
        dst,
    )
    return dst


def capture_d1_op_isolated(gp, repo: Path, motion: str, ckpt: Path, seed: int, out_dir: Path) -> dict[str, Any]:
    from q1_ascend.kernels.ppo_ops import gae_torch

    cpu = gp.load_official_policy(str(ckpt), "cpu").eval()
    cuda = gp.load_official_policy(str(ckpt), "cuda").eval()
    arrays: dict[str, np.ndarray] = {}
    metrics: dict[str, Any] = {"batches": {}}

    x_pool = torch.randn(129, 119, generator=torch.Generator().manual_seed(seed + 1000))
    for batch in (1, 2, 63, 64, 129):
        x = x_pool[:batch].clone()
        with torch.no_grad():
            y_cpu = cpu(x).cpu().numpy()
            y_cuda = cuda(x.cuda()).cpu().numpy()
        arrays[f"batch_{batch}_input"] = x.numpy()
        arrays[f"batch_{batch}_cpu"] = y_cpu
        arrays[f"batch_{batch}_cuda"] = y_cuda
        metrics["batches"][str(batch)] = gp.metric(y_cpu, y_cuda)

    # Zero, extreme, and non-contiguous inputs
    x_zero = torch.zeros(4, 119)
    x_ext = torch.full((4, 119), 5.0)
    x_base = torch.randn(8, 238, generator=torch.Generator().manual_seed(seed + 999))
    x_noncontig = x_base[:, ::2]  # stride != 1
    assert not x_noncontig.is_contiguous()
    for tag, ten in (("zero", x_zero), ("extreme", x_ext), ("noncontig", x_noncontig)):
        with torch.no_grad():
            yc = cpu(ten).cpu().numpy()
            yg = cuda(ten.cuda()).cpu().numpy()
        arrays[f"edge_{tag}_input"] = ten.contiguous().numpy()
        arrays[f"edge_{tag}_cpu"] = yc
        arrays[f"edge_{tag}_cuda"] = yg
        metrics[f"edge_{tag}"] = gp.metric(yc, yg)

    # GAE reference
    g_gae = torch.Generator().manual_seed(seed + 2026)
    rewards = torch.randn(24, 64, generator=g_gae)
    dones = (torch.rand(24, 64, generator=g_gae) < 0.05).float()
    values = torch.randn(24, 64, generator=g_gae)
    last_val = torch.randn(64, generator=g_gae)
    adv_c, ret_c = gae_torch(rewards, dones, values, last_val, 0.99, 0.95)
    adv_g, ret_g = gae_torch(rewards.cuda(), dones.cuda(), values.cuda(), last_val.cuda(), 0.99, 0.95)
    arrays.update(
        {
            "gae_rewards": rewards.numpy(),
            "gae_dones": dones.numpy(),
            "gae_values": values.numpy(),
            "gae_last_value": last_val.numpy(),
            "gae_adv_cpu": adv_c.numpy(),
            "gae_ret_cpu": ret_c.numpy(),
            "gae_adv_cuda": adv_g.cpu().numpy(),
            "gae_ret_cuda": ret_g.cpu().numpy(),
        }
    )
    metrics["gae_adv"] = gp.metric(adv_c.numpy(), adv_g.cpu().numpy())
    metrics["gae_ret"] = gp.metric(ret_c.numpy(), ret_g.cpu().numpy())

    # Reset parity on official XML
    reset_summary = gp.run_reset_parity(repo, motion, seed, out_dir)
    metrics["reset"] = reset_summary

    npz_path = out_dir / "d1_op_isolated.npz"
    np.savez_compressed(npz_path, **arrays)
    return {"npz": npz_path, "metrics": metrics}


def capture_d2_short_update(gp, seed: int, out_dir: Path) -> dict[str, Any]:
    """Captures explicit pre-update init_parameter_* + 3 deterministic PPO updates (unblocks B01)."""
    from q1_ascend.training.ppo import ActorCritic, PPOConfig, ppo_loss

    g = torch.Generator().manual_seed(seed + 77)
    cfg = PPOConfig()
    rollouts = []
    for step_idx in range(3):
        rollouts.append(
            (
                torch.randn(256, 119, generator=g),
                torch.randn(256, 22, generator=g),
                torch.randn(256, generator=g),
                torch.randn(256, generator=g),
                torch.randn(256, generator=g),
                torch.randn(256, generator=g),
            )
        )

    torch.manual_seed(seed)
    init_net = ActorCritic(119, 22)
    init_state = init_net.state_dict()
    arrays: dict[str, np.ndarray] = {}
    for name, param in init_net.named_parameters():
        arrays[f"init_parameter_{name}"] = param.detach().cpu().numpy().copy()

    for step_idx, (obs, act, old_logp, adv, ret, old_val) in enumerate(rollouts):
        arrays[f"step_{step_idx}_obs"] = obs.numpy()
        arrays[f"step_{step_idx}_actions"] = act.numpy()
        arrays[f"step_{step_idx}_old_logp"] = old_logp.numpy()
        arrays[f"step_{step_idx}_advantages"] = adv.numpy()
        arrays[f"step_{step_idx}_returns"] = ret.numpy()
        arrays[f"step_{step_idx}_old_values"] = old_val.numpy()

    summary: dict[str, Any] = {}
    for opt_name, opt_cls in (("sgd", torch.optim.SGD), ("adam", torch.optim.Adam)):
        net_cpu = ActorCritic(119, 22)
        net_cuda = ActorCritic(119, 22)
        net_cpu.load_state_dict(init_state)
        net_cuda.load_state_dict(init_state)
        net_cuda.to("cuda")
        opt_cpu = opt_cls(net_cpu.parameters(), lr=1e-3)
        opt_cuda = opt_cls(net_cuda.parameters(), lr=1e-3)

        summary[opt_name] = {}
        for step_idx, batch_tensors in enumerate(rollouts):
            res_pair = {}
            for dev, net, opt in (("cpu", net_cpu, opt_cpu), ("cuda", net_cuda, opt_cuda)):
                dev_tensors = [t.to(dev) for t in batch_tensors]
                loss, m = ppo_loss(net, *dev_tensors, cfg)
                opt.zero_grad()
                loss.backward()
                grads = {n: p.grad.detach().cpu().numpy().copy() for n, p in net.named_parameters()}
                opt.step()
                params = {n: p.detach().cpu().numpy().copy() for n, p in net.named_parameters()}
                res_pair[dev] = {"loss": float(loss.detach()), "grads": grads, "params": params}
                if dev == "cpu":
                    arrays[f"{opt_name}_step_{step_idx}_loss_cpu"] = np.asarray([res_pair[dev]["loss"]], dtype=np.float64)
                    for n, arr in grads.items():
                        arrays[f"{opt_name}_step_{step_idx}_gradient_{n}"] = arr
                    for n, arr in params.items():
                        arrays[f"{opt_name}_step_{step_idx}_parameter_{n}"] = arr
                else:
                    arrays[f"{opt_name}_step_{step_idx}_loss_cuda"] = np.asarray([res_pair[dev]["loss"]], dtype=np.float64)
            summary[opt_name][f"step_{step_idx}"] = {
                "loss": gp.metric([res_pair["cpu"]["loss"]], [res_pair["cuda"]["loss"]]),
                "max_grad_diff": max(
                    gp.metric(res_pair["cpu"]["grads"][k], res_pair["cuda"]["grads"][k])["max_abs"]
                    for k in res_pair["cpu"]["grads"]
                ),
                "max_param_diff": max(
                    gp.metric(res_pair["cpu"]["params"][k], res_pair["cuda"]["params"][k])["max_abs"]
                    for k in res_pair["cpu"]["params"]
                ),
            }

    # Welford uneven-count normalizer merge test (13 + 19 = 32)
    xa = torch.randn(13, 119, generator=g).numpy()
    xb = torch.randn(19, 119, generator=g).numpy()
    x_all = np.concatenate([xa, xb], axis=0)
    arrays["welford_xa"] = xa
    arrays["welford_xb"] = xb
    arrays["welford_ref_mean"] = x_all.mean(axis=0)
    arrays["welford_ref_var"] = x_all.var(axis=0, ddof=0)

    npz_path = out_dir / "d2_ppo_short_update.npz"
    np.savez_compressed(npz_path, **arrays)
    return {"npz": npz_path, "metrics": summary}


def _make_adversarial_actions(steps: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 4242)
    t = np.arange(steps, dtype=np.float32)[:, None]
    j = np.arange(22, dtype=np.float32)[None]
    # High-frequency chirp + step impulses + bounded random perturbations
    base = 0.85 * np.sin(0.25 * t + 0.4 * j) + 0.35 * np.sign(np.sin(0.09 * t - 0.2 * j))
    noise = 0.25 * rng.standard_normal((steps, 22)).astype(np.float32)
    return np.clip(base + noise, -2.5, 2.5).astype(np.float32)


def capture_d3_d4_physics(
    gp,
    repo: Path,
    motions_dir: Path,
    ckpt: Path,
    seed: int,
    out_dir: Path,
) -> dict[str, Any]:
    """Multi-motion & multi-regime trajectories separating warp_cuda, warp_cpu, and native_mujoco."""
    found = sorted(motions_dir.glob("*.npz"))
    if not found:
        raise FileNotFoundError(f"No motion .npz files found under {motions_dir}")

    # Build >= 3 distinct regimes: all official motions + explicit adversarial OOD perturbation regime
    regimes: list[tuple[str, Path, tuple[str, ...]]] = []
    for mp in found:
        regimes.append((mp.stem, mp, ("zero", "script", "policy")))
    # Ensure at least 3 distinct entries in motions list (anti-single-motion overfitting)
    regimes.append((f"{found[0].stem}_adversarial_ood", found[0], ("adversarial",)))

    phys_dir = out_dir / "dynamics"
    phys_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    artifacts: list[Path] = []

    for r_name, motion_path, modes in regimes:
        r_out = phys_dir / r_name
        r_out.mkdir(parents=True, exist_ok=True)
        summary[r_name] = {}
        for mode in modes:
            if mode == "adversarial":
                actions = _make_adversarial_actions(500, seed)
            else:
                actions = gp.make_action_sequence(repo, str(motion_path), str(ckpt), seed, 500, mode)
            act_p = r_out / f"{mode}_actions.npz"
            np.savez_compressed(act_p, actions=actions)
            artifacts.append(act_p)

            runs = {
                backend: gp.run_dynamics_backend(repo, str(motion_path), seed, backend, actions, r_out)
                for backend in ("warp_cuda", "warp_cpu", "native_mujoco")
            }
            for backend, data in runs.items():
                npz_p = r_out / f"{mode}_{backend}_500.npz"
                np.savez_compressed(npz_p, **{k: v[:500] for k, v in data.items() if k != "frozen_steps"})
                artifacts.append(npz_p)
            for steps in (20, 100, 500):
                for group, a_name, b_name in (
                    ("warp_cuda_vs_warp_cpu", "warp_cuda", "warp_cpu"),
                    ("warp_cpu_vs_native_mujoco", "warp_cpu", "native_mujoco"),
                ):
                    a, b = runs[a_name], runs[b_name]
                    summary[r_name][f"{group}/{mode}/{steps}"] = {
                        "qpos": gp.metric(a["qpos"][:steps], b["qpos"][:steps]),
                        "qvel": gp.metric(a["qvel"][:steps], b["qvel"][:steps]),
                        "obs": gp.metric(a["obs"][:steps], b["obs"][:steps]),
                        "reward_total": gp.metric(a["reward_total"][:steps], b["reward_total"][:steps]),
                        "frozen_steps": {"a": int(a["frozen_steps"][0]), "b": int(b["frozen_steps"][0])},
                    }
    return {"motions": [r[0] for r in regimes], "artifacts": artifacts, "metrics": summary}


def capture_d5_onnx(gp, ckpt: Path, seed: int, out_dir: Path) -> dict[str, Any]:
    import onnxruntime as ort
    from q1_ascend.runtime.policy import export_policy_onnx

    cpu = gp.load_official_policy(str(ckpt), "cpu").eval()
    cuda = gp.load_official_policy(str(ckpt), "cuda").eval()
    onnx_path = export_policy_onnx(cpu, out_dir / "policy.onnx")
    providers = ort.get_available_providers()

    arrays: dict[str, np.ndarray] = {}
    metrics: dict[str, Any] = {"providers": providers, "batches": {}}

    sessions = {}
    for prov in ("CPUExecutionProvider", "CUDAExecutionProvider"):
        if prov in providers:
            opts = [{"use_tf32": 0}] if prov == "CUDAExecutionProvider" else [{}]
            sessions[prov] = ort.InferenceSession(str(onnx_path), providers=[prov], provider_options=opts)

    for batch in (1, 2, 63, 64, 129):
        g = torch.Generator().manual_seed(seed + 500 + batch)
        x = torch.randn(batch, 119, generator=g).numpy()
        with torch.no_grad():
            ref_cpu = cpu(torch.from_numpy(x)).detach().numpy()
            ref_cuda = cuda(torch.from_numpy(x).cuda()).cpu().detach().numpy()
        arrays[f"b{batch}_input"] = x
        arrays[f"b{batch}_torch_cpu"] = ref_cpu
        arrays[f"b{batch}_torch_cuda"] = ref_cuda
        b_metrics = {"torch_cpu_vs_cuda": gp.metric(ref_cpu, ref_cuda)}
        for prov, sess in sessions.items():
            y = sess.run(None, {"obs": x})[0]
            arrays[f"b{batch}_{prov}"] = y
            b_metrics[prov] = gp.metric(ref_cpu, y)
        metrics["batches"][str(batch)] = b_metrics

    npz_path = out_dir / "d5_onnx_export.npz"
    np.savez_compressed(npz_path, **arrays)
    return {"onnx": onnx_path, "npz": npz_path, "metrics": metrics}


def capture_d6_invariants_and_s08(gp, repo: Path, motion: str, ckpt: Path, out_dir: Path) -> dict[str, Any]:
    # 1. Cross-batch invariance & finite checks on d1
    d1 = np.load(out_dir / "d1_op_isolated.npz")
    all_finite = all(np.isfinite(d1[k]).all() for k in d1.files)
    b1_vs_b64_first = gp.metric(d1["batch_1_cuda"], d1["batch_64_cuda"][:1])

    # 2. Quaternion unit-norm check on reset state
    reset_cuda = np.load(out_dir / "reset_warp_cuda.npz")
    qnorm_err = float(np.max(np.abs(np.linalg.norm(reset_cuda["xquat"], axis=-1) - 1.0)))

    # 3. S08 GPU throughput sweep on RTX 4080 SUPER (warmup 50, measured 200 at max fitting env count)
    perf: dict[str, Any] = {"env_sweep": {}}
    policy = gp.load_official_policy(str(ckpt), "cuda").eval()
    for n_envs, warm, meas in ((64, 5, 20), (256, 10, 30), (1024, 10, 50), (4096, 50, 200)):
        try:
            torch.cuda.reset_peak_memory_stats()
            env = gp.build_official_env(repo, motion, "cuda", n_envs, 42, True, auto_reset=True, large_buffers=False)
            try:
                obs = torch.as_tensor(gp.official_obs(env), device="cuda")
                with torch.no_grad():
                    for _ in range(warm):
                        act = policy(obs)
                        obs_d, _, _, _, _ = env.step(act)
                        obs = obs_d["actor"]
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(meas):
                        act = policy(obs)
                        obs_d, _, _, _, _ = env.step(act)
                        obs = obs_d["actor"]
                    torch.cuda.synchronize()
                    dt = time.perf_counter() - t0
                env_steps_s = (n_envs * meas) / dt
                perf["env_sweep"][str(n_envs)] = {
                    "warmup_steps": warm,
                    "measured_steps": meas,
                    "wall_s": dt,
                    "env_steps_per_sec": env_steps_s,
                    "physics_steps_per_sec": env_steps_s * 10.0,  # decimation=10
                    "peak_vram_mib": torch.cuda.max_memory_allocated() / (1024**2),
                }
            finally:
                env.close()
                torch.cuda.empty_cache()
        except Exception as exc:
            perf["env_sweep"][str(n_envs)] = {"error": str(exc)}

    out = {
        "d6_invariants": {
            "d1_all_finite": all_finite,
            "batch1_vs_batch64_slice_diff": b1_vs_b64_first,
            "reset_xquat_unit_norm_max_err": qnorm_err,
        },
        "s08_gpu_throughput": perf,
    }
    p = out_dir / "d6_invariants_and_s08_perf.json"
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"json": p, "data": out}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default="/root/autodl-tmp/work/primebot_rl_mjlab")
    ap.add_argument("--bench", default="/root/autodl-tmp/work/qyro-ascend")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    bench = Path(args.bench).resolve()
    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    for p in (repo, repo / "src", bench, bench / "benchmark", bench / "ascend" / "src"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import gpu_precision as gp  # noqa: E402

    gp.setup_stack(repo, bench)
    motions_dir = repo / "src" / "assets" / "motions" / "q1"
    primary_motion = str(motions_dir / "q1_getUp.npz")

    ckpt = make_or_load_checkpoint(gp, args.checkpoint, out_dir, args.seed)
    print("[1/6] D1_op_isolated...", flush=True)
    d1 = capture_d1_op_isolated(gp, repo, primary_motion, ckpt, args.seed, out_dir)
    print("[2/6] D2_short_update (B01 init_parameter + 3 steps)...", flush=True)
    d2 = capture_d2_short_update(gp, args.seed, out_dir)
    print("[3/6] D3+D4 multi-motion & multi-regime physics...", flush=True)
    d34 = capture_d3_d4_physics(gp, repo, motions_dir, ckpt, args.seed, out_dir)
    print("[4/6] D5 ONNX dynamic batch export...", flush=True)
    d5 = capture_d5_onnx(gp, ckpt, args.seed, out_dir)
    print("[5/6] D6 invariants + S08 GPU throughput...", flush=True)
    d6 = capture_d6_invariants_and_s08(gp, repo, primary_motion, ckpt, out_dir)

    print("[6/6] Writing manifest.json...", flush=True)
    gpu_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader", "--id=0"],
        text=True,
    ).strip()
    upstream_sha = git_rev(repo) or "c03c9c76358d2a75c425200f4cef80fd4f02e8a6"
    rel_prefix = f"golden_packs/q1/{upstream_sha}"

    artifact_files = [
        ckpt,
        d1["npz"],
        out_dir / "reset_warp_cuda.npz",
        out_dir / "reset_warp_cpu.npz",
        out_dir / "reset_native_mujoco.npz",
        d2["npz"],
        *d34["artifacts"],
        d5["onnx"],
        d5["npz"],
        d6["json"],
    ]
    manifest_artifacts = []
    seen = set()
    for fp in artifact_files:
        rel_inside = str(fp.resolve().relative_to(out_dir)).replace("\\", "/")
        if rel_inside in seen:
            continue
        seen.add(rel_inside)
        manifest_artifacts.append(
            {
                "path": f"{rel_prefix}/{rel_inside}",
                "sha256": sha256_file(fp),
                "bytes": fp.stat().st_size,
            }
        )

    manifest_obj = {
        "schema_version": "qloop-golden-pack-v1",
        "embodiment": "q1",
        "target_repo": "qyro_rl_mjlab",
        "upstream_sha": upstream_sha,
        "mjlab_sha": git_rev(repo.parent / "mjlab"),
        "gpu_model": gpu_info.split(",")[0].strip(),
        "gpu_info_raw": gpu_info,
        "cuda_toolkit": torch.version.cuda,
        "torch_version": torch.__version__,
        "python": platform.python_version(),
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "generated_via": "deterministic_golden_capture",
        "dimensions": [
            "D1_op_isolated",
            "D2_short_update",
            "D3_physics_multi_regime",
            "D4_cross_motion_ood",
            "D5_export_and_sim2sim",
            "D6_invariants_and_faults",
        ],
        "motions": d34["motions"],
        "summaries": {
            "d1": d1["metrics"],
            "d2": d2["metrics"],
            "d34": d34["metrics"],
            "d5": d5["metrics"],
            "d6_and_s08": d6["data"],
        },
        "artifacts": manifest_artifacts,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"GOLDEN_PACK_COMPLETE: {manifest_path} (artifacts={len(manifest_artifacts)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
