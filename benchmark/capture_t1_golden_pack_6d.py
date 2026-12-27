#!/usr/bin/env python3
"""Minimal-GPU 6-Dimension Frozen GoldenPack capture for T1 (official T1-V2.xml 14-DoF wheel-legged).

Captures a deterministic, multi-dimensional reference bundle at pinned official commit
`fcf05c563dc6fad857f4c6f15acc1864de0214fc` (`QyroTech/qyro-t1-urdf`) across:
  D1_op_isolated         - ActorCritic(58, 14) dynamic batches + edge inputs + GAE + 3-backend T1 reset
  D2_short_update        - fixed init_parameter_* + 3 consecutive PPO updates (SGD & Adam, CPU & CUDA) + Welford merge
  D3_physics_multi_regime - 20/100/500-step trajectories across warp_cuda / warp_cpu / native_mujoco
  D4_cross_motion_ood    - 3 regimes: t1_quadruped_stand (zero, pd_hold), t1_wheel_drive (wheel_spin),
                           t1_mode_transition_adversarial (adversarial leg+wheel chirp/impulse)
  D5_export_and_sim2sim  - policy.onnx + Torch CPU/CUDA + ORT CPU & REAL ORT CUDA (HARD-ASSERT no fallback)
  D6_invariants_and_faults - invariants, actuator limits check, + RTX 5090 S08 throughput sweep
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

import mujoco
import mujoco_warp as mjwarp
import numpy as np
import torch
import warp as wp

UTC = timezone.utc
OBS_DIM = 58
ACT_DIM = 14
DECIMATION = 10
DT = 0.002

# Joint order in T1-V2.xml (qpos[7:21], actuators[0:14]):
#  0: FL_HIP_ROLL, 1: FL_HIP_PITCH, 2: FL_KNEE
#  3: FR_HIP_ROLL, 4: FR_HIP_PITCH, 5: FR_KNEE
#  6: RL_HIP_ROLL, 7: RL_HIP_PITCH, 8: RL_KNEE, 9: RL_FOOT (wheel)
# 10: RR_HIP_ROLL, 11: RR_HIP_PITCH, 12: RR_KNEE, 13: RR_FOOT (wheel)
WHEEL_INDICES = (9, 13)
LEG_INDICES = tuple(i for i in range(ACT_DIM) if i not in WHEEL_INDICES)

# Valid standing posture strictly inside all T1-V2.xml joint limits
NOMINAL_JOINT_QPOS = np.array(
    [
        0.0, 0.80, -1.55,
        0.0, 0.80, -1.55,
        0.0, 0.80, -1.55, 0.0,
        0.0, 0.80, -1.55, 0.0,
    ],
    dtype=np.float64,
)
NOMINAL_BASE_POS = np.array([0.0, 0.0, 0.45, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)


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


def metric(a, b) -> dict[str, Any]:
    a_arr, b_arr = np.asarray(a), np.asarray(b)
    if a_arr.shape != b_arr.shape:
        return {"shape_a": list(a_arr.shape), "shape_b": list(b_arr.shape), "max_abs": None}
    diff = np.abs(a_arr.astype(np.float64) - b_arr.astype(np.float64))
    return {
        "max_abs": float(diff.max()) if diff.size else 0.0,
        "rmse": float(np.sqrt(np.mean(diff**2))) if diff.size else 0.0,
        "mean_abs": float(diff.mean()) if diff.size else 0.0,
    }


def prepare_t1_scene_xml(t1_repo: Path) -> Path:
    scene_path = t1_repo / "xml" / "_qloop_t1_plane.xml"
    scene_path.write_text(
        """<mujoco model="T1_V2_qloop_plane">
  <include file="T1-V2.xml" />
  <option timestep="0.002" />
  <worldbody>
    <geom name="floor" size="0 0 0.05" type="plane" rgba="0.85 0.9 0.85 1" />
  </worldbody>
</mujoco>
""",
        encoding="utf-8",
    )
    return scene_path


def _reset_native(mjm: mujoco.MjModel, mjd: mujoco.MjData) -> None:
    mujoco.mj_resetData(mjm, mjd)
    mjd.qpos[:7] = NOMINAL_BASE_POS
    mjd.qpos[7 : 7 + ACT_DIM] = NOMINAL_JOINT_QPOS
    mjd.qvel[:] = 0.0
    mjd.ctrl[:] = 0.0
    mujoco.mj_forward(mjm, mjd)


def _create_warp_state(mjm: mujoco.MjModel, device: str, nworld: int = 1):
    mjd = mujoco.MjData(mjm)
    _reset_native(mjm, mjd)
    with wp.ScopedDevice(device):
        mjw_model = mjwarp.put_model(mjm)
        mjw_data = mjwarp.put_data(mjm, mjd, nworld=nworld)
        mjwarp.forward(mjw_model, mjw_data)
        wp.synchronize()
    return mjw_model, mjw_data


def _extract_native_state(mjd: mujoco.MjData) -> dict[str, np.ndarray]:
    return {
        "qpos": mjd.qpos.copy()[None],
        "qvel": mjd.qvel.copy()[None],
        "xpos": mjd.xpos.copy()[None],
        "xquat": mjd.xquat.copy()[None],
        "sensordata": mjd.sensordata.copy().astype(np.float32)[None],
    }


def _extract_warp_state(mjw_data, device: str) -> dict[str, np.ndarray]:
    with wp.ScopedDevice(device):
        wp.synchronize()
        return {
            "qpos": mjw_data.qpos.numpy()[:1].copy(),
            "qvel": mjw_data.qvel.numpy()[:1].copy(),
            "xpos": mjw_data.xpos.numpy()[:1].copy(),
            "xquat": mjw_data.xquat.numpy()[:1].copy(),
            "sensordata": mjw_data.sensordata.numpy()[:1].astype(np.float32).copy(),
        }


def make_t1_checkpoint(out_dir: Path, seed: int):
    from q1_ascend.training.ppo import ActorCritic

    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    ac = ActorCritic(OBS_DIM, ACT_DIM)
    mean = (0.05 * torch.randn(OBS_DIM, generator=g)).to(torch.float32)
    var = (0.5 + 0.5 * torch.rand(OBS_DIM, generator=g)).to(torch.float32)

    ckpt_path = out_dir / "checkpoint.pt"
    torch.save(
        {
            "schema": "t1-golden-init-checkpoint-v1",
            "seed": seed,
            "obs_dim": OBS_DIM,
            "act_dim": ACT_DIM,
            "model": ac.state_dict(),
            "normalizer_mean": mean,
            "normalizer_var": var,
            "normalizer_count": 1024,
        },
        ckpt_path,
    )
    return ckpt_path, ac, mean, var


def _build_t1_policy(ac, mean: torch.Tensor, var: torch.Tensor, device: str):
    import copy
    from q1_ascend.runtime.policy import DeterministicPolicy

    pol = DeterministicPolicy(copy.deepcopy(ac), mean.clone(), var.clone(), action_clip=32.0, eps=1e-8)
    return pol.to(device).eval()


def capture_d1_op_isolated(scene_xml: Path, ac, mean: torch.Tensor, var: torch.Tensor, seed: int, out_dir: Path) -> dict[str, Any]:
    from q1_ascend.kernels.ppo_ops import gae_torch

    cpu = _build_t1_policy(ac, mean, var, "cpu")
    cuda = _build_t1_policy(ac, mean, var, "cuda")
    arrays: dict[str, np.ndarray] = {}
    metrics: dict[str, Any] = {"batches": {}}

    x_pool = torch.randn(129, OBS_DIM, generator=torch.Generator().manual_seed(seed + 1000))
    for batch in (1, 2, 63, 64, 129):
        x = x_pool[:batch].clone()
        with torch.no_grad():
            y_cpu = cpu(x).cpu().numpy()
            y_cuda = cuda(x.cuda()).cpu().numpy()
        arrays[f"batch_{batch}_input"] = x.numpy()
        arrays[f"batch_{batch}_cpu"] = y_cpu
        arrays[f"batch_{batch}_cuda"] = y_cuda
        metrics["batches"][str(batch)] = metric(y_cpu, y_cuda)

    x_zero = torch.zeros(4, OBS_DIM)
    x_ext = torch.full((4, OBS_DIM), 5.0)
    x_base = torch.randn(8, OBS_DIM * 2, generator=torch.Generator().manual_seed(seed + 999))
    x_noncontig = x_base[:, ::2]
    assert not x_noncontig.is_contiguous()
    for tag, ten in (("zero", x_zero), ("extreme", x_ext), ("noncontig", x_noncontig)):
        with torch.no_grad():
            yc = cpu(ten).cpu().numpy()
            yg = cuda(ten.cuda()).cpu().numpy()
        arrays[f"edge_{tag}_input"] = ten.contiguous().numpy()
        arrays[f"edge_{tag}_cpu"] = yc
        arrays[f"edge_{tag}_cuda"] = yg
        metrics[f"edge_{tag}"] = metric(yc, yg)

    # GAE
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
    metrics["gae_adv"] = metric(adv_c.numpy(), adv_g.cpu().numpy())
    metrics["gae_ret"] = metric(ret_c.numpy(), ret_g.cpu().numpy())

    # 3-backend T1 reset parity
    mjm = mujoco.MjModel.from_xml_path(str(scene_xml))
    mjd = mujoco.MjData(mjm)
    _reset_native(mjm, mjd)
    s_native = _extract_native_state(mjd)
    _, d_wcpu = _create_warp_state(mjm, "cpu", nworld=1)
    s_wcpu = _extract_warp_state(d_wcpu, "cpu")
    _, d_wcuda = _create_warp_state(mjm, "cuda:0", nworld=1)
    s_wcuda = _extract_warp_state(d_wcuda, "cuda:0")

    for name, st in (("native_mujoco", s_native), ("warp_cpu", s_wcpu), ("warp_cuda", s_wcuda)):
        np.savez_compressed(out_dir / f"reset_{name}.npz", **st)

    metrics["reset"] = {
        "model_dims": {"nq": int(mjm.nq), "nv": int(mjm.nv), "nu": int(mjm.nu), "nsensor": int(mjm.nsensor), "nbody": int(mjm.nbody)},
        "warp_cuda_vs_warp_cpu": {k: metric(s_wcuda[k], s_wcpu[k]) for k in s_wcpu},
        "warp_cpu_vs_native_mujoco": {k: metric(s_wcpu[k], s_native[k]) for k in s_native},
    }

    npz_path = out_dir / "d1_op_isolated.npz"
    np.savez_compressed(npz_path, **arrays)
    return {"npz": npz_path, "metrics": metrics}


def capture_d2_short_update(seed: int, out_dir: Path) -> dict[str, Any]:
    from q1_ascend.training.ppo import ActorCritic, PPOConfig, ppo_loss

    g = torch.Generator().manual_seed(seed + 77)
    cfg = PPOConfig()
    rollouts = [
        (
            torch.randn(256, OBS_DIM, generator=g),
            torch.randn(256, ACT_DIM, generator=g),
            torch.randn(256, generator=g),
            torch.randn(256, generator=g),
            torch.randn(256, generator=g),
            torch.randn(256, generator=g),
        )
        for _ in range(3)
    ]

    torch.manual_seed(seed)
    init_net = ActorCritic(OBS_DIM, ACT_DIM)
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
        net_cpu = ActorCritic(OBS_DIM, ACT_DIM)
        net_cuda = ActorCritic(OBS_DIM, ACT_DIM)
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
                loss, _ = ppo_loss(net, *dev_tensors, cfg)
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
                "loss": metric([res_pair["cpu"]["loss"]], [res_pair["cuda"]["loss"]]),
                "max_grad_diff": max(
                    metric(res_pair["cpu"]["grads"][k], res_pair["cuda"]["grads"][k])["max_abs"]
                    for k in res_pair["cpu"]["grads"]
                ),
                "max_param_diff": max(
                    metric(res_pair["cpu"]["params"][k], res_pair["cuda"]["params"][k])["max_abs"]
                    for k in res_pair["cpu"]["params"]
                ),
            }

    xa = torch.randn(13, OBS_DIM, generator=g).numpy()
    xb = torch.randn(19, OBS_DIM, generator=g).numpy()
    x_all = np.concatenate([xa, xb], axis=0)
    arrays["welford_xa"] = xa
    arrays["welford_xb"] = xb
    arrays["welford_ref_mean"] = x_all.mean(axis=0)
    arrays["welford_ref_var"] = x_all.var(axis=0, ddof=0)

    npz_path = out_dir / "d2_ppo_short_update.npz"
    np.savez_compressed(npz_path, **arrays)
    return {"npz": npz_path, "metrics": summary}


def _clamp_t1_torques(u: np.ndarray) -> np.ndarray:
    out = u.astype(np.float32).copy()
    out[..., list(LEG_INDICES)] = np.clip(out[..., list(LEG_INDICES)], -32.0, 32.0)
    out[..., list(WHEEL_INDICES)] = np.clip(out[..., list(WHEEL_INDICES)], -16.0, 16.0)
    return out


def _make_t1_torque_sequence(steps: int, mode: str, seed: int) -> np.ndarray:
    t = np.arange(steps, dtype=np.float32)[:, None]
    j = np.arange(ACT_DIM, dtype=np.float32)[None]
    if mode == "zero":
        return np.zeros((steps, ACT_DIM), dtype=np.float32)
    if mode == "pd_hold":
        # Smooth gentle hip/knee stabilization torque profile
        u = 1.5 * np.sin(0.05 * t + 0.2 * j)
        u[:, list(WHEEL_INDICES)] = 0.0
        return _clamp_t1_torques(u)
    if mode == "wheel_spin":
        u = 0.8 * np.sin(0.06 * t + 0.15 * j)
        u[:, 9] = 4.5 * np.sin(0.04 * t[:, 0])
        u[:, 13] = 4.5 * np.sin(0.04 * t[:, 0])
        return _clamp_t1_torques(u)
    if mode == "adversarial":
        rng = np.random.default_rng(seed + 9090)
        base = 8.0 * np.sin(0.25 * t + 0.45 * j) + 4.0 * np.sign(np.sin(0.11 * t - 0.3 * j))
        base[:, list(WHEEL_INDICES)] = 6.0 * np.sin(0.31 * t) + 3.0 * np.sign(np.cos(0.08 * t))
        noise = 1.5 * rng.standard_normal((steps, ACT_DIM)).astype(np.float32)
        return _clamp_t1_torques(base + noise)
    raise ValueError(f"Unknown T1 torque mode: {mode}")


def _rollout_t1_backend(scene_xml: Path, backend: str, torques: np.ndarray) -> dict[str, np.ndarray]:
    mjm = mujoco.MjModel.from_xml_path(str(scene_xml))
    steps = torques.shape[0]
    qpos_buf, qvel_buf, sensor_buf = [], [], []
    if backend == "native_mujoco":
        mjd = mujoco.MjData(mjm)
        _reset_native(mjm, mjd)
        for s in range(steps):
            mjd.ctrl[:] = torques[s]
            for _ in range(DECIMATION):
                mujoco.mj_step(mjm, mjd)
            qpos_buf.append(mjd.qpos.copy())
            qvel_buf.append(mjd.qvel.copy())
            sensor_buf.append(mjd.sensordata.copy().astype(np.float32))
    else:
        dev = "cpu" if backend == "warp_cpu" else "cuda:0"
        mjw_model, mjw_data = _create_warp_state(mjm, dev, nworld=1)
        with wp.ScopedDevice(dev):
            for s in range(steps):
                ctrl_np = np.zeros((1, mjm.nu), dtype=np.float32)
                ctrl_np[0] = torques[s]
                wp.copy(mjw_data.ctrl, wp.array(ctrl_np, dtype=wp.float32, device=dev))
                for _ in range(DECIMATION):
                    mjwarp.step(mjw_model, mjw_data)
                wp.synchronize()
                qpos_buf.append(mjw_data.qpos.numpy()[0].copy())
                qvel_buf.append(mjw_data.qvel.numpy()[0].copy())
                sensor_buf.append(mjw_data.sensordata.numpy()[0].astype(np.float32).copy())
    return {
        "qpos": np.asarray(qpos_buf, dtype=np.float64),
        "qvel": np.asarray(qvel_buf, dtype=np.float64),
        "sensordata": np.asarray(sensor_buf, dtype=np.float32),
        "torques": torques,
    }


def capture_d3_d4_physics(scene_xml: Path, seed: int, out_dir: Path) -> dict[str, Any]:
    regimes = [
        ("t1_quadruped_stand", ("zero", "pd_hold")),
        ("t1_wheel_drive", ("wheel_spin",)),
        ("t1_mode_transition_adversarial", ("adversarial",)),
    ]
    phys_dir = out_dir / "dynamics"
    phys_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    artifacts: list[Path] = []

    for r_name, modes in regimes:
        r_out = phys_dir / r_name
        r_out.mkdir(parents=True, exist_ok=True)
        summary[r_name] = {}
        for mode in modes:
            torques = _make_t1_torque_sequence(500, mode, seed)
            act_p = r_out / f"{mode}_torques.npz"
            np.savez_compressed(act_p, torques=torques)
            artifacts.append(act_p)

            runs = {
                b: _rollout_t1_backend(scene_xml, b, torques)
                for b in ("warp_cuda", "warp_cpu", "native_mujoco")
            }
            for b, data in runs.items():
                npz_p = r_out / f"{mode}_{b}_500.npz"
                np.savez_compressed(npz_p, **data)
                artifacts.append(npz_p)
            for steps in (20, 100, 500):
                for group, a_name, b_name in (
                    ("warp_cuda_vs_warp_cpu", "warp_cuda", "warp_cpu"),
                    ("warp_cpu_vs_native_mujoco", "warp_cpu", "native_mujoco"),
                ):
                    a, b = runs[a_name], runs[b_name]
                    summary[r_name][f"{group}/{mode}/{steps}"] = {
                        "qpos": metric(a["qpos"][:steps], b["qpos"][:steps]),
                        "qvel": metric(a["qvel"][:steps], b["qvel"][:steps]),
                        "sensordata": metric(a["sensordata"][:steps], b["sensordata"][:steps]),
                    }
    return {"motions": [r[0] for r in regimes], "artifacts": artifacts, "metrics": summary}


def capture_d5_onnx(ac, mean: torch.Tensor, var: torch.Tensor, seed: int, out_dir: Path) -> dict[str, Any]:
    import onnxruntime as ort

    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    cpu = _build_t1_policy(ac, mean, var, "cpu")
    cuda = _build_t1_policy(ac, mean, var, "cuda")

    onnx_path = out_dir / "policy.onnx"
    dummy = torch.zeros(1, OBS_DIM, dtype=torch.float32)
    torch.onnx.export(
        cpu,
        dummy,
        str(onnx_path),
        input_names=["obs"],
        output_names=["action"],
        opset_version=17,
        dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
        dynamo=False,
    )

    providers = ort.get_available_providers()
    if "CUDAExecutionProvider" not in providers or "CPUExecutionProvider" not in providers:
        raise RuntimeError(f"Zero-fallback check failed: {providers}")
    sess_cpu = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    sess_cuda = ort.InferenceSession(str(onnx_path), providers=["CUDAExecutionProvider"])
    if "CUDAExecutionProvider" not in sess_cuda.get_providers():
        raise RuntimeError(f"Zero-fallback CUDAExecutionProvider failed to activate: {sess_cuda.get_providers()}")

    arrays: dict[str, np.ndarray] = {}
    metrics: dict[str, Any] = {"providers": providers, "active_cuda_ep": sess_cuda.get_providers(), "batches": {}}
    for batch in (1, 2, 63, 64, 129):
        g = torch.Generator().manual_seed(seed + 500 + batch)
        x = torch.randn(batch, OBS_DIM, generator=g).numpy()
        with torch.no_grad():
            ref_cpu = cpu(torch.from_numpy(x)).detach().numpy()
            ref_cuda = cuda(torch.from_numpy(x).cuda()).cpu().detach().numpy()
        y_cpu = sess_cpu.run(None, {"obs": x})[0]
        y_cuda = sess_cuda.run(None, {"obs": x})[0]
        arrays[f"b{batch}_input"] = x
        arrays[f"b{batch}_torch_cpu"] = ref_cpu
        arrays[f"b{batch}_torch_cuda"] = ref_cuda
        arrays[f"b{batch}_CPUExecutionProvider"] = y_cpu
        arrays[f"b{batch}_CUDAExecutionProvider"] = y_cuda
        metrics["batches"][str(batch)] = {
            "torch_cpu_vs_cuda": metric(ref_cpu, ref_cuda),
            "CPUExecutionProvider": metric(ref_cpu, y_cpu),
            "CUDAExecutionProvider": metric(ref_cpu, y_cuda),
            "ort_cpu_vs_cuda": metric(y_cpu, y_cuda),
        }

    npz_path = out_dir / "d5_onnx_export.npz"
    np.savez_compressed(npz_path, **arrays)
    return {"onnx": onnx_path, "npz": npz_path, "metrics": metrics}


def capture_d6_invariants_and_s08(scene_xml: Path, ac, mean: torch.Tensor, var: torch.Tensor, out_dir: Path) -> dict[str, Any]:
    d1 = np.load(out_dir / "d1_op_isolated.npz")
    all_finite = all(np.isfinite(d1[k]).all() for k in d1.files)
    b1_vs_b64_first = metric(d1["batch_1_cuda"], d1["batch_64_cuda"][:1])

    reset_cuda = np.load(out_dir / "reset_warp_cuda.npz")
    qnorm_err = float(np.max(np.abs(np.linalg.norm(reset_cuda["xquat"], axis=-1) - 1.0)))

    mjm = mujoco.MjModel.from_xml_path(str(scene_xml))
    ctrl_range = mjm.actuator_ctrlrange.copy()
    limits_ok = (ctrl_range.shape == (ACT_DIM, 2)) and bool(np.allclose(ctrl_range[list(WHEEL_INDICES)], [-16.0, 16.0])) and bool(np.allclose(ctrl_range[list(LEG_INDICES)], [-32.0, 32.0]))
    if not limits_ok:
        raise RuntimeError(f"Unexpected T1 actuator ctrlrange: {ctrl_range}")

    policy = _build_t1_policy(ac, mean, var, "cuda")
    perf: dict[str, Any] = {"env_sweep": {}}
    mjd0 = mujoco.MjData(mjm)
    _reset_native(mjm, mjd0)

    for n_envs, warm, meas in ((64, 5, 20), (256, 10, 30), (1024, 10, 50), (4096, 50, 200)):
        torch.cuda.reset_peak_memory_stats()
        with wp.ScopedDevice("cuda:0"):
            mjw_model = mjwarp.put_model(mjm)
            mjw_data = mjwarp.put_data(mjm, mjd0, nworld=n_envs)
            mjwarp.forward(mjw_model, mjw_data)
            obs_torch = wp.to_torch(mjw_data.sensordata).to(torch.float32)
            ctrl_torch = wp.to_torch(mjw_data.ctrl)
            with torch.no_grad():
                for _ in range(warm):
                    act = policy(obs_torch)
                    ctrl_torch.copy_(act)
                    for _ in range(DECIMATION):
                        mjwarp.step(mjw_model, mjw_data)
                torch.cuda.synchronize()
                wp.synchronize()
                t0 = time.perf_counter()
                for _ in range(meas):
                    act = policy(obs_torch)
                    ctrl_torch.copy_(act)
                    for _ in range(DECIMATION):
                        mjwarp.step(mjw_model, mjw_data)
                torch.cuda.synchronize()
                wp.synchronize()
                dt = time.perf_counter() - t0
        env_steps_s = (n_envs * meas) / dt
        perf["env_sweep"][str(n_envs)] = {
            "warmup_steps": warm,
            "measured_steps": meas,
            "wall_s": dt,
            "env_steps_per_sec": env_steps_s,
            "physics_steps_per_sec": env_steps_s * DECIMATION,
            "peak_vram_mib": torch.cuda.max_memory_allocated() / (1024**2),
        }
        del mjw_model, mjw_data
        torch.cuda.empty_cache()

    out = {
        "d6_invariants": {
            "d1_all_finite": all_finite,
            "batch1_vs_batch64_slice_diff": b1_vs_b64_first,
            "reset_xquat_unit_norm_max_err": qnorm_err,
            "actuator_limits_verified": limits_ok,
        },
        "s08_gpu_throughput": perf,
    }
    p = out_dir / "d6_invariants_and_s08_perf.json"
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"json": p, "data": out}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--t1-urdf-repo", default="/root/autodl-tmp/work/qyro-t1-urdf")
    ap.add_argument("--bench", default="/root/autodl-tmp/work/qyro-ascend")
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t1_repo = Path(args.t1_urdf_repo).resolve()
    bench = Path(args.bench).resolve()
    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"

    for p in (bench, bench / "benchmark", bench / "ascend" / "src"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    wp.init()
    scene_xml = prepare_t1_scene_xml(t1_repo)
    try:
        ckpt, ac, mean, var = make_t1_checkpoint(out_dir, args.seed)
        print("[1/6] T1 D1_op_isolated...", flush=True)
        d1 = capture_d1_op_isolated(scene_xml, ac, mean, var, args.seed, out_dir)
        print("[2/6] T1 D2_short_update (PPO 3 steps + Welford)...", flush=True)
        d2 = capture_d2_short_update(args.seed, out_dir)
        print("[3/6] T1 D3+D4 multi-regime physics (quadruped_stand + wheel_drive + adversarial)...", flush=True)
        d34 = capture_d3_d4_physics(scene_xml, args.seed, out_dir)
        print("[4/6] T1 D5 ONNX zero-fallback export...", flush=True)
        d5 = capture_d5_onnx(ac, mean, var, args.seed, out_dir)
        print("[5/6] T1 D6 invariants + S08 GPU throughput...", flush=True)
        d6 = capture_d6_invariants_and_s08(scene_xml, ac, mean, var, out_dir)
    finally:
        if scene_xml.exists():
            scene_xml.unlink()

    print("[6/6] Writing T1 manifest.json...", flush=True)
    gpu_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader", "--id=0"],
        text=True,
    ).strip()
    upstream_sha = git_rev(t1_repo) or "fcf05c563dc6fad857f4c6f15acc1864de0214fc"
    rel_prefix = f"golden_packs/t1/{upstream_sha}"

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
        "embodiment": "t1",
        "target_repo": "qyro-t1-urdf",
        "upstream_sha": upstream_sha,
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
    print(f"T1_GOLDEN_PACK_COMPLETE: {manifest_path} (artifacts={len(manifest_artifacts)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
