# Q1 6D Frozen GoldenPack GPU Verification Report

> Generated: `2026-12-27T11:20:00+08:00` | Pinned upstream (`QyroTech/primebot_rl_mjlab`): `c03c9c76358d2a75c425200f4cef80fd4f02e8a6` | `mjlab`: `4a19cb64fcc2c25f372d75adf998f8a79f55b727`

## 1. Test Environment & Freeze Verdict

- **GPU Instance**: AutoDL `pro-7983cba01f72` — `NVIDIA GeForce RTX 4080 SUPER` (`32760 MiB`, driver `580.105.08`)
- **Software Stack**: `Python 3.12.1` (remote container Python `3.12.x`), `torch 2.8.0+cu128`, `CUDA 12.8`, `mujoco 3.7.0`, `warp-lang 1.12.1`, `mujoco-warp 3.7.0.1`, `rsl-rl-lib 5.0.1`, `mjlab 1.3.0`, `onnx 1.18.0`, `onnxruntime-gpu 1.32.0`
- **Precision Control**: `allow_tf32 = False` (`matmul` & `cudnn`)
- **Capture Mode**: `deterministic_golden_capture` (**no full 30,000-iter GPU RL training**; deterministic `seed=42`)
- **Conclusion**: **All 6 orthogonal dimensions (`D1`–`D6`), 3 motion/perturbation regimes, and `S08` 4080 SUPER sweep passed without missing artifacts or numerical instability. All 37 artifacts in `manifest.json` verified by exact byte size and SHA256 and passed Q-Loop `G2`/`G3`/`G4 (strict_multi_dim=true)`. GPU baseline capture for Q1@`c03c9c76` is frozen; all remaining validation work is NPU-side.**

---

## 2. Dimension-by-Dimension Verification Results

### `D1_op_isolated` — Dynamic Policy Forward, Edge Cases, GAE, & Reset Kinematics
- **Dynamic batch policy (`torch_cpu` vs `torch_cuda`, shared input pool slice)**:
  - `batch=1`: `max_abs = 7.451e-08`
  - `batch=2`: `max_abs = 4.470e-08`
  - `batch=63`: `max_abs = 1.863e-07`
  - `batch=64`: `max_abs = 1.863e-07`
  - `batch=129`: `max_abs = 1.937e-07`
- **Edge & non-contiguous inputs**:
  - `zero`: `max_abs = 1.118e-08`, `rmse = 3.871e-09`
  - `extreme` (constant `5.0`): `max_abs = 2.384e-07`, `rmse = 8.879e-08`
  - `noncontig` (stride-2 view): `max_abs = 1.211e-07`, `rmse = 3.932e-08`
- **GAE (`24x64`, `gamma=0.99`, `lam=0.95`)**:
  - `gae_adv` CPU vs CUDA: `max_abs = 0.0`, `rmse = 0.0`
  - `gae_ret` CPU vs CUDA: `max_abs = 0.0`, `rmse = 0.0`
- **Reset parity**:
  - `warp_cuda` vs `warp_cpu`: `contact_count equal=true (27)`, `qpos max_abs = 0.0`, `qvel max_abs = 0.0`, `xpos max_abs = 7.451e-08`, `xquat max_abs = 1.192e-07`, `qfrc_actuator max_abs = 5.960e-08`
  - `warp_cpu` vs `native_mujoco`: `contact_count equal=false (27 vs 2)` (known Warp vs native MuJoCo contact-solver default difference), while reset `qpos max_abs = 2.980e-08`, `qvel max_abs = 3.866e-07`.

### `D2_short_update` — B01 Unblocked (`init_parameter_*` + 3 Deterministic PPO Updates + Welford Merge)
- Explicitly persisted **17 `init_parameter_*` tensors** in `d2_ppo_short_update.npz`, plus `step_{0,1,2}_obs/actions/old_logp/advantages/returns/old_values`, per-step losses, gradients, updated parameters, and Welford `13 + 19 = 32` reference arrays (`welford_xa`, `welford_xb`, `welford_ref_mean`, `welford_ref_var`).
- **SGD (`lr=1e-3`, 3 consecutive steps CPU vs CUDA)**:
  - `step_0`: `loss max_abs = 1.192e-07`, `max_grad_diff = 1.211e-08`, `max_param_diff = 1.863e-09`
  - `step_1`: `loss max_abs = 0.0`, `max_grad_diff = 2.235e-08`, `max_param_diff = 7.451e-09`
  - `step_2`: `loss max_abs = 1.192e-07`, `max_grad_diff = 8.615e-09`, `max_param_diff = 7.451e-09`
- **Adam (`lr=1e-3`, 3 consecutive steps CPU vs CUDA)**:
  - `step_0`: `loss max_abs = 1.192e-07`, `max_grad_diff = 1.211e-08`, `max_param_diff = 7.637e-06`
  - `step_1`: `loss max_abs = 0.0`, `max_grad_diff = 3.073e-08`, `max_param_diff = 7.637e-06`
  - `step_2`: `loss max_abs = 2.384e-07`, `max_grad_diff = 2.375e-08`, `max_param_diff = 7.637e-06`

### `D3_physics_multi_regime` & `D4_cross_motion_ood` — 3 Motion/Perturbation Regimes × 3 Backends (20/100/500 steps)
All runs reported `frozen_steps = {a: 0, b: 0}` across 20, 100, and 500 steps.

| Regime | Regime/Mode | `warp_cuda` vs `warp_cpu` (500-step `qpos` / `qvel` / `rew` max_abs) | `warp_cpu` vs `native_mujoco` (500-step `qpos` / `rew` max_abs) |
|---|---|---|---|
| `q1_getUp` | `zero` | `2.516e-04` / `1.360e-02` / `2.134e-05` | `2.047e-01` / `3.707e-02` |
| `q1_getUp` | `script` | `4.445e-04` / `5.220e-02` / `4.582e-05` | `2.312e-01` / `1.913e-01` |
| `q1_getUp` | `policy` | `3.114e-04` / `1.805e-02` / `3.823e-05` | `2.028e-01` / `3.445e-02` |
| `q1_lie` | `zero` | `3.405e-05` / `1.767e-03` / `1.915e-06` | `3.107e-01` / `2.866e-02` |
| `q1_lie` | `script` | `5.827e-04` / `4.516e-02` / `2.000e-01` | `3.381e-01` / `3.987e-01` |
| `q1_lie` | `policy` | `2.295e-04` / `5.784e-02` / `3.748e-06` | `3.076e-01` / `2.019e-01` |
| `q1_getUp_adversarial_ood` | `adversarial` | `3.822e-01` / `8.783e+00` / `8.588e-01` | `4.227e-01` / `8.867e-01` |

> Attribution note: Nominal `warp_cuda vs warp_cpu` stays within `O(1e-4)` on `qpos`, whereas `warp_cpu vs native_mujoco` exhibits `O(0.20–0.34)` solver divergence and high-impulse `adversarial_ood` triggers chaotic contact divergence even between `warp_cuda` and `warp_cpu`. Storing all 3 backends separates physics-engine divergence from NPU kernel precision errors.

### `D5_export_and_sim2sim` — ONNX Export & Dynamic Batch Parity
- Exported `policy.onnx` (`916,835` bytes, `opset` dynamic batch `(1, 2, 63, 64, 129)`).
- `torch_cpu vs torch_cuda` max abs diff: `4.843e-08` (`b2`) to `2.086e-07` (`b64`).
- `torch_cpu vs ORT CPUExecutionProvider` max abs diff: `1.118e-07` (`b1`) to `1.788e-07` (`b64`).
- Environment note logged transparently in `capture_6d.log`: `onnxruntime_gpu 1.32.0` CUDA EP could not load `libcublasLt.so.13` under the host CUDA 12.8 toolkit (`libonnxruntime_providers_cuda.so` fell back to `CPUExecutionProvider`), while `torch_cuda` provided exact FP32 non-TF32 GPU reference outputs and `CPUExecutionProvider` matched within `<= 1.79e-07`.

### `D6_invariants_and_faults` & `S08` GPU Throughput Sweep (RTX 4080 SUPER)
- **Structural & Numerical Invariants**:
  - `d1_all_finite`: `true`
  - `batch1_vs_batch64_slice_diff`: `max_abs = 5.960e-08`, `rmse = 2.556e-08`
  - `reset_xquat_unit_norm_max_err`: `1.192e-07`
- **`S08` Throughput Sweep (`decimation = 10`, non-TF32)**:
  - `n_envs =   64` (`5` warmup / `20` meas): `0.7866 s` → **`1,627.17 env_steps/s`** (`16,271.70 phys_steps/s`), `26.26 MiB`
  - `n_envs =  256` (`10` warmup / `30` meas): `1.2114 s` → **`6,339.62 env_steps/s`** (`63,396.19 phys_steps/s`), `29.31 MiB`
  - `n_envs = 1024` (`10` warmup / `50` meas): `2.2248 s` → **`23,013.21 env_steps/s`** (`230,132.11 phys_steps/s`), `37.59 MiB`
  - `n_envs = 4096` (`50` warmup / `200` meas): `13.9000 s` → **`58,935.16 env_steps/s`** (`589,351.56 phys_steps/s`), `69.87 MiB`

---

## 3. Artifacts & Gates

- Total GoldenPack manifest artifacts: **37 files** (`54,614,920` bytes + `capture_6d.log` `104,583` bytes + this `GPU_REPORT.md`), all `.npz` / `.pt` / `.onnx` tracked by **Git LFS**.
- Local Q-Loop gate verification:
  - `G2` (`invasion_compat`): `PASS`
  - `G3` (`spec_contract`): `PASS`
  - `G4` (`oracle_parity`, `strict_multi_dim=True`, 37/37 SHA256 verified): `PASS`
- Protected PR #2 files (`upstream/primebot_rl_mjlab/{src,tests}/`, 4 files): `git diff upstream/` empty, SHA256 byte-identical.
- Local contract unit tests (`embodiments` + `upstream/primebot_rl_mjlab`): `6 passed in 0.03s`.
