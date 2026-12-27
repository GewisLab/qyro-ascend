# Q1 6D Frozen GoldenPack GPU Verification Report (RTX 5090, Official + Random-Init + 4 Official ONNX)

> Generated: `2026-12-27T12:07:00+08:00` | Pinned upstream (`QyroTech/qyro_rl_mjlab`): `c03c9c76358d2a75c425200f4cef80fd4f02e8a6` | `mjlab`: `4a19cb64fcc2c25f372d75adf998f8a79f55b727`

## 1. Environment & Zero-Fallback Verdict

- **GPU Instance**: AutoDL `pro-79839e8b1d62` — `NVIDIA GeForce RTX 5090` (`32607 MiB`, Blackwell `sm_120`, Driver `580.105.08`)
- **Software Stack**: `Python 3.12.3`, `torch 2.8.0+cu128`, `CUDA 12.8` (`allow_tf32 = False`, `NVIDIA_TF32_OVERRIDE = 0`), `mujoco 3.7.0`, `warp-lang 1.12.1`, `mujoco-warp 3.7.0.1`, `rsl-rl-lib 5.0.1`, `mjlab 1.3.0`, `onnx 1.18.0`, `onnxruntime-gpu 1.22.0`
- **Weights Coverage**:
  1. Official trained checkpoint: `model_30000.pt` (`6,290,695` bytes -> `checkpoint.pt`)
  2. Deterministic random-init checkpoint: `init_checkpoint.pt` (`3,919,318` bytes)
  3. All 4 official published Q1 ONNX models (`q1_getUp_os.onnx`, `2026-10-10_17-46-17.onnx`, `q1_getUp_v4.0_20260708.onnx`, `q1_lie_v1.1_20260709.onnx`)
- **Zero-Fallback Audit**:
  - `CUDAExecutionProvider` **actively verified on RTX 5090 GPU** (`['CUDAExecutionProvider', 'CPUExecutionProvider']`) across `policy.onnx`, `policy_init.onnx`, and all 4 official ONNX models with zero `Failed to load library` errors.
  - All 44 manifest artifacts (`89,792,666` bytes) + all 39 `.npz` arrays passed byte size, SHA256, finiteness (`non-finite=[]`), Q-Loop `G2`/`G3`/`G4 (strict_multi_dim=True)`, and `pytest` checks.

---

## 2. Dimension-by-Dimension Verified Metrics (`D1`–`D6` + `S08`)

### `D1_op_isolated` (Official `model_30000.pt` & Random-Init)
- **Official Trained (`torch_cpu` vs `torch_cuda`, shared slice)**: `b1=1.758e-06`, `b2=7.153e-07`, `b63=8.583e-06`, `b64=7.629e-06`, `b129=7.629e-06`; `zero=3.576e-07`, `extreme=3.815e-06`, `noncontig=1.144e-05`
- **Random-Init (`torch_cpu` vs `torch_cuda`, shared slice)**: `b1=6.706e-08`, `b2=4.470e-08`, `b63=1.714e-07`, `b64=1.639e-07`, `b129=1.788e-07`; `zero=1.118e-08`, `extreme=2.384e-07`, `noncontig=1.211e-07`
- **GAE (`24x64`)**: `gae_adv max_abs = 0.0`, `gae_ret max_abs = 0.0`
- **Reset parity**: `warp_cuda vs warp_cpu` `contact_count equal=true (27)` & `qpos=0.0`; `warp_cpu vs native_mujoco` `contact_count=(27 vs 2)` & `qpos=2.980e-08`.

### `D2_short_update` (B01 PPO 3 Consecutive Steps + Welford Merge)
- Both `random_init` (`init_parameter_*`) AND `trained_init` (`trained_init_parameter_*` loaded from `model_30000.pt` actor) captured alongside `welford_xa/xb` (`13 + 19 = 32`):
  - **Random-Init `SGD` (3 steps)**: `loss <= 1.192e-07`, `max_grad_diff <= 2.235e-08`, `max_param_diff <= 3.725e-09`
  - **Random-Init `Adam` (3 steps)**: `loss <= 2.384e-07`, `max_grad_diff <= 2.654e-08`, `max_param_diff <= 1.164e-05`
  - **Trained-Init `SGD` (3 steps)**: `loss <= 1.192e-07`, `max_grad_diff <= 5.215e-08`, `max_param_diff <= 3.725e-09`
  - **Trained-Init `Adam` (3 steps)**: `loss <= 1.192e-07`, `max_grad_diff <= 2.980e-08`, `max_param_diff <= 1.164e-05`

### `D3_physics_multi_regime` & `D4_cross_motion_ood` (3 Regimes × 3 Backends, 500 steps)
All runs finite (`non-finite=[]`), separated cleanly across `warp_cuda`, `warp_cpu`, and `native_mujoco`:

| Regime | Mode | `warp_cuda vs warp_cpu` (500-step `qpos` / `qvel` max_abs) | `warp_cpu vs native_mujoco` (500-step `qpos` / `qvel` max_abs) |
|---|---|---|---|
| `q1_getUp` | `zero` | `2.144e-04` / `1.094e-02` | `2.047e-01` / `5.849e+00` |
| `q1_getUp` | `script` | `4.297e-04` / `5.465e-02` | `2.312e-01` / `6.557e+00` |
| `q1_getUp` | `policy_init` | `2.291e-04` / `3.224e-02` | `2.028e-01` / `5.982e+00` |
| `q1_getUp` | `policy` (`model_30000.pt`) | `9.309e-01` / `9.727e+00` | `1.687e+00` / `3.100e+01` |
| `q1_lie` | `zero` | `2.659e-04` / `1.923e-02` | `3.107e-01` / `9.226e+00` |
| `q1_lie` | `script` | `3.198e-04` / `8.718e-02` | `3.381e-01` / `9.962e+00` |
| `q1_lie` | `policy` (`model_30000.pt`) | `3.929e-02` / `1.774e+00` | `1.174e+00` / `2.513e+01` |
| `q1_getUp_adversarial_ood` | `adversarial` | `3.656e-01` / `8.873e+00` | `4.227e-01` / `1.162e+01` |

> High-gain closed-loop `model_30000.pt` standing/get-up control amplifies chaotic contact timing divergence across solvers (`warp_cuda` vs `warp_cpu` vs `native_mujoco`), giving NPU teams true closed-loop physical chaos sensitivity benchmarks instead of zero/random-only trajectories.

### `D5_export_and_sim2sim` (Zero-Fallback Real ORT `CUDAExecutionProvider` + 4 Official ONNX)
- Exported `policy.onnx` (`model_30000.pt`, dynamic batches `1,2,63,64,129`): `Torch CPU vs ORT CUDAExecutionProvider` max abs = `4.768e-07 ~ 1.526e-05`; `ORT CPU vs ORT CUDA` = `1.907e-06 ~ 1.526e-05`.
- Exported `policy_init.onnx` (`init_checkpoint.pt`, batches `1,2,63,64,129`): `Torch CPU vs ORT CUDA` = `5.960e-08 ~ 2.086e-07`.
- **All 4 Official Published Q1 ONNX Models (`ORT CPU` vs REAL `ORT CUDA`)**:
  - `q1_getUp_os.onnx` (`916,378` B, input `obs[1,119]`): `max_abs = 1.907e-06`
  - `2026-10-10_17-46-17.onnx` (`1,452,870` B, inputs `obs[1,119]`, `time_step[1,1]`): `max_abs = 1.907e-06`
  - `q1_getUp_v4.0_20260708.onnx` (`916,378` B, input `obs[1,119]`): `max_abs = 1.907e-06`
  - `q1_lie_v1.1_20260709.onnx` (`916,378` B, input `obs[1,119]`): `max_abs = 1.907e-05`

### `D6_invariants_and_faults` & `S08` RTX 5090 Throughput (`model_30000.pt`)
- `d1_all_finite = true`; `batch1_vs_batch64_slice_diff = 1.669e-06` (`init = 8.196e-08`); `reset_xquat_unit_norm_max_err = 1.192e-07`.
- **RTX 5090 Sweep (`decimation = 10`)**:
  - `64` envs: `2,340.61 env_steps/s` (`23,406.07 phys_steps/s`), `28.94 MiB`
  - `256` envs: `9,061.86 env_steps/s` (`90,618.63 phys_steps/s`), `31.98 MiB`
  - `1024` envs: `34,056.25 env_steps/s` (`340,562.48 phys_steps/s`), `40.27 MiB`
  - `4096` envs: **`91,747.38 env_steps/s`** (**`917,473.80 phys_steps/s`**), `70.23 MiB`
