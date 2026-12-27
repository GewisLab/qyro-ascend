# T1 6D Frozen GoldenPack GPU Verification Report (RTX 5090, Official `T1-V2.xml` 14-DoF)

> Generated: `2026-12-27T12:13:00+08:00` | Pinned upstream (`QyroTech/qyro-t1-urdf`): `fcf05c563dc6fad857f4c6f15acc1864de0214fc`

## 1. Environment & Upstream Status Note

- **GPU Instance**: AutoDL `pro-79839e8b1d62` — `NVIDIA GeForce RTX 5090` (`32607 MiB`, Blackwell `sm_120`, Driver `580.105.08`)
- **Software Stack**: `Python 3.12.3`, `torch 2.8.0+cu128`, `CUDA 12.8` (`allow_tf32 = False`, `NVIDIA_TF32_OVERRIDE = 0`), `mujoco 3.7.0`, `warp-lang 1.12.1`, `mujoco-warp 3.7.0.1`, `onnx 1.18.0`, `onnxruntime-gpu 1.22.0`
- **T1 Upstream Boundary Verified**:
  - `QyroTech/qyro-t1-urdf` @ `fcf05c56` provides `xml/T1-V2.xml` (`nq=21`, `nv=20`, `nu=14`, `nsensor=47` / `sensordata=58`, `nbody=18`: 12 leg motors `[-32, 32] Nm` + 2 rear wheel motors `[-16, 16] Nm`).
  - Official QyroTech has **not yet open-sourced** a T1 RL training task/motion dataset or trained `.pt` weights; therefore this pack freezes a deterministic `ActorCritic(58, 14)` + official `T1-V2.xml` 3-backend physics/PPO/ONNX/S08 GPU baseline.
- **Zero-Fallback Audit**: `CUDAExecutionProvider` actively verified on RTX 5090 (`['CUDAExecutionProvider', 'CPUExecutionProvider']`), all 25 artifacts (`24,425,065` bytes) + 22 `.npz` arrays passed byte size, SHA256, finiteness (`non-finite=[]`), Q-Loop `G2`/`G3`/`G4 (strict_multi_dim=True)`, and `pytest` checks.

---

## 2. Dimension-by-Dimension Verified Metrics (`D1`–`D6` + `S08`)

### `D1_op_isolated` (`ActorCritic(58, 14)` + `T1-V2.xml` Reset)
- **Dynamic batch (`torch_cpu` vs `torch_cuda`, shared slice)**: `b1=3.725e-08`, `b2=5.215e-08`, `b63=1.788e-07`, `b64=1.788e-07`, `b129=1.937e-07`
- **Edge & non-contiguous**: `zero=1.490e-08`, `extreme=1.788e-07`, `noncontig=1.043e-07`
- **GAE (`24x64`)**: `gae_adv = 0.0`, `gae_ret = 0.0`
- **3-backend Reset (`T1-V2.xml` neutral standing posture inside joint limits)**:
  - `warp_cuda` vs `warp_cpu`: `qpos max_abs = 0.0`, `sensordata max_abs = 9.350e-08`
  - `warp_cpu` vs `native_mujoco`: `qpos max_abs = 4.768e-08`, `sensordata max_abs = 2.806e-07`

### `D2_short_update` (T1 14-DoF PPO 3 Consecutive Steps + Welford Merge)
- `SGD` (3 steps, CPU vs CUDA): `loss <= 1.192e-07`, `max_grad_diff <= 1.164e-08`, `max_param_diff <= 3.725e-09`
- `Adam` (3 steps, CPU vs CUDA): `loss <= 1.192e-07`, `max_grad_diff <= 5.115e-08`, `max_param_diff <= 2.172e-05`
- Includes explicit `init_parameter_*` weights and `welford_xa/xb` (`13 + 19 = 32`).

### `D3_physics_multi_regime` & `D4_cross_motion_ood` (3 Regimes × 3 Backends, 500 steps)
All 22 `.npz` files are finite (`non-finite=[]`):
- `t1_quadruped_stand` (`zero` & `pd_hold`):
  - `zero` (500-step): `warp_cuda vs warp_cpu` `qpos_max=2.515e-02`, `warp_cpu vs native` `qpos_max=5.813e-03`
  - `pd_hold` (500-step open-loop torque, no joint damping in XML): `warp_cuda vs warp_cpu` `qpos_max=9.990e+00`, `warp_cpu vs native` `5.634e+00`
- `t1_wheel_drive` (`wheel_spin`, continuous `4.5 Nm` wheel torque on unbounded low-inertia `RL_FOOT`/`RR_FOOT` joints `range="-1e+12 1e+12"`): continuous free-wheel spin reaches `O(1e3)` rad over 10s (`qpos_max=7.910e+03` / `8.955e+03`) with finite dynamics across all 3 backends.
- `t1_mode_transition_adversarial` (`adversarial` coupled leg `+-32 Nm` & wheel `+-16 Nm` chirp/impulse): `warp_cuda vs warp_cpu` `4.011e+03`, `warp_cpu vs native` `4.002e+03` (reference chaotic wheel-leg stress arrays preserved across all 3 backends).

### `D5_export_and_sim2sim` (Zero-Fallback Real ORT `CUDAExecutionProvider`)
- `policy.onnx` (dynamic batch `1,2,63,64,129`, active `['CUDAExecutionProvider', 'CPUExecutionProvider']`):
  - `Torch CPU vs Torch CUDA`: `5.960e-08 ~ 2.235e-07`
  - `Torch CPU vs ORT CPU`: `1.192e-07 ~ 1.788e-07`
  - `Torch CPU vs ORT CUDA`: `7.451e-08 ~ 2.086e-07`
  - `ORT CPU vs ORT CUDA`: `1.118e-07 ~ 2.012e-07`

### `D6_invariants_and_faults` & `S08` RTX 5090 Throughput
- `d1_all_finite = true`; `batch1_vs_batch64_slice_diff = 3.725e-08`; `reset_xquat_unit_norm_max_err = 1.192e-07`; `actuator_limits_verified = true`.
- **RTX 5090 Sweep (`decimation = 10`)**:
  - `64` envs: `1,137.12 env_steps/s` (`11,371.21 phys_steps/s`), `18.95 MiB`
  - `256` envs: `3,235.71 env_steps/s` (`32,357.06 phys_steps/s`), `19.58 MiB`
  - `1024` envs: `11,057.57 env_steps/s` (`110,575.68 phys_steps/s`), `22.08 MiB`
  - `4096` envs: **`12,877.88 env_steps/s`** (**`128,778.84 phys_steps/s`**), `35.09 MiB`
- **Logged Solver Note**: During high-env un-tuned random-policy mesh collisions in `S08`, `mujoco_warp` emitted repeated `nefc overflow` warnings (default `njmax` exceeded, max requested `398`). Repeated overflow lines in `capture_t1_6d.log` (`68,456` occurrences) were collapsed into a single losslessly counted summary line (`6,953` bytes) to comply with Q-Loop `G2` (<2 MB non-LFS limit).
