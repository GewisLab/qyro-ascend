# qyro-ascend (formerly `q1-task-bench`)

Multi-embodiment (**Q1 / T1 / future QyroTech robots**) GPU-to-Ascend NPU adaptation hub: shared Ascend runtime, embodiment plugins (`embodiments/`), minimal-GPU 6D frozen golden packs (`golden_packs/`), Triton kernels, physics operators, and vendor-neutral upstream bundles.

> **Unified `qyro-*` 4-repo family**: [`qyro-ascend`](https://github.com/GewisLab/qyro-ascend) · [`qyro-env`](https://github.com/GewisLab/qyro-env) · [`qyro-ascend-loop`](https://github.com/GewisLab/qyro-ascend-loop) · [`qyro-collaboration`](https://github.com/GewisLab/qyro-collaboration)

> 中文文档见 [README.md](README.md)（AtomGit 主仓库默认中文）。

**First locked embodiment — Q1**: 22 DOF (legs 6×2 + arms 4×2 + waist 2), 26 links, 88 cm / 16 kg. MJCF/URDF assets come from the official QyroTech repositories (referenced, not redistributed). T1 plugin stub lives in `embodiments/t1.py` with explicit `None` dimensions so Q1's 22-DoF contract is never silently reused.

## Role

This repository is the **tasks, data and heterogeneous-execution hub** of the GewisLab Q1 stack:

```text
QyroTech/primebot_rl_mjlab  ← official Q1 tasks, assets and precision reference
            │
            ▼
GewisLab/qyro-ascend             ← multi-embodiment tasks / data / benchmark + GoldenPacks + Ascend runtime
            │
            ▼
GewisLab/qyro-env                ← No-Docker one-command env bootstrap & doctor (renamed from q1-docker)
```

`ascend/` contains Ascend-specific implementations; generic device abstraction, benchmark schema and parity tools are contributed upstream as small PRs.

## Layout

| Directory | Contents |
|---|---|
| `tasks/` | Q1 task definitions and configs |
| `datasets/` | Motion dataset manifests and conversion scripts |
| `benchmark/` | Unified benchmark protocol and metrics |
| `ascend/` | NPU/GPU runtime, PPO, Triton kernels, physics ops, CLI and tests |
| `reports/` | Accuracy, performance, audit and reproduction evidence |
| `docs/` | Architecture, adaptation and upstream contribution docs |
| `scripts/` | Repository-level utility scripts |

## Unified benchmark metrics

Aligned with mjlab's official `scripts/benchmarks/generate_report.py`:

| Metric | Meaning | Unit | Direction |
|---|---|---|---|
| `success_rate` | Episode success rate (no termination triggered) | % | higher |
| `mpkpe` | Mean Per-Keypoint Position Error | m | lower |
| `r_mpkpe` | Root-aligned MPKPE (global drift removed) | m | lower |
| `ee_pos_error` | End-effector position error | m | lower |
| `ee_ori_error` | End-effector orientation error | rad | lower |
| `joint_vel_error` | Joint velocity error | rad/s | lower |
| `env_steps_per_sec` | Training throughput (env-steps/s) | - | higher |
| `physics_steps_per_sec` | Physics simulation throughput (physics steps/s) | - | higher |

## Quick start

```bash
# 1. Prepare the official Q1 stack (upstream, no long-lived fork)
git clone https://atomgit.com/QyroTech/primebot_rl_mjlab.git
git clone https://atomgit.com/QyroTech/mjlab.git

# 2. Install the Ascend runtime
cd ascend
pip install -r requirements-native.txt
pip install --no-deps -e .
cd ..

# 3. Point to official assets (referenced, not copied)
export Q1_XML=/path/to/primebot_rl_mjlab/src/assets/robots/q1_v3/xml/q1_v3_mc_without_scene.xml
export Q1_MOTION=/path/to/primebot_rl_mjlab/src/assets/motions/q1/q1_getUp.npz

# 4. NPU training: automatically calibrate worker count
q1-ascend-train --device npu:0 --num-envs 2304 --workers auto \
  --iterations 3000 --gae-backend triton

# 5. Evaluation / benchmark / physics ops
q1-ascend-eval --ckpt logs/training/<run>/model_3000.pt --device npu:0
q1-ascend-bench --backend native --checkpoint logs/training/<run>/model_3000.pt \
  --device npu:0 --num-envs 512 --iterations 50
q1-ascend-physics-bench --output reports/physics_benchmark.json
```

## Datasets

| Dataset | Format | Scale | License | Purpose |
|---|---|---|---|---|
| `challenge-2026/challenge_data` | LeRobot v2.1 | ~5TB (official) | CC-BY-SA-4.0 | Bimanual household manipulation |
| `night-da/primebot-motion-dataset` | LeRobot v3.0 | 852 frames / 2 episodes | Apache-2.0 | Data pipeline validation |
| QYRO official motion library | npz | getUp / lie | official terms | Tracking baseline |

See `datasets/README.md` for details.

## Upstream collaboration

- Issue/PR flow uses a **temporary fork**: `ag-cli repo fork` → modify → PR → delete fork after merge
- In progress: AtomGit `QyroTech/primebot_rl_mjlab#1,#2` & GitHub `QyroTech/qyro_rl_mjlab#1` + PR `#2`

## 2026-12-27 Milestone Summary (RTX 5090 + Ascend 910B)

- **Frozen 6D GPU GoldenPacks (RTX 5090 / CUDA 12.8 / `allow_tf32=False` / Zero-Fallback `CUDAExecutionProvider`)**:
  - **Q1** ([`golden_packs/q1/c03c9c76...`](golden_packs/q1/c03c9c76358d2a75c425200f4cef80fd4f02e8a6/GPU_REPORT.md)): `44` manifest artifacts covering official `model_30000.pt`, random-init baseline, all `4` published ONNX models, and `S08 = 91,747.38 env_steps/s` (`4096 envs`).
  - **T1** ([`golden_packs/t1/fcf05c56...`](golden_packs/t1/fcf05c563dc6fad857f4c6f15acc1864de0214fc/GPU_REPORT.md)): `25` artifacts grounded on official `QyroTech/qyro-t1-urdf` @ `fcf05c56` (`T1-V2.xml` 14-DoF wheel-legged), `S08 = 12,877.88 env_steps/s` (`4096 envs`).
- **Ascend 910B Offline Adaptation (`Ascend910_9382` / CANN 9.2.0 / Stages N3–N5)**:
  - Repaired `benchmark/acl_om_infer.py` and passed all Q1 (`6` models, `max_abs <= 2.29e-5`) and T1 (`5` batches, `max_abs <= 2.41e-7`) ONNX → ATC (`must_keep_origin_dtype`) → ACL OM hardware parity gates.
  - Generalized physics operators across Q1/T1; accelerated T1 hybrid CPU C++/OpenMP rollout from `1,644.13` to `10,110.54 env-steps/s` (`2304 envs`, bit-exact against serial `mj_step`).
  - Verified 20-iter real 910B PPO training → ONNX export → ATC OM closed-loop inference (`max_abs = 8.34e-7`).
  - **Open N6 Blocker**: Full NPU contact/constraint solver parity (`efc_R` regularization, friction cone, T1 `wheel-spin` frame-500 non-finite output) remains honestly `BLOCKED`; see [`reports/N5_PERFORMANCE_CONTACT_2026-12-27.md`](reports/N5_PERFORMANCE_CONTACT_2026-12-27.md).

## License

Original code in this repository is Apache-2.0. Official Q1 assets (MJCF/URDF/motion) follow their own repository terms; this repository only references them and does not redistribute them.
