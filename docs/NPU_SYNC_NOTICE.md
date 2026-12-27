# 云端昇腾 910B NPU 同步通知（Q-Loop / `qyro-*` 统一命名升级）

> 生成时间：`2026-12-27T10:14:03+08:00` | Q-Loop 内核版本：`0.1.0`（版本保持不变）

## 1. 仓库已统一更名为 `qyro-*` 全家桶（AtomGit 主仓优先）

| 新仓库名 | AtomGit 地址（云端 NPU 只用 AtomGit） | 职责 |
|---|---|---|
| `qyro-ascend` | `https://atomgit.com/GewisLab/qyro-ascend.git` | primary_adaptation_hub_multi_embodiment |
| `qyro-env` | `https://atomgit.com/GewisLab/qyro-env.git` | no_docker_env_bootstrap_and_doctor |
| `qyro-collaboration` | `https://atomgit.com/GewisLab/qyro-collaboration.git` | roadmap_and_coordination |
| `qyro-ascend-loop` | `https://atomgit.com/GewisLab/qyro-ascend-loop.git` | engineering_loop_kernel_and_skills |

旧名迁移关系：`q1-task-bench` → `qyro-ascend`、`q1-docker` → `qyro-env`、`q1-collaboration` → `qyro-collaboration`。

## 2. 请在云端 910B 立即执行的切换命令

```bash
# A. 如果已有旧 clone，直接更新 remote（不要新建重复目录）
if [ -d ~/q1-task-bench/.git ]; then mv ~/q1-task-bench ~/qyro-ascend; fi
git -C ~/qyro-ascend remote set-url origin https://atomgit.com/GewisLab/qyro-ascend.git
git -C ~/qyro-ascend fetch origin && git -C ~/qyro-ascend checkout main && git -C ~/qyro-ascend pull --ff-only

# B. 更新/拉取 qyro-ascend-loop（版本保持 0.1.0，已补齐 4 项加固 + 极简 GPU 6D 黄金包 + 分阶段汇报）
test -d ~/qyro-ascend-loop/.git || git clone https://atomgit.com/GewisLab/qyro-ascend-loop.git ~/qyro-ascend-loop
git -C ~/qyro-ascend-loop pull --ff-only origin main
pip install --no-deps --no-build-isolation -e ~/qyro-ascend-loop

# C. 一键挂载 Skill（含随包 6+1 份 Playbooks）+ 6 个硬隔离 Agent + 4 个项目级硬拦截 Hook
python3 ~/qyro-ascend-loop/adapters/claude-code/install_claude_code.py \
  --target ~/.claude --project ~/qyro-ascend

# D. 云端 NPU 安全角色声明（严禁配 GitHub 凭证 / 严禁推送 GitHub）
export QLOOP_FORGE_ROLE=contributor_atomgit_only
```

## 3. 重要流程升级（务必遵守）

1. **极简 GPU 多维黄金包（NO full GPU training）**：
   - 先查 `golden_packs/<embodiment>/<upstream_sha>/manifest.json`，命中直接复用，不再要求 GPU 重跑长训练。
   - 新采黄金包须覆盖 6 个正交维度（`D1_op_isolated` ~ `D6_invariants_and_faults`）且至少 3 条动作/激励，防止单场景过拟合。
2. **分阶段 Loop 汇报（每轮必做）**：
   - 每轮 Loop 结束必须运行 `qloop stage-report --repo . --run-id <RUN_ID>`，输出：
     - 上一轮干了什么 & 门禁回执
     - 遗留缺口与阻塞归因
     - 下一轮 Loop 建议方案与启动命令
3. **官方仓库命名已统一 `QyroTech/*`**（严禁残留旧组织名），大文件（`.npz`/`.pt`/`.onnx`/`.om`/`.mp4`）同仓走 Git LFS。
4. **多本体架构**：`qyro-ascend/embodiments/{base,q1,t1}.py` 已建立，T1 严禁复用 Q1 的 22-DoF / 119-obs 硬编码。
5. **保护文件**：`upstream/primebot_rl_mjlab/{src,tests}/` 4 个文件对应 open PR #2，保持逐字节不变。

---

## 4. 【2026-12-27 增补】Q1 6D 黄金参考包已封存上线，Stage N3 离线验证启动清单

RTX 4080 SUPER（CUDA 12.8 / PyTorch `2.8.0+cu128` / `allow_tf32=False`）已通过极简确定性采集脚本 [`benchmark/capture_golden_pack_6d.py`](../benchmark/capture_golden_pack_6d.py) 完成全 6 维度 GoldenPack 采集并推送至 AtomGit LFS：

- **黄金包目录**：`golden_packs/q1/c03c9c76358d2a75c425200f4cef80fd4f02e8a6/`（共 37 个清单元件 + `GPU_REPORT.md` + `capture_6d.log`）
- **核心解阻点**：
  - `D2` (`d2_ppo_short_update.npz`) 已显式包含 **17 个 `init_parameter_*` 权重** 与 SGD/Adam 连续 3 步 `loss`/`gradient`/`parameter` 及 Welford `13+19=32` 合并真值，**直接解除 B01 循环反推阻塞**。
  - `D3` + `D4` 已含 3 个工况目录（`q1_getUp`、`q1_lie`、`q1_getUp_adversarial_ood`），完整区分 `warp_cuda`、`warp_cpu`、`native_mujoco` 20/100/500 步轨迹。
  - `D1`（动态 batch `1,2,63,64,129`、zero/extreme/noncontig、GAE、reset）、`D5`（`policy.onnx` + 动态 batch 推理）、`D6`（不变式）+ `S08`（4080S 4096 env = `58,935 env_steps/s` / `589,352 phys_steps/s`）全部就绪。
- **GPU 测项已全部冻结，后续无需再用 GPU；请直接在 910B 执行 Stage N3**：

```bash
git -C ~/qyro-ascend pull --ff-only origin main
git -C ~/qyro-ascend lfs pull
# 验证本地黄金包完整命中（应返回 G4 PASS）
PYTHONPATH=~/qyro-ascend-loop/src python3 - <<'PY'
from pathlib import Path
from qloop.capabilities import probe_node
from qloop.gates.g4_oracle_parity import run
r = run(Path("~/qyro-ascend").expanduser(), None, {
  "embodiment": "q1",
  "upstream_sha": "c03c9c76358d2a75c425200f4cef80fd4f02e8a6",
  "golden_oracle": {"strict_multi_dim": True, "required_dimensions": [
    "D1_op_isolated","D2_short_update","D3_physics_multi_regime",
    "D4_cross_motion_ood","D5_export_and_sim2sim","D6_invariants_and_faults"
  ], "min_cross_motion_count": 3},
}, probe_node(), "local_self_reported")
print(r.status, r.errors)
PY
```

随后按 `~/qyro-ascend` 的 Q-Loop 合同推进 **B01（PPO 连续 3 步 + Welford）→ D1/D3/D4/D5/D6 全维度 910B 精度对齐 → B02/B03 OM/Triton-Ascend 性能对齐与 S08 对比**，仅推送 AtomGit（`origin`）并发出本轮 `qloop stage-report`。

---

## 5. 【2026-12-27 12:15 升级】RTX 5090 全量 Q1（含 `model_30000.pt` + 4 份官方 ONNX）与 T1 14-DoF 双黄金包已封存（零回退）

在 RTX 5090（`CUDA 12.8` / `torch 2.8.0+cu128` / `onnxruntime-gpu 1.22.0` 实卡 `CUDAExecutionProvider` 零回退）已完成 **Q1 与 T1 全部 GPU 基线采集**，两份黄金包均已通过 `G2`/`G3`/`G4 (strict_multi_dim=True)` 并通过 Git LFS 推送 AtomGit：

1. **Q1 升级版全量黄金包**：`golden_packs/q1/c03c9c76358d2a75c425200f4cef80fd4f02e8a6/`（`44` 个清单元件，`89.8 MB`）
   - **同时覆盖**：官方正式训练权重 `model_30000.pt`（`6,290,695` B -> `checkpoint.pt`）、确定性随机初始化权重（`init_checkpoint.pt`），以及官方发布的 **全部 4 份 ONNX 模型**（`q1_getUp_os.onnx`、`2026-10-10_17-46-17.onnx`、`q1_getUp_v4.0_20260708.onnx`、`q1_lie_v1.1_20260709.onnx`）在实卡 `CUDAExecutionProvider` 下的推理真值（`d5_official_onnx_suite.npz`）。
   - **D2 (B01)**：`d2_ppo_short_update.npz` 同时包含 `random_init`（`init_parameter_*`）与 `trained_init`（`trained_init_parameter_*`）两组连续 3 步 `SGD`/`Adam` 真值及 `Welford 13+19=32`。
   - **S08 RTX 5090 基线（`model_30000.pt`）**：`4096 envs` 实测 `91,747.38 env_steps/s`（`917,473.80 phys_steps/s`）。
2. **T1 首版 14-DoF 全量黄金包**：`golden_packs/t1/fcf05c563dc6fad857f4c6f15acc1864de0214fc/`（`25` 个清单元件，`24.4 MB`，基于官方 `QyroTech/qyro-t1-urdf` @ `fcf05c56` `xml/T1-V2.xml`）
   - **硬件维度**：`dof=14, num_links=17, action_dim=14`（12 腿关节 `+-32 Nm` + 2 后轮 `+-16 Nm`），`sensordata=58`；`obs_dim` 在 `embodiments/t1.py` 暂保持 `None` 直至官方 T1 RL 仓库发布。
   - **覆盖范围**：`ActorCritic(58, 14)` `D1`、`D2`（PPO 3 步 + Welford）、`D3/D4` 3 个工况（`t1_quadruped_stand` / `t1_wheel_drive` / `t1_mode_transition_adversarial` × 3 后端 500 步）、`D5`（`policy.onnx` 实卡 CUDA EP）、`D6 + S08`（RTX 5090 `4096 envs = 12,877.88 env_steps/s`）。
3. **请 910B 立即执行更新并推进 Stage N3 → N4（无需再等待任何 GPU 任务）**：

```bash
git -C ~/qyro-ascend pull --ff-only origin main
git -C ~/qyro-ascend lfs pull
```
