# qyro-ascend（原 `q1-task-bench`）

启元机器人（`QyroTech`）全栈（**Q1 / T1 / 未来新机型**）GPU→昇腾 NPU 适配中枢：通用底座、多本体插件（`embodiments/`）、多维度冻结黄金包（`golden_packs/`）、Triton 算子、物理仿真与统一 benchmark。

> **全家桶四仓**：[`qyro-ascend`](https://atomgit.com/GewisLab/qyro-ascend)（主代码/证据） · [`qyro-env`](https://atomgit.com/GewisLab/qyro-env)（无 Docker 一键装机） · [`qyro-ascend-loop`](https://atomgit.com/GewisLab/qyro-ascend-loop)（Q-Loop 状态机/门禁/Skill） · [`qyro-collaboration`](https://atomgit.com/GewisLab/qyro-collaboration)（路线图与协作）

**当前首个锁定本体 Q1（探索版）**：22 自由度（腿 6×2 + 臂 4×2 + 腰 2）、26 连杆、88cm/16kg，MJCF/URDF 资产来自启元官方仓库（仅引用不分发）。T1 插件已在 `embodiments/t1.py` 预留（显式禁用误用 Q1 维度）。

## 定位

本仓库是 GewisLab Q1 技术栈的**任务、数据与异构执行中枢**：

```text
QyroTech/primebot_rl_mjlab  ← 官方 Q1 任务、资产与精度参考
            │
            ▼
GewisLab/qyro-ascend             ← 多本体任务/数据/benchmark + 黄金包 + Ascend 训练/推理/物理算子
            │
            ▼
GewisLab/qyro-env                ← 无 Docker 一键环境配置与自检（原 q1-docker）
```

`ascend/` 是 Ascend 专属实现；通用设备抽象、benchmark schema 和精度工具按小 PR 向上游贡献。

## 目录

| 目录 | 内容 |
|---|---|
| `tasks/` | Q1 任务定义与配置 |
| `datasets/` | 动作数据集清单与转换脚本 |
| `benchmark/` | 统一 benchmark 协议与指标定义 |
| `ascend/` | NPU/GPU 运行时、PPO、Triton、物理算子、CLI 与测试 |
| `reports/` | 精度、性能、审计与复现证据 |
| `docs/` | 架构、适配与上游贡献文档 |
| `scripts/` | 仓库级工具脚本 |

## 统一 benchmark 指标

与 mjlab 官方 `scripts/benchmarks/generate_report.py` 的指标定义对齐：

| 指标 | 含义 | 单位 | 方向 |
|---|---|---|---|
| `success_rate` | 回合成功率（未触发终止） | % | 越高越好 |
| `mpkpe` | 平均每关节位置误差（Mean Per-Keypoint Position Error） | m | 越低越好 |
| `r_mpkpe` | 根对齐后的 MPKPE（去掉全局漂移） | m | 越低越好 |
| `ee_pos_error` | 末端位置误差 | m | 越低越好 |
| `ee_ori_error` | 末端姿态误差 | rad | 越低越好 |
| `joint_vel_error` | 关节速度误差 | rad/s | 越低越好 |
| `env_steps_per_sec` | 训练吞吐（env-step/秒） | - | 越高越好 |
| `physics_steps_per_sec` | 物理仿真吞吐（物理步/秒） | - | 越高越好 |

## 快速开始

```bash
# 1. 准备官方 Q1 栈（上游，不建 fork）
git clone https://atomgit.com/QyroTech/primebot_rl_mjlab.git
git clone https://atomgit.com/QyroTech/mjlab.git

# 2. 安装 Ascend 运行时
cd ascend
pip install -r requirements-native.txt
pip install --no-deps -e .
cd ..

# 3. 配置官方资产（仅引用，不复制）
export Q1_XML=/path/to/primebot_rl_mjlab/src/assets/robots/q1_v3/xml/q1_v3_mc_without_scene.xml
export Q1_MOTION=/path/to/primebot_rl_mjlab/src/assets/motions/q1/q1_getUp.npz

# 4. NPU 训练：自动标定真实 worker 数
q1-ascend-train --device npu:0 --num-envs 2304 --workers auto \
  --iterations 3000 --gae-backend triton

# 5. 评估 / benchmark / 物理算子
q1-ascend-eval --ckpt logs/training/<run>/model_3000.pt --device npu:0
q1-ascend-bench --backend native --checkpoint logs/training/<run>/model_3000.pt \
  --device npu:0 --num-envs 512 --iterations 50
q1-ascend-physics-bench --output reports/physics_benchmark.json
```

## 数据集来源

| 数据集 | 格式 | 规模 | 许可 | 用途 |
|---|---|---|---|---|
| `challenge-2026/challenge_data` | LeRobot v2.1 | ~5TB（官方数据） | CC-BY-SA-4.0 | 家庭双臂操作任务 |
| `night-da/primebot-motion-dataset` | LeRobot v3.0 | 852 帧 / 2 episode | Apache-2.0 | 数据管线验证 |
| 启元官方动作库 | npz | getUp / lie | 官方声明 | tracking 基线 |

详细说明见 `datasets/README.md`。

## 上游协作

- Issue / PR 走**临时 fork** 流程：`ag-cli repo fork` → 修改 → PR → 合并后删除 fork
- 当前进行中：AtomGit `QyroTech/primebot_rl_mjlab#1,#2` & GitHub `QyroTech/qyro_rl_mjlab#1` + PR `#2`（vendor-neutral device/benchmark/parity bundle）
- AtomGit 是唯一开发主仓；GitHub `GewisLab/*` 由 GitHub Actions 定期镜像；官方 `QyroTech/*` PR/Issue 仅由 Maintainer 控制面提交。

## 2026-12-27 阶段成果总览（RTX 5090 + Ascend 910B）

- **GPU 冻结 6D 黄金参考包（RTX 5090 / CUDA 12.8 / `allow_tf32=False` / 零回退 `CUDAExecutionProvider`）**：
  - **Q1**（[`golden_packs/q1/c03c9c76...`](golden_packs/q1/c03c9c76358d2a75c425200f4cef80fd4f02e8a6/GPU_REPORT.md)）：`44` 个清单元件，涵盖官方 `model_30000.pt`、随机初始化权重、全部 `4` 份官方发布 ONNX，及 `4096 envs = 91,747.38 env_steps/s`。
  - **T1**（[`golden_packs/t1/fcf05c56...`](golden_packs/t1/fcf05c563dc6fad857f4c6f15acc1864de0214fc/GPU_REPORT.md)）：基于官方 `QyroTech/qyro-t1-urdf` @ `fcf05c56`（`T1-V2.xml` 14-DoF 轮腿），`25` 个清单元件，`4096 envs = 12,877.88 env_steps/s`。
- **昇腾 910B 离线适配（`Ascend910_9382` / CANN 9.2.0 / 阶段 N3 + N4 + N5）**：
  - 修复 `benchmark/acl_om_infer.py` 并全部通过 Q1（`6` 组 ONNX/OM，`max_abs <= 2.29e-5`）与 T1（`5` 个 batch，`max_abs <= 2.41e-7`）实卡 ATC OM 推理精度门禁（`--precision_mode=must_keep_origin_dtype`）。
  - 完成 Q1/T1 维度泛化 `FK`/`RNEA`/`Mass`/`GAE`/`ObsNormalizer` 910B 算子校验；T1 `2304 envs` 从 `1,644.13` 提升至 `10,110.54 env-steps/s`（C++/OpenMP 位级对账）。
  - 完成 910B 短程真实 PPO（20 iterations → ONNX → ATC OM 实卡误差 `8.34e-7`）。
  - **已知未解决阻塞（N6 待攻关）**：完整多体接触约束（`efc_R` 正则化、摩擦锥、`T1 wheel-spin` 第 500 步数值发散）尚未通过 20/100/500 步精度门禁，详见 [`reports/N5_PERFORMANCE_CONTACT_2026-12-27.md`](reports/N5_PERFORMANCE_CONTACT_2026-12-27.md)。

## 许可

本仓库的原创代码采用 Apache-2.0。Q1 官方资产（MJCF/URDF/motion）遵守各自仓库
的使用声明，本仓库仅引用、不重新分发。
