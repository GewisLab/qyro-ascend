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
