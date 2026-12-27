# Q-Loop Stage Report — `QLOOP-20261227-191625-q1-rl_tracking-stage-n5-910b-e2e-throughput`

- **Generated At (UTC+8)**: `2026-12-27T20:17:55+08:00`
- **Title**: Stage N5: 910B e2e throughput, NPU physics/contact kernels & short PPO loop
- **Target Repo / Embodiment / Workload**: `qyro_rl_mjlab` / `q1` / `rl_tracking`
- **Invasiveness Tier**: `Tier-2`
- **Parent Run**: `QLOOP-20261227-055244-t1-rl_tracking-offline-n4`
- **Current State**: `BLOCKED` (rollbacks: `0`)
- **Frozen GoldenPack Cache**: `HIT` (`golden_packs/q1/c03c9c76358d2a75c425200f4cef80fd4f02e8a6`)

## 1. 上一轮 Loop 完成摘要（What Was Done & Verified）

| Gate | Status | Trust Level | Signature |
|---|---|---|---|
| `g1` | `PASS` | `local_self_reported` | `valid` |
| `g2` | `PASS` | `local_self_reported` | `valid` |
| `g3` | `PASS` | `local_self_reported` | `valid` |
| `g4` | `FAIL` | `local_self_reported` | `valid` |
| `g5` | `PASS` | `local_self_reported` | `valid` |
| `g6` | `PASS` | `local_self_reported` | `valid` |

- **Red-Team Gate #2**: verdict=`PASS`, attacks=7
- **Preserved Non-Claims**:
  - No GPU use, GitHub connection, protected upstream edit or T1 obs_dim unlock is permitted.
  - Kernel-only speedups are not end-to-end training speedups.
  - No full NPU contact/constraint physics is claimed unless the 20/100/500 evidence passes.
  - TorchAir or OM paths are optional; unavailable backends remain explicit non-claims rather than silent fallbacks.
  - RTX 5090 comparisons are descriptive because NPU runs use CPU native physics unless explicitly stated.

## 2. 遗留缺口与阻塞归因（Open Gaps & Blockers）

- BLOCKED: Throughput, operators, PPO closed loop and N3/N4 regression pass; full same-state contact qfrc_constraint/qacc parity fails and T1 wheel-spin frame 500 is non-finite
- Gate `g4` is `FAIL`: Parity command failed (rc=1): /workspace/q1/venv/bin/python benchmark/validate_n5_contact.py --output .qloop/runs/QLOOP-20261227-191625-q1-rl_tracking-stage-n5-910b-e2e-throughput/evidence/contact

## 3. 下一轮 Loop 建议方案（Next Loop Proposal）

- **Recommended Title**: Stage N6: contact regularization/friction parity and fused T1 kernels
- **Goal**: Resolve MuJoCo efc_R/Newton normal-force parity, add friction/equality rows, then generalize fused T1 FK/RNEA/CRBA kernels
- **GPU Oracle Needed?**: `No (reuse cached GoldenPack)`
- **Init Command**:

```bash
qloop init --repo . --target-repo qyro_rl_mjlab --embodiment q1 --workload rl_tracking --tier 2 --parent-run QLOOP-20261227-191625-q1-rl_tracking-stage-n5-910b-e2e-throughput --title "Stage N6: contact regularization/friction parity and fused T1 kernels"
```

### Exit Criteria
- All required gates (`g1`–`g6`) signed and verified; zero un-addressed red-team counterexamples.
- Run `qloop stage-report` again at the end of the next stage.

## 4. N5 实测对比与剩余瓶颈

| 路径 | 优化前 env-steps/s | 优化后 env-steps/s | 归因 |
|---|---:|---:|---|
| Q1 Eager | 93.36（旧指标） | 107.02 | 旧 E2E 重复计入 launch；新值 21,527.83 ms/control-step，CPU official sim/manager 占 21,522.89 ms |
| Q1 TorchAir | — | 93.93 | 不影响 CPU simulation 瓶颈 |
| T1 Eager | 1,644.13 | 10,110.54 | 串行 Python `mj_step` → C++/OpenMP，位级 parity 后实测 |
| T1 TorchAir | — | 8,698.88 | 不影响 C++ simulation 瓶颈 |

- 旧 `69 host_sync` = 48 次 transfer 边界 + 21 次显式 synchronize（含 warmup/profiler），不是单步 69 次。
- Q1/T1 Eager 与 TorchAir 在 batch 1/2/63/64/129/2304 均保持 `atol=1e-5, rtol=0.01`。
- 算子 batch 64/256/1024/2304/4096 全通过；T1 fused kernel 仍为 unsupported，eager FP64 单独归因。
- PPO：20 iterations、98 optimizer updates、1,960 gradient checks；OM vs ONNX max-abs `8.34e-7`。
- N3/N4 全量回归通过；测试 `134 passed, 3 skipped`。
- Contact 阻塞：Q1 full qfrc max-error `10.98–38.35`、qacc `146.20–793.04`；T1 full qfrc `55.10–157.61`、qacc `35.32–152.54`，wheel-spin frame 500 non-finite。

详细数据、profiling 与 Non-Claims 见 `reports/N5_PERFORMANCE_CONTACT_2026-12-27.md`。N6 优先解决 `efc_R`/Newton normal-force parity 与摩擦/等式行，再扩展 T1 fused kernels。

