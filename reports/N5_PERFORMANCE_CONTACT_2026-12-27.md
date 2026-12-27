# Stage N5 — 910B 吞吐、NPU 算子与短程 PPO 闭环

- Run: `QLOOP-20261227-191625-q1-rl_tracking-stage-n5-910b-e2e-throughput`
- Device: Ascend910_9382 / CANN 9.2.0
- 精度门禁: `atol=1e-5`, `rtol=0.01`，未放宽
- GPU / GitHub: 未使用

## 1. 端到端吞吐对比（2304 envs）

| 本体 / 路径 | 优化前 env-steps/s | 优化后 env-steps/s | 说明 |
|---|---:|---:|---|
| Q1 Eager | 93.36（旧指标） | 107.02 | 旧 Q1 E2E 重复计入 launch，不能作为严格加速比；新值为 wall-clock |
| Q1 TorchAir | — | 93.93 | 比 Eager 慢，policy 不是当前瓶颈 |
| T1 Eager | 1,644.13 | 10,110.54 | 串行 Python `mj_step` 切换为 C++/OpenMP 批量推进 |
| T1 TorchAir | — | 8,698.88 | 比 Eager 慢 |

T1 C++ 路径在测量前通过 4 env × 3 control-step 的串行 native `mj_step` 位级一致性门禁，覆盖 qpos/qvel/sensordata/contact/ctrl。切换后端后的 6.15× 是实测吞吐比，但不宣称与 GPU Warp 后端完全同口径。

RTX 5090 冻结参考：Q1 `91,747.38`，T1 `12,877.88` env-steps/s（4096 envs + GPU simulation）。N5 的 2304-env CPU physics 结果仅作客观对比，不宣称达到或超过 GPU 基线。

## 2. 阶段耗时与 Host Sync 归因

旧 Q1 的 `69` 不是单步同步数：`48` 次 H2D/D2H 边界加 `21` 次显式 NPU synchronize，分布于 3 次 warmup、20 次 measured 和 1 次 profiler step。旧 E2E 还把 policy launch 重复相加。

N5 新口径每个 measured control-step：

- 1 次 H2D observation；
- 1 次阻塞式 D2H action；
- 2 次显式 NPU synchronize；
- warmup/profiler 单独计数，不混入 measured 总数。

Q1 Eager 单步均值：

| 阶段 | ms |
|---|---:|
| CPU official simulation/manager | 21,522.89 |
| H2D | 2.20 |
| D2H | 0.25 |
| policy API launch | 2.22 |
| device elapsed（launch 的子集） | 1.97 |
| Python residual | 0.09 |
| E2E wall clock | 21,527.83 |

结论：Q1 的瓶颈是官方 CPU simulation/manager，不是 NPU policy、拷贝或 host sync。T1 Eager 单步 CPU C++ simulation 约 `221.12 ms`，E2E 约 `227.88 ms`，policy/transfer 已不是主因。

完整证据：`evidence/throughput/summary.json`、`throughput.csv`、Q1 profiler trace（gzip）与各后端 `perf_report.json`。

## 3. NPU 算子批量实测

Batch=4096 均值：

| 算子 | Q1 fused FP32 | Q1 eager FP64 | T1 eager FP64 |
|---|---:|---:|---:|
| FK | 5.123 ms | 385.689 ms | 247.493 ms |
| RNEA | 19.826 ms | 4,043.695 ms | 2,516.617 ms |
| Mass | 551.989 ms | 22,776.591 ms | 11,629.455 ms |
| Jacobian | 14.123 ms | — | fused unsupported |
| Integration | 0.561 ms | — | 10.917 ms |
| GAE | 0.799 ms | — | 0.753 ms |
| ObsNormalizer | 0.101 ms | — | 0.101 ms |

全部 supported 路径在 64/256/1024/2304/4096 通过原精度门禁。T1 fused FK/RNEA/mass/Jacobian/integration 明确记录为 unsupported，没有把 eager FP64 伪装成 fused Triton。

## 4. 接触/约束阻塞（诚实收口）

实现了 teacher-forced same-state normal floor contact + joint-limit NPU projected-gradient 求解；CPU MuJoCo 仅用于权威 collision/efc 行提取与参考力/加速度，耗时单独披露。

20/100/500 冻结帧结果：

- Q1 full `qfrc_constraint` max-error：`10.98–38.35`；full `qacc`：`146.20–793.04`。
- T1 finite cases full `qfrc_constraint`：`55.10–157.61`；full `qacc`：`35.32–152.54`。
- T1 wheel-spin frame 500 出现 non-finite NPU 输出。
- Warp CPU/CUDA 与 native 的轨迹差异保持 diagnostic-only，不计入 NPU 误差。

因此 contact gate 为 **BLOCKED**。未声称 NPU collision detection、friction cone、MuJoCo Newton/efc_R  parity、完整 `mj_step` 或 closed-loop rollout。

## 5. 短程真实 PPO → ONNX → ATC OM

- 20 iterations，64 envs，8 steps/env，2 workers，2 C++ threads，native physics。
- 98 次真实 optimizer update，1,960 个 gradient tensor 有限性检查。
- Welford mean/var 与 checkpoint 一致；NPU reserved memory 在记录窗口稳定于 30 MiB。
- 最终 checkpoint 本地路径：`evidence/ppo/training_logs/2026-12-27_11-25-59/model_20.pt`。
- ONNX opset 17，输入 `[64,119]`，输出 `[64,22]`。
- ATC `must_keep_origin_dtype`，ACL returncode 0。
- OM vs ONNX max-abs `8.34e-7`，ONNX vs Torch max-abs `7.15e-7`，均通过原门禁。

## 6. 零退化

N3 Q1 D1–D6、6 组 ONNX/OM；N4 T1 D1–D6、5 个 OM batch 全部重跑通过。全量离线测试 `134 passed, 3 skipped, 2 warnings`。排除项仍是硬编码缺失 `/root/primebot_rl_mjlab` 的既有 `test_fp64_oracle_replay.py`，未修改该测试。

## 7. N6 建议

1. 为 contact solver 增加 MuJoCo `efc_R` 正则化、摩擦/等式行与 Newton/active-set 参考，先解决 same-state normal-force 和 qacc consistency，再考虑 closed-loop。
2. 将 T1 fused Triton kernel 的 NQ/NV/body 维度参数化，消除 eager FP64 与 fused FP32 之间的巨大性能差距。
3. Q1 继续优化官方 CPU manager/observation/reward 组装，或把 native C++ rollout 与官方语义逐项对齐；不要用 policy 微优化冒充 E2E 加速。
4. 只有在 policy 成为可测瓶颈后，再投入 in-process persistent ACL OM 或 TorchAir 调度优化。
