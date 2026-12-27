# Frozen GoldenPacks（极简 GPU · 多维度冻结黄金包）

> **原则**：每个锁定的 `(embodiment, upstream_sha)` 只需在 GPU 上一次性采集 ~5–15 分钟的多维度确定性黄金包，**严禁为了精度对齐反复跑 30,000 iter GPU 全量训练**。

## 目录规范

```text
golden_packs/
└── <embodiment>/
    └── <upstream_sha>/
        ├── manifest.json          # 必须列出 generated_via / dimensions (D1~D6) / motions (>=3) / artifacts (SHA256)
        └── *.npz                  # 由 .gitattributes 自动走 Git LFS
```

## 6 个正交验证维度（防单场景过拟合）

- `D1_op_isolated`：reset + 108+ 非 reset 采样态 + 极端输入（非连续 stride、`N=0`、动态 batch `1/2/63/64/129`）
- `D2_short_update`：固定初始 checkpoint + 固定 rollout，3–5 步确定性 PPO/训练更新（替代全量训练）
- `D3_physics_multi_regime`：20/100/500 步，`zero_action`/`script_sine`/`policy_nominal`/`adversarial_perturbation`
- `D4_cross_motion_ood`：`>=3` 条不同动作/场景
- `D5_export_and_sim2sim`：Torch CPU vs NPU vs ONNX 动态 batch
- `D6_invariants_and_faults`：质量矩阵 SPD、四元数单位范数、`silent_fallback=false` 故障注入、`frozen_steps == 0`

详见 `GewisLab/qyro-ascend-loop/skills/qloop/playbooks/minimal-gpu-golden-oracle.md`。
