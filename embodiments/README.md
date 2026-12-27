# Embodiments（启元多本体插件层）

每新增一台启元机器人（T1 或未来新机型），只需在此目录新增 1 个 `<robot>.py` 定义 `RobotSpec` 并在 `registry.py` 注册，**不需要复制整个仓库**，底层昇腾运行时、PPO、HCCL、Triton GAE、多维度黄金对账引擎与 Q-Loop 门禁全部复用。

| ID | 机型 | 维度锁定 | 说明 |
|---|---|---|---|
| `q1` | Qyro Q1 (探索版) | 已锁定 (`22 DoF / 119 obs / 22 act`) | 向后兼容现有 `ascend/src/q1_ascend` |
| `t1` | Qyro T1 (轮足人形↔四足) | 待解析 V3.0 URDF 后锁定 (`None`) | 显式禁止误用 Q1 的 22-DoF / 119-obs |
