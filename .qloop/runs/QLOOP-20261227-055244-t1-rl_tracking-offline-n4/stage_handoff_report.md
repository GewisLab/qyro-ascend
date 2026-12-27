# Q-Loop Stage Report — `QLOOP-20261227-055244-t1-rl_tracking-offline-n4`

- **Generated At (UTC+8)**: `2026-12-27T14:14:22+08:00`
- **Title**: T1 14-DoF offline GoldenPack adaptation on Ascend 910B
- **Target Repo / Embodiment / Workload**: `qyro_rl_mjlab` / `t1` / `rl_tracking`
- **Invasiveness Tier**: `Tier-2`
- **Parent Run**: `QLOOP-20261227-051654-q1-rl_tracking-expanded-offline-n3`
- **Current State**: `BLOCKED` (rollbacks: `0`)
- **Frozen GoldenPack Cache**: `HIT` (`golden_packs/t1/fcf05c563dc6fad857f4c6f15acc1864de0214fc`)

## 1. 上一轮 Loop 完成摘要（What Was Done & Verified）

| Gate | Status | Trust Level | Signature |
|---|---|---|---|
| `g1` | `PASS` | `local_self_reported` | `valid` |
| `g2` | `PASS` | `local_self_reported` | `valid` |
| `g3` | `PASS` | `local_self_reported` | `valid` |
| `g4` | `FAIL` | `local_self_reported` | `valid` |
| `g5` | `PASS` | `local_self_reported` | `valid` |
| `g6` | `PASS` | `local_self_reported` | `valid` |

- **Red-Team Gate #2**: verdict=`PASS`, attacks=6
- **Preserved Non-Claims**:
  - T1 obs_dim remains None in embodiments/t1.py; 58 is inferred only from the GoldenPack checkpoint.
  - Does not claim full NPU T1 contact/constraint physics without the pinned XML and verified adapter.
  - Does not claim unverified SoC certification or end-to-end training speedup.
  - No ONNX NPU provider or T1 NPU S08 throughput is claimed.
  - Missing T1-V2 XML and ACL inference failures remain explicit blockers.

## 2. 遗留缺口与阻塞归因（Open Gaps & Blockers）

- BLOCKED: T1 D1 policy, D2, D5 and D6 pass on NPU, but pinned T1-V2 XML is unavailable so D1 reset/D3/D4 physics and NPU S08 remain BLOCKED. T1 ATC conversion succeeds for all batches while ACL inference returns -11. obs_dim=None remains locked.
- Gate `g4` is `FAIL`: Parity command failed (rc=1): /workspace/q1/venv/bin/python benchmark/replay_t1_golden_pack_npu.py --output .qloop/runs/QLOOP-20261227-055244-t1-rl_tracking-offline-n4/evidence/golden_alignment; Parity command failed (rc=2): /workspace/q1/venv/bin/python benchmark/validate_t1_onnx_npu.py --output .qloop/runs/QLOOP-20261227-055244-t1-rl_tracking-offline-n4/evidence/onnx_npu

## 3. 下一轮 Loop 建议方案（Next Loop Proposal）

- **Recommended Title**: Supply pinned T1-V2 XML and repair ACL OM execution
- **Goal**: Publish the pinned Qyro T1-V2 XML/scene hash, implement and verify dimension-generic T1 NPU physics operators, resolve CANN ACL execute SIGSEGV, and measure T1 NPU S08 without unlocking obs_dim.
- **GPU Oracle Needed?**: `No (reuse cached GoldenPack)`
- **Init Command**:

```bash
qloop init --repo . --target-repo qyro_rl_mjlab --embodiment t1 --workload rl_tracking --tier 2 --parent-run QLOOP-20261227-055244-t1-rl_tracking-offline-n4 --title "Supply pinned T1-V2 XML and repair ACL OM execution"
```

### Exit Criteria
- All required gates (`g1`–`g6`) signed and verified; zero un-addressed red-team counterexamples.
- Run `qloop stage-report` again at the end of the next stage.
