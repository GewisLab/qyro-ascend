# Q-Loop Stage Report — `QLOOP-20261227-051654-q1-rl_tracking-expanded-offline-n3`

- **Generated At (UTC+8)**: `2026-12-27T13:51:51+08:00`
- **Title**: Expanded Q1 offline GoldenPack alignment on Ascend 910B
- **Target Repo / Embodiment / Workload**: `qyro_rl_mjlab` / `q1` / `rl_tracking`
- **Invasiveness Tier**: `Tier-2`
- **Parent Run**: `QLOOP-20261227-120709-q1-rl_tracking-offline-6d-goldenpack-alignm`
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

- **Red-Team Gate #2**: verdict=`PASS`, attacks=6
- **Preserved Non-Claims**:
  - Does not claim full NPU contact/constraint physics unless explicitly verified by G4.
  - Does not claim unverified SoC certification (910C/950 remain uncertified until tested).
  - Does not claim end-to-end training speedup from kernel micro-benchmarks alone.
  - D5 uses Torch NPU and ORT CPUExecutionProvider only; no ONNX NPU provider is claimed.
  - Missing official ONNX files and ACL inference failures remain explicit blockers.

## 2. 遗留缺口与阻塞归因（Open Gaps & Blockers）

- BLOCKED: D1/D2/D3/D4/D6 pass, but D5 is blocked by two missing official ONNX files; B02 ACL inference returns -11 for every available model; G4 also times out the 300-second wrapper on standalone L4. Standalone B03/L4 passes with RTX 5090 comparison.
- Gate `g4` is `FAIL`: Parity command failed (rc=1): /workspace/q1/venv/bin/python benchmark/replay_golden_pack_npu.py --output .qloop/runs/QLOOP-20261227-051654-q1-rl_tracking-expanded-offline-n3/evidence/golden_alignment; Parity command failed (rc=2): /workspace/q1/venv/bin/python benchmark/validate_onnx_npu.py --output .qloop/runs/QLOOP-20261227-051654-q1-rl_tracking-expanded-offline-n3/evidence/onnx_npu; Failed executing parity command: /workspace/q1/venv/bin/python benchmark/profile_npu_l4.py --output .qloop/runs/QLOOP-20261227-051654-q1-rl_tracking-expanded-offline-n3/evidence/l4 (Command '['/workspace/q1/venv/bin/python', 'benchmark/profile_npu_l4.py', '--output', '.qloop/runs/QLOOP-20261227-051654-q1-rl_tracking-expanded-offline-n3/evidence/l4']' timed out after 300 seconds)

## 3. 下一轮 Loop 建议方案（Next Loop Proposal）

- **Recommended Title**: Supply missing official Q1 ONNX files and repair ACL OM execution
- **Goal**: Publish q1_getUp_v4.0 and q1_lie_v1.1 ONNX artifacts with manifest hashes, resolve CANN ACL execute SIGSEGV, and shorten L4 gate runtime without weakening evidence.
- **GPU Oracle Needed?**: `No (reuse cached GoldenPack)`
- **Init Command**:

```bash
qloop init --repo . --target-repo qyro_rl_mjlab --embodiment q1 --workload rl_tracking --tier 2 --parent-run QLOOP-20261227-051654-q1-rl_tracking-expanded-offline-n3 --title "Supply missing official Q1 ONNX files and repair ACL OM execution"
```

### Exit Criteria
- All required gates (`g1`–`g6`) signed and verified; zero un-addressed red-team counterexamples.
- Run `qloop stage-report` again at the end of the next stage.
