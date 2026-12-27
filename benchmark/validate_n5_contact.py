"""N5 SC-04: teacher-forced same-state normal floor contact + joint limits.

CPU MuJoCo is the authoritative collision/efc-row oracle. The selected contact
normal and active joint-limit rows, mass, and smooth RHS are transferred to NPU;
projected_gradient_contact_npu performs the stacked normal-only solve. Frozen
D3/D4 states are never advanced. Warp diagnostics are read-only comparisons.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import mujoco
import numpy as np
import torch

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

REPO = Path(__file__).resolve().parents[1]
Q1_PACK = REPO / "golden_packs/q1/c03c9c76358d2a75c425200f4cef80fd4f02e8a6"
T1_PACK = REPO / "golden_packs/t1/fcf05c563dc6fad857f4c6f15acc1864de0214fc"
T1_XML_SHA256 = "9428d55a868705afea1d8638a9c310ea71d14d167caef5bf14bc0db577c89267"
FRAMES = (20, 100, 500)
SCENE_XML = """<mujoco model="T1_V2_qloop_plane">
  <include file="{xml}" />
  <compiler meshdir="{meshdir}" />
  <option timestep="0.002" />
  <worldbody>
    <geom name="floor" size="0 0 0.05" type="plane" rgba="0.85 0.9 0.85 1" />
  </worldbody>
</mujoco>
"""


def metric(actual, expected, atol=1e-5, rtol=1e-2):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape:
        return {"pass": False, "reason": "shape_mismatch", "actual": list(actual.shape), "expected": list(expected.shape)}
    if actual.size == 0:
        return {"pass": True, "empty": True, "max_abs": 0.0, "rmse": 0.0}
    diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    tolerance = atol + rtol * np.abs(expected.astype(np.float64))
    failed = ~np.isfinite(diff) | (diff > tolerance)
    finite = bool(np.isfinite(diff).all())
    return {"pass": finite and not bool(failed.any()), "finite": finite,
            "max_abs": float(diff.max()) if finite else None,
            "rmse": float(np.sqrt(np.mean(diff**2))) if finite else None,
            "max_scaled_error": float((diff / tolerance).max()) if finite else None,
            "failed_elements": int(failed.sum()), "elements": int(actual.size), "atol": atol, "rtol": rtol}


def finite_float(value):
    value = float(value)
    return value if np.isfinite(value) else None



def load_specs(args):
    from q1_ascend.envs.q1_model import build_q1_model

    q1_xml = args.q1_xml or Path(os.environ.get(
        "Q1_XML", "/workspace/q1/repos/primebot_rl_mjlab/src/assets/robots/q1_v3/xml/q1_v3_mc_without_scene.xml"))
    q1 = build_q1_model(str(q1_xml))
    t1_xml = args.t1_xml
    if t1_xml is None:
        pinned = args.t1_urdf / "xml/T1-V2.xml"
        if hashlib.sha256(pinned.read_bytes()).hexdigest() != T1_XML_SHA256:
            raise ValueError("Pinned T1 XML SHA256 mismatch")
        scene = args.output / "t1_plane_scene.xml"
        # meshdir only relocates asset lookup because the scene lives in evidence/;
        # geometry, contacts, solver options and scene contents remain unchanged.
        scene.write_text(SCENE_XML.format(xml=pinned.resolve(), meshdir=pinned.parent.parent / "meshes"), encoding="utf-8")
        t1_xml = scene
    # The derived plane scene intentionally has a different hash from T1-V2.xml;
    # pinning is enforced on the included base XML above.
    t1 = mujoco.MjModel.from_xml_path(str(t1_xml))
    if (t1.nq, t1.nv, t1.nu, t1.nbody, t1.nsensordata) != (21, 20, 14, 18, 58):
        raise ValueError("Derived T1 plane scene dimension mismatch")
    return {
        "q1": {"model": q1, "xml": str(q1_xml), "pack": Q1_PACK, "scenarios": {
                   "d3_policy": Q1_PACK / "dynamics/q1_getUp/policy_native_mujoco_500.npz",
                   "d4_adversarial": Q1_PACK / "dynamics/q1_getUp_adversarial_ood/adversarial_native_mujoco_500.npz"},
               "warp_cpu": Q1_PACK / "dynamics/q1_getUp/policy_warp_cpu_500.npz",
               "warp_cuda": Q1_PACK / "dynamics/q1_getUp/policy_warp_cuda_500.npz"},
        "t1": {"model": t1, "xml": str(t1_xml), "pack": T1_PACK, "scenarios": {
                   "d3_pd_hold": T1_PACK / "dynamics/t1_quadruped_stand/pd_hold_native_mujoco_500.npz",
                   "d4_wheel_spin": T1_PACK / "dynamics/t1_wheel_drive/wheel_spin_native_mujoco_500.npz"},
               "warp_cpu": T1_PACK / "dynamics/t1_quadruped_stand/pd_hold_warp_cpu_500.npz",
               "warp_cuda": T1_PACK / "dynamics/t1_quadruped_stand/pd_hold_warp_cuda_500.npz"},
    }


def extract_oracle(model, qpos, qvel, ctrl):
    """One CPU mj_forward per frozen state; returns dense efc and authoritative terms."""
    data = mujoco.MjData(model)
    started = time.perf_counter()
    data.qpos[:] = qpos
    data.qvel[:] = qvel
    data.ctrl[:] = ctrl
    mujoco.mj_forward(model, data)
    elapsed = time.perf_counter() - started
    n = int(data.nefc)
    # Dense row-major Jacobian: MuJoCo stores efc_J sparse as (row, nv).
    # MuJoCo 3.7 may expose either sparse island storage or a dense row-major
    # (nefc,nv) buffer. Support both without assuming one model configuration.
    jac = np.zeros((n, model.nv), dtype=np.float64)
    nnz = np.asarray(data.efc_J_rownnz[:n], dtype=np.int64)
    rowadr = np.asarray(data.efc_J_rowadr[:n], dtype=np.int64)
    sparse_valid = bool(np.all((nnz >= 0) & (nnz <= model.nv) & (rowadr >= 0) & (rowadr + nnz <= len(data.efc_J))))
    if sparse_valid and np.any(nnz):
        for row in range(n):
            start, count = int(rowadr[row]), int(nnz[row])
            cols = np.asarray(data.efc_J_colind[start:start + count], dtype=np.int64)
            if np.any((cols < 0) | (cols >= model.nv)):
                raise ValueError("Invalid sparse efc_J column index")
            jac[row, cols] = np.asarray(data.efc_J[start:start + count], dtype=np.float64)
    else:
        jac = np.asarray(data.efc_J, dtype=np.float64).reshape(n, model.nv).copy()
    kinds = np.asarray([int(x) for x in data.efc_type[:n]])
    # mjtConstraint in MuJoCo 3.7: LIMIT_JOINT=3, CONTACT_PYRAMIDAL=6,
    # CONTACT_FRICTIONLESS=5, CONTACT_ELLIPTIC=7.
    limit_types = {int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT)}
    contact_types = {int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS),
                     int(mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL),
                     int(mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC)}
    dims = np.zeros(n, dtype=np.int64)
    for contact_id in range(int(data.ncon)):
        contact_rows = np.flatnonzero(np.isin(kinds, list(contact_types)) &
                                      (np.asarray(data.efc_id[:n], dtype=np.int64) == contact_id))
        width = int(data.contact.dim[contact_id])
        if len(contact_rows):
            dims[contact_rows[1:]] = width
            dims[contact_rows[0]] = 0
    selected = np.flatnonzero((np.isin(kinds, list(contact_types)) & (dims == 0)) | np.isin(kinds, list(limit_types)))
    selected_kinds = kinds[selected]
    mass = np.empty((model.nv, model.nv), dtype=np.float64)
    mujoco.mj_fullM(model, mass, data.qM)
    target_qacc = data.qacc.copy()
    qfrc_full = data.qfrc_constraint.copy()
    qacc_smooth = np.linalg.solve(mass, mass @ target_qacc - qfrc_full)
    result = {
        "qacc": target_qacc, "qacc_smooth": qacc_smooth, "qfrc_constraint": qfrc_full,
        "mass": mass, "rhs": mass @ qacc_smooth,
        "jacobian": jac, "aref": np.asarray(data.efc_aref[:n]).copy(),
        "efc_force": np.asarray(data.efc_force[:n]).copy(),
        "efc_R": np.asarray(data.efc_R[:n]).copy(), "efc_type": kinds,
        "efc_dim": dims, "selected": selected, "selected_kinds": selected_kinds,
        "ncon": int(data.ncon), "nefc": n, "contact_normal_rows": int(np.count_nonzero(np.isin(kinds, list(contact_types)) & (dims == 0))),
        "contact_friction_rows": int(np.count_nonzero(np.isin(kinds, list(contact_types)) & (dims > 0))),
        "limit_rows": int(np.count_nonzero(np.isin(kinds, list(limit_types)))),
        "solver_niter": np.asarray(data.solver_niter).copy(),
        "forward_s": elapsed,
    }
    result["full_residual"] = jac @ target_qacc - result["aref"]
    result["normal_jacobian"] = jac[selected]
    result["normal_aref"] = result["aref"][selected]
    result["normal_force"] = result["efc_force"][selected]
    result["normal_qfrc"] = jac[selected].T @ result["normal_force"]
    result["normal_qacc"] = np.linalg.solve(mass, result["rhs"] + result["normal_qfrc"])
    result["normal_residual"] = result["normal_jacobian"] @ target_qacc - result["normal_aref"]
    result["friction_qfrc"] = qfrc_full - result["normal_qfrc"]
    return result


def stacked_cases(specs, name, args):
    model = specs[name]["model"]
    rows = []
    for scenario, path in specs[name]["scenarios"].items():
        native = np.load(path, allow_pickle=False)
        for frame in FRAMES:
            index = frame - 1  # Frozen frame 20 is stored at zero-based row 19.
            qpos = native["qpos"].reshape(-1, model.nq)[index]
            qvel = native["qvel"].reshape(-1, model.nv)[index]
            ctrl = native["torques"][index] if name == "t1" else np.zeros(model.nu)
            # Saved Q1 qacc belongs to MuJoCo's pre-integration internal state,
            # whereas saved qvel is post-step. Do not combine them as simultaneous.
            # Both embodiments therefore use one same-state mj_forward as oracle;
            # Q1 control is explicitly zero and recorded acceleration is not forced.
            oracle = extract_oracle(model, qpos, qvel, ctrl)
            rows.append({"scenario": scenario, "frame": frame, "index": index, "qpos": qpos, "qvel": qvel,
                         "ctrl": ctrl, "oracle": oracle})
    return rows


def pad_stack(cases):
    width = max(c["oracle"]["jacobian"].shape[0] for c in cases)
    nv = cases[0]["oracle"]["mass"].shape[0]
    jac = np.zeros((len(cases), width, nv), dtype=np.float32)
    bias = np.zeros((len(cases), width), dtype=np.float32)
    mask = np.zeros((len(cases), width), dtype=bool)
    limit_type = int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT)
    for i, case in enumerate(cases):
        selected = case["oracle"]["selected"]
        # MuJoCo joint-limit force has the opposite row sign to normal contact
        # force. Flip limit rows so the nonnegative projected multiplier has one
        # consistent convention; physical limit force is negated after the solve.
        signs = np.where(case["oracle"]["selected_kinds"] == limit_type, -1.0, 1.0)
        bias[i, :len(selected)] = -signs * case["oracle"]["aref"][selected]
        jac[i, :len(selected)] = signs[:, None] * case["oracle"]["jacobian"][selected]
        mask[i, :len(selected)] = True
    return jac, bias, mask


def run_embodiment(name, specs, args, device):
    from q1_ascend.physics.constraint_solver import projected_gradient_contact_npu

    cases = stacked_cases(specs, name, args)
    jac, bias, mask = pad_stack(cases)
    mass = torch.from_numpy(np.stack([c["oracle"]["mass"] for c in cases])).to(device=device, dtype=torch.float32)
    rhs = torch.from_numpy(np.stack([c["oracle"]["rhs"] for c in cases])).to(device=device, dtype=torch.float32)
    jac_t, bias_t, mask_t = [torch.from_numpy(x).to(device) for x in (jac, bias, mask)]
    torch.npu.synchronize(device)
    solve_started = time.perf_counter()
    with torch.inference_mode():
        qacc, force, residual = projected_gradient_contact_npu(mass, jac_t, rhs, bias_t, mask_t, iterations=args.iterations)
        torch.npu.synchronize(device)
    solve_s = time.perf_counter() - solve_started
    qacc_np, force_np, residual_np = [x.cpu().numpy() for x in (qacc, force, residual)]
    del mass, rhs, jac_t, bias_t, mask_t, qacc, force, residual
    frames = []
    for i, case in enumerate(cases):
        oracle = case["oracle"]
        selected = oracle["selected"]
        count = len(selected)
        actual_qacc, actual_force = qacc_np[i], force_np[i, :count]
        actual_qfrc = jac[i, :count].astype(np.float64).T @ actual_force.astype(np.float64)
        limit_type = int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT)
        is_limit = oracle["selected_kinds"] == limit_type
        physical_force = np.where(is_limit, -actual_force, actual_force)
        # MuJoCo's complementarity residual has the opposite sign from the
        # projected solver's nonnegative Jqacc+bias convention for both row kinds.
        target_signed_residual = -oracle["normal_residual"]
        target_qfrc = oracle["qfrc_constraint"]
        target_qacc = oracle["qacc"]
        # Direct acceleration consistency with the reconstructed smooth RHS and NPU force.
        direct_qacc = np.linalg.solve(oracle["mass"], oracle["rhs"] + actual_qfrc)
        contact = np.flatnonzero(oracle["selected_kinds"] != int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT))
        limit = np.flatnonzero(oracle["selected_kinds"] == int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT))
        target_normal = oracle["normal_force"]
        metrics = {
            "qfrc_constraint_vs_full_mujoco": metric(actual_qfrc, target_qfrc),
            "qacc_vs_full_mujoco": metric(actual_qacc, target_qacc),
            "qacc_vs_normal_only_mujoco_rows": metric(actual_qacc, oracle["normal_qacc"]),
            "normal_qfrc_vs_normal_only_mujoco_rows": metric(actual_qfrc, oracle["normal_qfrc"]),
            "normal_force_vs_mujoco_efc_force": metric(physical_force, target_normal),
            "residual_vs_mujoco_efc_residual": metric(residual_np[i, :count], target_signed_residual),
            "npu_solver_residual_max_abs": finite_float(np.max(np.abs(residual_np[i, :count]))) if count else 0.0,
            "npu_force_min": finite_float(actual_force.min()) if count else 0.0,
            "npu_direct_qacc_consistency": metric(actual_qacc, direct_qacc),
        }
        metrics["npu_complementarity_max_abs"] = finite_float(np.max(np.abs(actual_force * residual_np[i, :count]))) if count else 0.0
        metrics["mujoco_complementarity_max_abs"] = finite_float(np.max(np.abs(target_normal * target_signed_residual))) if count else 0.0
        metrics["npu_contact_complementarity_max_abs"] = finite_float(np.max(np.abs(actual_force[contact] * residual_np[i, :count][contact]))) if len(contact) else 0.0
        metrics["npu_limit_residual_max_abs"] = finite_float(np.max(np.abs(residual_np[i, :count][limit]))) if len(limit) else 0.0
        metrics["friction_contribution_norm"] = float(np.linalg.norm(oracle["friction_qfrc"]))
        frames.append({
            "scenario": case["scenario"], "frame": case["frame"], "frozen_index": case["index"], "ncon": oracle["ncon"], "nefc": oracle["nefc"],
            "finite": bool(np.isfinite(actual_qacc).all() and np.isfinite(actual_qfrc).all() and np.isfinite(residual_np[i, :count]).all()),
            "contact_normal_rows": oracle["contact_normal_rows"], "contact_friction_rows": oracle["contact_friction_rows"],
            "limit_rows": oracle["limit_rows"], "selected_rows": count,
            "regularization_max_abs": float(np.max(np.abs(oracle["efc_R"][selected]))) if count else 0.0,
            "cpu_mj_forward_s": oracle["forward_s"], "metrics": metrics,
            "arrays": {key: value for key, value in {
                "qpos": case["qpos"], "qvel": case["qvel"], "qacc_npu": actual_qacc,
                "qacc_mujoco": target_qacc, "qacc_smooth": oracle["qacc_smooth"],
                "qfrc_constraint_npu": actual_qfrc, "qfrc_constraint_mujoco": target_qfrc,
                "qfrc_normal_mujoco": oracle["normal_qfrc"], "qfrc_friction_mujoco": oracle["friction_qfrc"],
                "selected_jacobian": oracle["normal_jacobian"], "solver_jacobian_signed": jac[i, :count],
                "force_npu": actual_force, "force_npu_physical": physical_force,
                "force_mujoco": oracle["normal_force"], "residual_npu": residual_np[i, :count],
                "residual_mujoco": target_signed_residual, "efc_R_selected": oracle["efc_R"][selected],
                "selected_kinds": oracle["selected_kinds"],
            }.items()},
        })
    gate = all(f["metrics"]["qfrc_constraint_vs_full_mujoco"]["pass"] and
               f["metrics"]["qacc_vs_full_mujoco"]["pass"] and
               f["metrics"]["normal_force_vs_mujoco_efc_force"]["pass"] and
               f["metrics"]["residual_vs_mujoco_efc_residual"]["pass"] and
               f["metrics"]["npu_contact_complementarity_max_abs"] is not None and
               f["metrics"]["npu_contact_complementarity_max_abs"] <= 1e-5 and
               f["metrics"]["npu_limit_residual_max_abs"] is not None and
               f["metrics"]["npu_limit_residual_max_abs"] <= 1e-3 for f in frames)
    diagnostics = {}
    for backend in ("warp_cpu", "warp_cuda"):
        path = specs[name][backend]
        if not path.is_file():
            diagnostics[backend] = {"status": "UNSUPPORTED", "reason": "Frozen backend file missing"}
            continue
        archive = np.load(path, allow_pickle=False)
        diagnostics[f"{backend}_vs_native"] = {
            key: metric(archive[key].reshape(-1, archive[key].shape[-1])[[f - 1 for f in FRAMES]],
                        np.load(next(iter(specs[name]["scenarios"].values())), allow_pickle=False)[key].reshape(-1, archive[key].shape[-1])[[f - 1 for f in FRAMES]])
            for key in ("qpos", "qvel")
        }
    def finite_error_range(key):
        values = [f["metrics"][key]["max_abs"] for f in frames if f["metrics"][key]["max_abs"] is not None]
        return [min(values), max(values)] if values else None

    return {
        "status": "PASS" if gate and all(f["finite"] for f in frames) else "BLOCKED", "frames": frames,
        "failure_summary": {
            "nonfinite_frames": [f"{f['scenario']}/frame_{f['frame']}" for f in frames if not f["finite"]],
            "full_qfrc_max_abs_range": finite_error_range("qfrc_constraint_vs_full_mujoco"),
            "full_qacc_max_abs_range": finite_error_range("qacc_vs_full_mujoco"),
        },
        "solver": {"function": "projected_gradient_contact_npu", "iterations": args.iterations,
                   "dtype": "float32", "rows": "MuJoCo-selected normal contact rows then active joint-limit rows",
                   "limit_row_sign": "flipped so nonnegative multipliers share the normal-contact convention",
                   "regularization_in_solver": False, "friction_rows_in_solver": False,
                   "npu_wall_s_including_sync": solve_s,
                   "npu_peak_memory_mib": float(torch.npu.max_memory_allocated(device) / 1024**2)},
        "diagnostic_only": diagnostics,
        "cpu_time_disclosure": {"mj_forward_calls": len(frames),
                                "total_s": float(sum(f["cpu_mj_forward_s"] for f in frames)),
                                "scope": "CPU collision/constraint row extraction and reference solves only; no CPU/NPU rollout."},
        "teacher_forcing": "Frozen native D3/D4 qpos/qvel at stored rows 19/99/499; Q1 uses zero ctrl because recorded qacc and saved post-step qvel are not simultaneous; T1 uses the frozen scenario torque. One CPU mj_forward supplies each same-state oracle.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--q1-xml", type=Path)
    parser.add_argument("--t1-xml", type=Path)
    parser.add_argument("--t1-urdf", type=Path, default=Path("/root/qyro-t1-urdf"))
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--iterations", type=int, default=512)
    parser.add_argument("--embodiments", nargs="+", choices=("q1", "t1"), default=["q1", "t1"])
    args = parser.parse_args()
    if not torch.npu.is_available() or torch.npu.get_device_name(0) not in {"Ascend910_9382", "Ascend910B"}:
        raise RuntimeError("Certified Ascend 910B NPU is required; no fallback")
    args.output.mkdir(parents=True, exist_ok=True)
    specs = load_specs(args)
    report = {
        "schema": "n5-contact-v1", "generated_at_utc": datetime.now(UTC).isoformat(),
        "device": args.device, "device_name": torch.npu.get_device_name(0), "status": "RUNNING",
        "frames": list(FRAMES), "frame_indexing": "Frozen capture frame 20/100/500 corresponds to zero-based NPZ row 19/99/499.",
        "scene_provenance": {
            "q1_xml": specs["q1"]["xml"], "t1_scene_xml": specs["t1"]["xml"],
            "t1_base_xml_sha256": T1_XML_SHA256,
            "t1_scene_derivation": "Same plane size, rgba, timestep and pinned T1-V2 include as capture_t1_golden_pack_6d.prepare_t1_scene_xml; compiler meshdir only relocates asset lookup to the evidence directory.",
        },
        "non_claims": [
            "No NPU collision detection, broadphase/narrowphase, friction cone, friction-loss, equality, or full mj_step is claimed.",
            "MuJoCo CPU is authoritative for collision/efc extraction and same-state reference forces/acceleration.",
            "Warp CPU/CUDA trajectories are diagnostic-only and cannot change the NPU parity verdict.",
            "This is teacher-forced same-state validation, not a closed-loop or full rollout.",
            "The projected-gradient solver does not implement MuJoCo efc_R regularization or its Newton solver.",
        ],
        "embodiments": {},
    }
    array_results = {}
    for name in args.embodiments:
        try:
            result = run_embodiment(name, specs, args, args.device)
        except (RuntimeError, ValueError, OSError) as exc:
            result = {"status": "BLOCKED", "error": f"{type(exc).__name__}: {exc}", "frames": []}
        report["embodiments"][name] = result
        array_results[name] = result
        # Full arrays (including NaN diagnostics) live in same_state_arrays.npz;
        # summary.json remains strict JSON and contains only scalar metrics.
        report["embodiments"][name] = {**result, "frames": [
            {key: value for key, value in frame.items() if key != "arrays"}
            for frame in result.get("frames", [])
        ]}
        print(f"{name}: {result['status']}", flush=True)
    report["status"] = "PASS" if all(r["status"] == "PASS" for r in report["embodiments"].values()) else "BLOCKED"
    if report["status"] == "BLOCKED":
        report["blocked_reason"] = "At least one full qfrc_constraint/qacc or selected-row parity/complementarity gate failed; see per-frame metrics."
    def json_default(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Not JSON serializable: {type(value)}")

    report["q1"] = report["embodiments"].get("q1", {"status": "NOT_RUN"})
    report["t1"] = report["embodiments"].get("t1", {"status": "NOT_RUN"})
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=json_default, allow_nan=False) + "\n")
    np.savez_compressed(args.output / "same_state_arrays.npz", **{
        f"{name}_{frame_data['scenario']}_f{frame}_{key}": value
        for name, result in array_results.items()
        for frame_data in result.get("frames", [])
        for key, value in frame_data["arrays"].items()
        for frame in [frame_data["frame"]]
    })
    print(json.dumps({"status": report["status"], "device": report["device_name"],
                      "embodiments": {k: v["status"] for k, v in report["embodiments"].items()},
                      "output": str(args.output / "summary.json")}, indent=2))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
