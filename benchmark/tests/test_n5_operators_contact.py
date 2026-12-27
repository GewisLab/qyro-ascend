"""Focused CPU tests for N5 benchmark bookkeeping (no accelerator required)."""

from __future__ import annotations

import mujoco
import numpy as np
import torch

from benchmark.benchmark_n5_operators import integration_torch, metric, unsupported
from benchmark.validate_n5_contact import FRAMES, pad_stack


def test_metric_enforces_contract_and_rejects_nonfinite():
    assert metric(np.zeros(3), np.zeros(3))["pass"]
    assert not metric(np.array([0.0, 2.0]), np.array([0.0, 1.0]), atol=1e-5, rtol=0.0)["pass"]
    assert not metric(np.array([np.nan]), np.zeros(1))["pass"]
    assert not metric(np.zeros(2), np.zeros(3))["pass"]


def test_unsupported_has_no_fabricated_measurement():
    row = unsupported("Q1 hardcoded")
    assert row["status"] == "UNSUPPORTED"
    assert row["pass"] is None
    assert "timing" not in row and "precision" not in row


def test_generic_integration_matches_zero_motion_and_hinge_update():
    qpos = torch.zeros(2, 9, dtype=torch.float64)
    qpos[:, 3] = 1.0
    qvel = torch.zeros(2, 8, dtype=torch.float64)
    qvel[:, 6] = 0.5
    actual = integration_torch(qpos, qvel, 0.002)
    assert torch.allclose(actual[:, 7:], qpos[:, 7:] + qvel[:, 6:] * 0.002)
    assert torch.allclose(torch.linalg.vector_norm(actual[:, 3:7], dim=-1), torch.ones(2, dtype=torch.float64))


def test_generic_integration_matches_numpy_reference_with_angular_motion():
    from q1_ascend.physics.reference import explicit_integrate_positions_cpu

    rng = np.random.default_rng(7)
    qpos = rng.normal(size=(3, 9))
    qpos[:, 3:7] /= np.linalg.norm(qpos[:, 3:7], axis=-1, keepdims=True)
    qvel = rng.normal(size=(3, 8))
    actual = integration_torch(torch.from_numpy(qpos), torch.from_numpy(qvel), 0.002)
    expected = explicit_integrate_positions_cpu(qpos, qvel, 0.002)
    np.testing.assert_allclose(actual.numpy(), expected, atol=1e-7, rtol=1e-6)


def test_pad_stack_preserves_masks_bias_and_row_order():
    def case(rows, aref):
        return {"oracle": {"jacobian": np.asarray(rows, dtype=np.float64),
                           "aref": np.asarray(aref, dtype=np.float64),
                           "mass": np.eye(2),
                           "selected": np.arange(len(rows)),
                           "selected_kinds": np.full(len(rows), int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS))}}

    cases = [case([[1, 0], [0, 1]], [0.5, -0.25]),
             case([[0, 2]], [1.5])]
    jac, bias, mask = pad_stack(cases)
    assert jac.shape == (2, 2, 2) and jac.dtype == np.float32
    np.testing.assert_allclose(bias, [[-0.5, 0.25], [-1.5, 0.0]])
    np.testing.assert_array_equal(mask, [[True, True], [True, False]])
    np.testing.assert_allclose(jac[0], [[1, 0], [0, 1]])
    assert FRAMES == (20, 100, 500)


def test_pad_stack_flips_joint_limit_rows_only():
    limit = int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT)
    contact = int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)
    oracle = {"jacobian": np.array([[0.0, -1.0], [1.0, 0.0]]),
              "aref": np.array([2.0, 3.0]), "mass": np.eye(2),
              "selected": np.array([0, 1]), "selected_kinds": np.array([limit, contact])}
    jac, bias, mask = pad_stack([{"oracle": oracle}])
    np.testing.assert_allclose(jac[0], [[0.0, 1.0], [1.0, 0.0]])
    np.testing.assert_allclose(bias[0], [2.0, -3.0])
    assert mask.all()
