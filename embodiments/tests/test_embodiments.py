from __future__ import annotations

import pytest

from embodiments.registry import get_embodiment, list_embodiments


def test_q1_and_t1_registered() -> None:
    ids = {e.id for e in list_embodiments()}
    assert {"q1", "t1"}.issubset(ids)

    q1 = get_embodiment("q1")
    assert q1.is_dimension_locked
    assert (q1.dof, q1.obs_dim, q1.action_dim) == (22, 119, 22)

    t1 = get_embodiment("t1")
    assert not t1.is_dimension_locked  # Never reuse Q1 dimensions silently
    assert t1.mode_transition_contract_required is True
    assert "wheel_legged_humanoid" in t1.form_factors

    with pytest.raises(KeyError):
        get_embodiment("nonexistent_bot")
