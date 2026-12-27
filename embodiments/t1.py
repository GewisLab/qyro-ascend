"""Qyro T1 embodiment specification (wheel-legged humanoid / quadruped transformable).

Dimensions stay explicitly None until pinned T1 V3.0 URDF/MJCF is parsed, so Q1's
22-DoF / 119-obs contract is NEVER silently reused for T1.
"""

from __future__ import annotations

from .base import RobotSpec

T1_SPEC = RobotSpec(
    id="t1",
    name="Qyro T1 (Wheel-Legged Humanoid / Quadruped Transformable)",
    # Verified from QyroTech/qyro-t1-urdf @ fcf05c56 (xml/T1-V2.xml: 12 leg joints + 2 wheel joints = 14 DoF, 17 links).
    # obs_dim stays explicitly None until official T1 RL task repo/policy is published (keeps is_dimension_locked=False).
    dof=14,
    num_links=17,
    obs_dim=None,
    action_dim=14,
    physics_dt_s=0.002,
    decimation=10,
    form_factors=("wheel_legged_humanoid", "quadruped"),
    urdf_repo="QyroTech/qyro-t1-urdf",
    sdk_repo="QyroTech/qyro-t1-sdk",
    asset_env_vars=("T1_XML", "T1_MOTION"),
    mode_transition_contract_required=True,
    known_drift_watch=(
        "Pin T1-V2 XML SHA fcf05c56 (14-DoF: 12 leg +-32 Nm, 2 rear wheel +-16 Nm; RL_HIP_PITCH/KNEE asymmetric limits).",
    ),
)
