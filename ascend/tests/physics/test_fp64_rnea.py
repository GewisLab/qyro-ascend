import numpy as np
import pytest
import torch
from q1_ascend.envs.tracking_env import Q1TrackingEnv
from q1_ascend.physics.fp64_rnea import mass_matrix_fp64_npu, rnea_fp64_npu
from q1_ascend.physics.reference import mass_matrix_mujoco, rnea_mujoco
from q1_ascend.physics.topology import Q1Topology

pytestmark = pytest.mark.npu


@pytest.fixture(scope="module")
def reference():
    env = Q1TrackingEnv(nenv=1, seed=0, joint_noise=0, start_mode="start")
    try:
        yield env, Q1Topology.from_model(env.model, tuple(env.all_body_ids))
    finally:
        env.close()


def test_fp64_rnea_and_mass_match_mujoco(reference):
    env, topology = reference
    rng = np.random.default_rng(11)
    qpos = np.repeat(env.default_qpos[None], 2, axis=0)
    qpos[:, 3] = 1.0
    qpos[:, 7:] += rng.normal(scale=0.1, size=(2, 22))
    qvel = rng.normal(scale=0.1, size=(2, 28))
    qacc = rng.normal(scale=0.1, size=(2, 28))
    qp = torch.from_numpy(qpos).to("npu:0", dtype=torch.float64)
    qv = torch.from_numpy(qvel).to("npu:0", dtype=torch.float64)
    qa = torch.from_numpy(qacc).to("npu:0", dtype=torch.float64)
    actual = rnea_fp64_npu(qp, qv, qa[:, :, None], topology).cpu().numpy()[:, :, 0]
    np.testing.assert_allclose(actual, rnea_mujoco(env.model, qpos, qvel, qacc), atol=1e-5, rtol=1e-5)
    mass = mass_matrix_fp64_npu(qp, topology).cpu().numpy()
    np.testing.assert_allclose(mass, mass_matrix_mujoco(env.model, qpos), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(mass, mass.transpose(0, 2, 1), atol=1e-10, rtol=0)
