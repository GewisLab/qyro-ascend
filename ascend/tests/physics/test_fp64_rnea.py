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


def test_t1_fp64_rnea_mass_and_fk_match_mujoco():
    from pathlib import Path

    import mujoco
    from q1_ascend.physics.fp64_rnea import fk_fp64_npu
    from q1_ascend.physics.reference import batched_fk_mujoco

    xml = Path("/root/qyro-t1-urdf/xml/T1-V2.xml")
    if not xml.exists():
        pytest.skip("pinned T1 checkout is not present")
    model = mujoco.MjModel.from_xml_path(str(xml))
    assert (model.nq, model.nv, model.nu, model.nbody, model.nsensor) == (21, 20, 14, 18, 47)
    assert model.nsensordata == 58
    topology = Q1Topology.from_model(model)
    assert topology.num_bodies == 17
    rng = np.random.default_rng(21)
    qpos = np.repeat(model.qpos0[None], 2, axis=0)
    qpos[:, :3] += rng.normal(scale=0.05, size=(2, 3))
    qpos[:, 3:7] += rng.normal(scale=0.02, size=(2, 4))
    qpos[:, 7:] += rng.normal(scale=0.1, size=(2, 14))
    qvel = rng.normal(scale=0.1, size=(2, model.nv))
    qacc = rng.normal(scale=0.1, size=(2, model.nv))
    qp = torch.from_numpy(qpos).to("npu:0", dtype=torch.float64)
    qv = torch.from_numpy(qvel).to("npu:0", dtype=torch.float64)
    qa = torch.from_numpy(qacc).to("npu:0", dtype=torch.float64)
    actual = rnea_fp64_npu(qp, qv, qa[:, :, None], topology).cpu().numpy()[:, :, 0]
    np.testing.assert_allclose(actual, rnea_mujoco(model, qpos, qvel, qacc), atol=2e-5, rtol=2e-5)
    mass = mass_matrix_fp64_npu(qp, topology).cpu().numpy()
    np.testing.assert_allclose(mass, mass_matrix_mujoco(model, qpos), atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(mass, mass.transpose(0, 2, 1), atol=1e-10, rtol=0)
    fk = fk_fp64_npu(qp, topology).cpu().numpy()
    expected_fk = batched_fk_mujoco(model, topology.body_ids, qpos)
    np.testing.assert_allclose(fk[..., :3], expected_fk[..., :3], atol=2e-6, rtol=2e-5)
    flip = np.sum(fk[..., 3:] * expected_fk[..., 3:], axis=-1, keepdims=True) < 0
    np.testing.assert_allclose(np.where(flip, -fk[..., 3:], fk[..., 3:]), expected_fk[..., 3:], atol=2e-6, rtol=2e-5)
