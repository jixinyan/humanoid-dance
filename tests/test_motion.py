import numpy as np
import pytest

from humanoid_dance import rotations as rot
from humanoid_dance.motion import Motion, from_retargeter_csv
from humanoid_dance.reference import Kinematics, balance, ground, outside, planted_feet, pressure_in_depth
from humanoid_dance.robots import ROBOTS, ROOT


def first_clip(robot):
    return Motion.load(ROOT / "motions" / robot / "01.npz")


def test_rotation_helpers_agree():
    rng = np.random.default_rng(0)
    a, b = (q / np.linalg.norm(q, axis=1, keepdims=True) for q in rng.normal(size=(2, 50, 4)))
    v = rng.normal(size=(50, 3))
    product = rot.to_matrix(a) @ rot.to_matrix(b)
    np.testing.assert_allclose(rot.to_matrix(rot.multiply(a, b)), product, atol=1e-12)
    np.testing.assert_allclose(rot.rotate(a, v), np.einsum("nij,nj->ni", rot.to_matrix(a), v), atol=1e-12)
    np.testing.assert_allclose(rot.rotate(rot.conjugate(a), rot.rotate(a, v)), v, atol=1e-12)


def test_csv_is_resampled_to_the_control_rate(tmp_path):
    t = np.arange(31) / 30
    table = np.column_stack([np.arange(31), 100 * t, 0 * t, 90 + 0 * t, 0 * t, 0 * t, 90 * t, np.degrees(np.sin(t))])
    path = tmp_path / "robot.csv"
    np.savetxt(path, table, delimiter=",", header="frame,x,y,z,rx,ry,rz,knee_dof", comments="")
    motion = from_retargeter_csv(path, fps_in=30)
    assert motion.joint_names == ["knee"] and len(motion) == 51
    np.testing.assert_allclose(motion.root_lin_vel_w[:, 0], 1.0, atol=1e-9)  # 1 m in 1 s
    np.testing.assert_allclose(motion.root_ang_vel_w[:, 2], np.pi / 2, atol=1e-6)
    np.testing.assert_allclose(motion.joint_pos[:, 0], np.sin(np.arange(51) / 50), atol=1e-3)


@pytest.mark.parametrize("robot", ROBOTS)
def test_motion_and_model_have_the_same_joints(robot):
    assert set(first_clip(robot).joint_names) == set(Kinematics(robot).joint_names)


def test_ground_puts_the_feet_on_the_floor():
    kin, motion = Kinematics("unitree_h2"), first_clip("unitree_h2")
    raised = motion.with_poses(root_pos=motion.root_pos_w + [0, 0, 0.3])
    grounded, _ = ground(kin, raised)
    assert np.abs(kin.lowest_point(grounded)).max() < 0.02


def test_balance_undoes_a_lean_nobody_could_hold():
    kin, motion = Kinematics("unitree_h2"), first_clip("unitree_h2")
    half = motion.with_poses(motion.root_pos_w[:100], motion.root_quat_w[:100], motion.joint_pos[:100])
    lean = rot.multiply(np.array([np.cos(0.15), np.sin(0.15), 0, 0]), np.array([1.0, 0, 0, 0]))  # 17 degrees
    leaning = half.with_poses(
        root_pos=rot.rotate(lean, half.root_pos_w),
        root_quat=rot.multiply(np.broadcast_to(lean, (100, 4)), half.root_quat_w),
    )

    def error(m):
        com, soles, _ = kin.scan(m)
        return outside(*pressure_in_depth(com, soles, planted_feet(soles, m.fps), m.fps)).mean()

    balanced, _ = balance(kin, leaning)
    assert error(leaning) > 0.10
    assert error(balanced) < 0.03
