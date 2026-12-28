"""These tests need the trained policies (python scripts/download_policies.py)."""

import numpy as np
import pytest

from humanoid_dance.motion import Motion
from humanoid_dance.play import clip_path
from humanoid_dance.policy import Policy
from humanoid_dance.robots import ROBOTS, ROOT
from humanoid_dance.sim import Dancer, build_world, simulate

pytestmark = pytest.mark.skipif(not (ROOT / "policies/unitree_h2.npz").exists(), reason="policies not downloaded")


def policy(robot):
    return Policy(ROOT / "policies" / f"{robot}.npz", ROOT / "robots" / robot / "controller.json")


def dance(robot, **options):
    dancer = Dancer(robot, policy(robot), Motion.load(clip_path(robot)))
    model, data = build_world([dancer])
    return simulate(model, data, [dancer], (dancer.motion_length - 1) / dancer.fps, **options)[0].summary()


@pytest.mark.parametrize("robot", ROBOTS)
def test_policy_matches_the_training_simulator(robot):
    """States, goals and actions recorded in SuperMimic's own simulator."""
    recorded = np.load(ROOT / "tests/data" / f"{robot}.npz")
    actor = policy(robot)
    for state, goal, action in zip(recorded["state"], recorded["goal"], recorded["action"]):
        np.testing.assert_allclose(actor(state, goal), action, atol=1e-4)


@pytest.mark.parametrize("robot", ROBOTS)
def test_robot_finishes_the_dance(robot):
    result = dance(robot)
    assert result["fell_at"] is None
    assert result["error_cm"] < 4


def test_without_the_policy_the_robot_falls():
    assert dance("unitree_h2", use_policy=False, stop_on_fall=True)["fell_at"] is not None


def test_five_robots_share_one_world():
    dancers = [Dancer(r, policy(r), Motion.load(clip_path(r)), (1.3 * i, 0)) for i, r in enumerate(ROBOTS)]
    model, data = build_world(dancers)
    assert all(t.fell_at is None for t in simulate(model, data, dancers, 1.0))
