"""Every clip of every robot, in the nominal world and with the floor, the robot or the control timing changed.

Training randomises foot friction (0.3 to 1.2); it never changes the mass, the motor gains or the delay.

python -m humanoid_dance.evaluate                 # nominal conditions
python -m humanoid_dance.evaluate --robustness    # plus friction, mass, motor gain and delay changes
"""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np

from .motion import Motion
from .play import load_policy
from .robots import ROBOTS, ROOT
from .sim import Dancer, build_world, simulate

NOMINAL = {"nominal": {}}
CHANGES = {
    "floor friction halved": {"friction": 0.5},
    "robot 10% heavier": {"mass": 1.1},
    "robot 10% lighter": {"mass": 0.9},
    "motor gains 15% lower": {"gain": 0.85},
    "10 ms control delay": {"delay": 0.010},
    "20 ms control delay": {"delay": 0.020},
}


def change_world(model, data, friction=1.0, mass=1.0, gain=1.0):
    model.geom_friction[:, 0] *= friction
    model.body_mass[:] *= mass
    model.body_inertia[:] *= mass
    model.actuator_gainprm[:, 0] *= gain
    model.actuator_biasprm[:, 1:3] *= gain
    mujoco.mj_setConst(model, data)


class Delay:
    """Motors receive every command `seconds` late."""

    def __init__(self, seconds):
        self.seconds, self.sent, self.applied = seconds, deque(), None

    def __call__(self, model, data, now):
        if self.applied is None:
            self.applied = self.latest = data.ctrl.copy()
        if not np.array_equal(data.ctrl, self.applied):  # the policy has just written new targets
            self.sent.append((now + self.seconds, data.ctrl.copy()))
        while self.sent and self.sent[0][0] <= now + 1e-9:
            self.applied = self.sent.popleft()[1]
        data.ctrl[:] = self.applied


def run(robot, clip, condition):
    condition = dict(condition)
    dancer = Dancer(robot, load_policy(robot), Motion.load(clip))
    model, data = build_world([dancer])
    delay = condition.pop("delay", None)
    change_world(model, data, **condition)
    seconds = (dancer.motion_length - 1) / dancer.fps
    disturb = Delay(delay) if delay else None
    return simulate(model, data, [dancer], seconds, disturb=disturb, stop_on_fall=True)[0].summary()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--robustness", action="store_true")
    p.add_argument("--robots", nargs="+", default=list(ROBOTS), choices=list(ROBOTS))
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()

    clips = [(r, c) for r in args.robots for c in sorted((ROOT / "motions" / r).glob("*.npz"))]
    conditions = NOMINAL | (CHANGES if args.robustness else {})
    with ProcessPoolExecutor(args.jobs) as pool:
        jobs = {(n, r, c): pool.submit(run, r, c, v) for n, v in conditions.items() for r, c in clips}
        results = {k: j.result() for k, j in jobs.items()}

    up = lambda rows: f"{sum(r['fell_at'] is None for r in rows)}/{len(rows)}"
    mean = lambda rows, k: np.mean([r[k] for r in rows if r["fell_at"] is None] or [np.nan])
    print("| Robot | Clips finished | Body error | Final drift | Motors at limit |\n|---|---|---|---|---|")
    for robot in args.robots:
        rows = [results["nominal", r, c] for r, c in clips if r == robot]
        print(
            f"| {ROBOTS[robot]} | {up(rows)} | {mean(rows, 'error_cm'):.1f} cm | {mean(rows, 'drift_cm'):.0f} cm "
            f"| {100 * mean(rows, 'torque_saturated'):.2f}% |"
        )
    if args.robustness:
        print("\n| World | Clips finished | Body error |\n|---|---|---|")
        for name in conditions:
            rows = [results[name, r, c] for r, c in clips]
            print(f"| {name} | {up(rows)} | {mean(rows, 'error_cm'):.1f} cm |")


if __name__ == "__main__":
    main()
