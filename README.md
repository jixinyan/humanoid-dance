# humanoid-dance

One dance video in, five humanoid robots dancing in physics simulation out.

![Five humanoid robots dancing in one MuJoCo world](docs/robots.gif)

The motion comes from a 36-second clip filmed with a single camera. It is captured in 3D, retargeted to each robot,
cleaned up so that a real body could follow it, and then learned by a policy that controls the robot's motors in
simulation. Each robot has one policy for all of its dances.

This repository has the trained policies, the 26 reference motions, a small NumPy/MuJoCo runtime (no PyTorch, no GPU),
and the training changes on top of [SuperMimic](https://github.com/HybridRobotics/supermimic).

Nothing here has been run on real hardware.

## Run it

```bash
git clone https://github.com/jixinyan/humanoid-dance.git && cd humanoid-dance
pip install -e ".[video]"
python scripts/download_policies.py          # 145 MB, from the GitHub release

python -m humanoid_dance.play unitree_h2     # opens the MuJoCo viewer (on macOS use mjpython)
python -m humanoid_dance.play all            # five robots in one world
```

Some things to try:

```bash
python -m humanoid_dance.play unitree_h2 --no-policy            # the same motion without a policy: it falls
python -m humanoid_dance.play agibot_x2 --clip 04 --push 240 0 1.2   # shove it: newtons in x and y, time in s
python -m humanoid_dance.play all --video dance.mp4             # render to a file (MUJOCO_GL=egl without a display)
```

Robots are drawn as their contact capsules, because the makers' meshes are not included. To see the real bodies, clone
[SOMA Retargeter](https://github.com/NVIDIA/soma-retargeter), which ships them, and add
`--meshes path/to/soma-retargeter`.

## Results

`python -m humanoid_dance.evaluate --robustness` plays every clip from start to end. Body error is the mean distance
between each body part and the reference, measured relative to the pelvis. Drift is how far the pelvis is from its
target when the dance ends. Measured with MuJoCo 4.2.

| Robot | Joints | Mass | Clips finished | Body error | Final drift | Motors at limit |
|---|---|---|---|---|---|---|
| Unitree G1 | 29 | 34 kg | 6/6 | 1.8 cm | 2 cm | 0.05% |
| Unitree H2 | 31 | 74 kg | 5/5 | 1.9 cm | 1 cm | 0.16% |
| AgiBot A3 | 31 | 58 kg | 6/6 | 1.8 cm | 1 cm | 0.12% |
| AgiBot X2 Ultra | 31 | 45 kg | 6/6 | 1.6 cm | 1 cm | 0.17% |
| Booster T1 | 29 | 35 kg | 3/3 | 1.9 cm | 2 cm | 0.79% |

| World | Clips finished | Body error |
|---|---|---|
| nominal | 26/26 | 1.8 cm |
| floor friction halved | 26/26 | 2.0 cm |
| robot 10% heavier | 26/26 | 1.9 cm |
| robot 10% lighter | 26/26 | 1.8 cm |
| motor gains 15% lower | 26/26 | 1.9 cm |
| 10 ms control delay | 26/26 | 1.9 cm |
| 20 ms control delay | 26/26 | 2.6 cm |

Foot friction is randomised during training. The other changes, and pushes, are not.

## How it works

| Step | Tool | Code here |
|---|---|---|
| Video to 3D motion | [GEM-X](https://github.com/NVlabs/GEM-X) | `capture.py`: camera frame to world, BVH export |
| 3D motion to robot joints | [SOMA Retargeter](https://github.com/NVIDIA/soma-retargeter) | `scripts/retarget.sh` |
| Make the reference feasible | | `reference.py`: balance and ground passes |
| Learn to follow it | [SuperMimic](https://github.com/HybridRobotics/supermimic) | `training/`: four more robots, two reward changes |
| Run the policy | [MuJoCo](https://mujoco.org) | `policy.py`, `sim.py`, `play.py`, `evaluate.py` |

**Reference clean-up.** One camera cannot tell how far a dancer leans towards it, so retargeted motions often lean in
ways no robot could hold. `reference.py` leans the body back until the centre of pressure, computed from the
centre-of-mass acceleration, lies under the planted feet. It then puts the lowest foot on the floor.

**Training changes.** SuperMimic's own rewards stay as they are. Added are narrower copies of the two position rewards
(0.08 m wide), which make the policy care about the last few centimetres, and a barrier that keeps the robot's limbs
apart. The barrier is equation 4 of [MimicNow](https://mimicnow.github.io) with exact capsule distances
(`training/clearance.py`).

**Runtime.** The policy runs at 50 Hz and sees joint positions and velocities, the pelvis state and the next reference
frames. It outputs joint targets for PD motors with torque limits. No force acts on the robot except gravity,
contacts and its own motors.

## Train

Training needs an NVIDIA GPU, `git` and [uv](https://docs.astral.sh/uv/).

```bash
training/setup.sh                 # SuperMimic and mjlab at fixed commits, with the changes applied
training/train.sh unitree_h2      # all clips in motions/unitree_h2
```

One robot takes 30 to 45 minutes on an RTX PRO 6000: 10,001 steps of 4,096 parallel robots, 228 hours of simulated
practice. For a smaller card add `supermimic_ws --num-envs 1024`; how well that trains is untested.
`training/export_policy.py` turns a checkpoint into the NumPy files that `play.py` reads.

## Your own dance

1. Run GEM-X on a video of one person, filmed with a camera that does not move.
2. `python -m humanoid_dance.capture prediction.pt bvh/dance.bvh --soma-assets <dir> --skeleton <any SOMA .bvh>`
   (in GEM-X's environment)
3. `scripts/retarget.sh unitree_h2 bvh csv path/to/soma-retargeter`
4. `python -m humanoid_dance.reference unitree_h2 csv/dance.csv motions/unitree_h2/06.npz`
5. Train and export as above.

A new robot needs a URDF and a `profile.json` with its motor data; see `python -m humanoid_dance.build_robot --help`.

## Limits

- The 26 motions also had manual corrections for this particular video, mostly arm directions and hip sway. The final
  motions are here, the corrections are not, so steps 1 to 4 give a rougher reference than the ones in `motions/`.
- The motor gains of the H2 and the T1 are estimates, not the makers' values. The H2 and T1 results depend on them.
- The robots carry five-finger hands as a rigid mass. Fingers do not move.
- The policies follow these dances. They will not track an arbitrary motion.
- The input video and the makers' meshes are not included, because they belong to others.

## Tests

```bash
pip install -e ".[dev]" && pytest
```

They compare the NumPy policy with states and actions recorded in SuperMimic's simulator, and let every robot dance.

## Credits and licence

The code is under [Apache-2.0](LICENSE). The reduced robot models keep their makers' licences: BSD-3-Clause for Unitree
and Booster, Mulan PSL v2 for AgiBot (see [NOTICE](NOTICE)). GEM-X, SOMA Retargeter, SuperMimic, mjlab and MuJoCo do the
heavy lifting; please cite them if you use this.

The dance is by [@tay4dawinn_](https://www.tiktok.com/@tay4dawinn_), and the
[source video](https://www.tiktok.com/@reqdeca/video/7716660115021106462) was posted by @reqdeca. The motions and
policies are derived from it.
