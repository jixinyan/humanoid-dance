"""Watch or record trained robots dancing in MuJoCo.

python -m humanoid_dance.play unitree_h2                  # one robot, interactive window
python -m humanoid_dance.play all --video dance.mp4       # all five in one world, rendered to a file
python -m humanoid_dance.play unitree_h2 --no-policy      # the same motion sent straight to the motors: it falls
python -m humanoid_dance.play unitree_h2 --push 200 0 2   # a 0.2 s shove of 200 N along x after 2 s
"""

import argparse
import time
from pathlib import Path

import mujoco

from .motion import Motion
from .policy import Policy
from .robots import ROBOTS, ROOT
from .sim import COLLISION, VISUAL, Dancer, build_world, simulate

DEFAULT_CLIP = {"unitree_h2": "04"}
SPACING = 1.3  # m between robots standing side by side


def load_policy(robot, folder=None):
    weights = Path(folder or ROOT / "policies") / f"{robot}.npz"
    if not weights.exists():
        raise SystemExit(f"{weights} is missing. Get the trained policies with: python scripts/download_policies.py")
    return Policy(weights, ROOT / "robots" / robot / "controller.json")


def clip_path(robot, clip=None):
    """A clip number of this robot ("01", "02", ...) or a path to any motion file."""
    clip = clip or DEFAULT_CLIP.get(robot, "01")
    return Path(clip) if str(clip).endswith(".npz") else ROOT / "motions" / robot / f"{clip}.npz"


def stage(world):
    """Light, sky and a checkered floor."""
    builtin, kind = mujoco.mjtBuiltin, mujoco.mjtTexture
    sky = world.add_texture(name="sky", type=kind.mjTEXTURE_SKYBOX, builtin=builtin.mjBUILTIN_GRADIENT)
    sky.rgb1, sky.rgb2, sky.width, sky.height = [0.36, 0.55, 0.75], [0.04, 0.07, 0.12], 512, 3072
    grid = world.add_texture(name="grid", type=kind.mjTEXTURE_2D, builtin=builtin.mjBUILTIN_CHECKER)
    grid.rgb1, grid.rgb2, grid.width, grid.height = [0.21, 0.31, 0.42], [0.13, 0.21, 0.31], 512, 512
    material = world.add_material(name="floor", texrepeat=[1, 1], texuniform=True)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    world.geom("floor").material = "floor"
    sun = world.worldbody.add_light(name="sun", pos=[3.0, -2.5, 6], dir=[-0.5, 0.42, -1.0], castshadow=True)
    sun.type, sun.diffuse = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, [0.7, 0.7, 0.66]
    world.visual.headlight.ambient, world.visual.headlight.diffuse = [0.35] * 3, [0.35] * 3
    world.visual.global_.offwidth, world.visual.global_.offheight = 1920, 1080
    world.visual.quality.shadowsize, world.visual.map.shadowclip = 8192, 5
    world.visual.rgba.haze = [0.22, 0.34, 0.47, 1]


def make_camera(dancers):
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0.0, 0.0, 0.8]
    camera.distance, camera.azimuth, camera.elevation = 2.4 + 0.5 * len(dancers), 90, -8
    return camera


def scene_option(dancers):
    option = mujoco.MjvOption()
    option.geomgroup[:] = 0
    option.geomgroup[0] = 1
    option.geomgroup[VISUAL if dancers[0].soma_root else COLLISION] = 1
    return option


def shove(dancer, force, start, duration=0.2):
    """A push on the torso, as a function `simulate` can call."""

    def disturb(model, data, now):
        torso = next(b for b in dancer.bodies if any(w in model.body(b).name.lower() for w in ("torso", "trunk")))
        data.xfrc_applied[torso, :2] = force if start <= now < start + duration else 0.0

    return disturb


def report(dancers, trackers):
    for dancer, tracker in zip(dancers, trackers):
        s = tracker.summary()
        outcome = "stayed up" if s["fell_at"] is None else f"fell at {s['fell_at']:.2f} s"
        print(
            f"{ROBOTS[dancer.robot]:16s} {dancer.mass:5.1f} kg  {outcome}, body error {s['error_cm']:.1f} cm "
            f"(max {s['max_error_cm']:.1f}), drift {s['drift_cm']:.0f} cm, "
            f"motors at their limit {100 * s['torque_saturated']:.2f}% of the time"
        )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("robot", choices=[*ROBOTS, "all"])
    p.add_argument("--clip", help="clip number or motion file")
    p.add_argument("--policies", help="folder with <robot>.npz weights")
    p.add_argument("--no-policy", action="store_true", help="replay the reference through the motors instead")
    p.add_argument("--push", nargs=3, type=float, metavar=("FX", "FY", "TIME"), help="shove the first robot (N, N, s)")
    p.add_argument(
        "--meshes", metavar="SOMA_RETARGETER", help="soma-retargeter checkout, for the makers' visual meshes"
    )
    p.add_argument("--video", help="write an .mp4 instead of opening a window")
    p.add_argument("--size", nargs=2, type=int, default=(1280, 720), metavar=("W", "H"))
    p.add_argument("--headless", action="store_true", help="only print the measurements")
    args = p.parse_args()

    robots = list(ROBOTS) if args.robot == "all" else [args.robot]
    dancers = []
    for i, robot in enumerate(robots):
        x = (i - (len(robots) - 1) / 2) * SPACING
        motion = Motion.load(clip_path(robot, args.clip))
        dancers.append(Dancer(robot, load_policy(robot, args.policies), motion, (x, 0.0), soma_root=args.meshes))
    model, data = build_world(dancers, stage)
    seconds = min((d.motion_length - 1) / d.fps for d in dancers)
    run = dict(use_policy=not args.no_policy)
    if args.push:
        run["disturb"] = shove(dancers[0], args.push[:2], args.push[2])

    if args.headless:
        trackers = simulate(model, data, dancers, seconds, **run)
    elif args.video:
        import imageio.v2 as imageio

        width, height = args.size
        camera, option = make_camera(dancers), scene_option(dancers)
        with mujoco.Renderer(model, height, width) as renderer, imageio.get_writer(args.video, fps=50) as video:

            def record(data, t):
                renderer.update_scene(data, camera, option)
                video.append_data(renderer.render())

            trackers = simulate(model, data, dancers, seconds, on_step=record, **run)
        print(f"wrote {args.video}")
    else:
        from mujoco import viewer

        with viewer.launch_passive(model, data) as window:
            camera, option = make_camera(dancers), scene_option(dancers)
            window.cam.lookat[:], window.cam.distance = camera.lookat, camera.distance
            window.cam.azimuth, window.cam.elevation = camera.azimuth, camera.elevation
            window.opt.geomgroup[:] = option.geomgroup
            while window.is_running():
                begin = time.time()

                def show(data, t, begin=begin):
                    window.sync()
                    time.sleep(max(0.0, begin + t / 50 - time.time()))

                mujoco.mj_resetData(model, data)
                trackers = simulate(model, data, dancers, seconds, on_step=show, **run)
                if args.push:
                    data.xfrc_applied[:] = 0
                report(dancers, trackers)
        return
    report(dancers, trackers)


if __name__ == "__main__":
    main()
