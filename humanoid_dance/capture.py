"""GEM-X motion capture of one person -> BVH on the SOMA skeleton, ready for SOMA Retargeter.

GEM-X recovers the body in camera coordinates. For a static camera the world motion follows from one constant camera
rotation, which is steadier than GEM-X's own world rollout: feet that stand still on screen stand still in the world.

Run it with GEM-X's Python environment (it needs the SOMA body model):
    python -m humanoid_dance.capture prediction.pt dance.bvh --soma-assets <dir> --skeleton <any SOMA .bvh>
where prediction.pt is the output of GEM-X's body-video inference and --skeleton gives joint names and bone offsets.
"""

import argparse

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

FPS = 30.0
FEET = ("LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase")
SOLE = 0.02  # m, toe joint above the floor when the foot is down
BODY_HEIGHT = 1.7  # m, turns on-screen foot speed into metres per second


def read_skeleton(path):
    """Joint names, parents, offsets (m) and the text of a BVH file's HIERARCHY block."""
    names, parents, offsets, header, stack = [], [], [], [], []
    current = None
    for line in open(path):
        words = line.split()
        if words and words[0] == "MOTION":
            break
        header.append(line.rstrip("\n"))
        if not words:
            continue
        if words[0] in ("ROOT", "JOINT"):
            names.append(words[1])
            parents.append(stack[-1] if stack else -1)
            current = len(names) - 1
        elif words[0] == "End":
            current = None
        elif words[0] == "{":
            stack.append(current)
        elif words[0] == "}":
            stack.pop()
        elif words[0] == "OFFSET" and stack[-1] is not None:
            offsets.append([float(x) for x in words[1:]])
    return names, np.array(parents), np.array(offsets) / 100, header


def forward_kinematics(parents, offsets, local, hips):
    """Joint positions (T, N, 3). Joint 0 is the fixed BVH root, joint 1 the hips."""
    frames, joints = local.shape[:2]
    world = np.zeros((frames, joints, 3, 3))
    position = np.zeros((frames, joints, 3))
    world[:, 0] = np.eye(3)
    for j in range(1, joints):
        p = parents[j]
        world[:, j] = world[:, p] @ local[:, j]
        position[:, j] = hips if j == 1 else position[:, p] + world[:, p] @ offsets[j]
    return position


def soma_transforms(assets, params, device="cuda", chunk=64):
    """World transforms of all joints and a few vertices from GEM-X's SOMA parameters."""
    from gem.common.soma import SomaFixedGs1BodyAdapter, SomaRuntimeConfig

    body = SomaFixedGs1BodyAdapter(
        SomaRuntimeConfig(
            data_root=assets,
            device=torch.device(device),
            lod="mid",
            apply_correctives=False,
            enable_procedural_transforms=True,
            procedural_reference="runtime",
        )
    )
    keys = ("body_pose", "global_orient", "transl", "identity_coeffs", "scale_params")
    joints, transforms, vertices = [], [], []
    with torch.inference_mode():
        for s in range(0, params["global_orient"].shape[1], chunk):
            part = {k: params[k][0, s : s + chunk].to(device).float() for k in keys}
            out = body(**part, pose2rot=True, apply_correctives=False)
            joints.append(out["joints"].cpu())
            transforms.append(out["transforms"].cpu())
            vertices.append(out["vertices"].cpu())
    return torch.cat(joints).numpy(), torch.cat(transforms).numpy(), torch.cat(vertices).numpy()


def camera_to_world(incam, world):
    """One rotation for the whole clip: GEM-X's average, reduced to its pitch. A person facing the camera faces +Z."""
    per_frame = Rotation.from_matrix(world[:, 1, :3, :3] @ incam[:, 1, :3, :3].transpose(0, 2, 1))
    pitch = np.arcsin(-(per_frame.mean().as_matrix() @ [0.0, 0.0, 1.0])[1])
    c, s = np.cos(pitch), np.sin(pitch)
    return np.array([[1, 0, 0], [0, -c, -s], [0, s, -c]])


def smooth_rotations(matrices, sigma):
    q = Rotation.from_matrix(matrices.reshape(-1, 3, 3)).as_quat().reshape(*matrices.shape[:2], 4)
    for t in range(1, len(q)):  # same hemisphere, so that averaging is meaningful
        q[t] *= np.where((q[t] * q[t - 1]).sum(-1, keepdims=True) < 0, -1, 1)
    q = gaussian_filter1d(q, sigma, axis=0, mode="nearest")
    return Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(matrices.shape)


def foot_contact(keypoints, foot_height, pixels_per_body, max_speed=0.35):
    """How surely each foot joint is planted (0..1): slow on screen and close to the lowest foot."""
    track = gaussian_filter1d(keypoints, 1.2, axis=0, mode="nearest") / pixels_per_body * BODY_HEIGHT
    speed = np.linalg.norm(np.gradient(track, axis=0) * FPS, axis=-1)
    near_floor = foot_height - foot_height.min(1, keepdims=True) < 0.12
    return np.exp(-((speed / max_speed) ** 2)) * near_floor


def lock_planted_feet(root, feet, contact):
    """Least-squares root path: planted feet do not slide, the path is smooth and stays near the captured one."""
    frames = len(root)
    offset = feet - root[:, None]
    out = root.copy()
    second_difference = np.zeros((frames - 2, frames))
    for t in range(frames - 2):
        second_difference[t, t : t + 3] = 1, -2, 1
    for axis, stay in ((0, 0.05), (2, 0.004)):  # depth from one camera is weak, so it is held loosely
        rows, targets = [second_difference, stay * np.eye(frames)], [np.zeros(frames - 2), stay * root[:, axis]]
        for i in range(offset.shape[1]):
            weight = 3 * np.minimum(contact[:-1, i], contact[1:, i])
            step = np.zeros((frames - 1, frames))
            step[np.arange(frames - 1), np.arange(frames - 1)] = -weight
            step[np.arange(frames - 1), np.arange(1, frames)] = weight
            rows.append(step)
            targets.append(weight * (offset[:-1, i, axis] - offset[1:, i, axis]))
        out[:, axis] = np.linalg.lstsq(np.concatenate(rows), np.concatenate(targets), rcond=None)[0]
    return out


def write_bvh(path, header, local, hips):
    angles = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_euler("ZYX", degrees=True).reshape(*local.shape[:2], 3)
    with open(path, "w") as f:
        f.write("\n".join(header) + f"\nMOTION\nFrames: {len(local)}\nFrame Time: {1 / FPS:.6f}\n")
        for t in range(len(local)):
            row = np.concatenate([np.zeros(6), 100 * hips[t], angles[t, 1:].ravel()])
            f.write(" ".join(f"{x:.5f}" for x in row) + "\n")


def convert(prediction, soma_assets, skeleton, smooth=1.0):
    """GEM-X prediction -> (BVH header, local joint rotations, hip path, contact) with the floor at y = 0."""
    raw = prediction.get("raw_predictions", prediction)
    joints_cam, incam, vertices = soma_transforms(soma_assets, raw["pred_soma_params_incam"])
    _, world, _ = soma_transforms(soma_assets, raw["pred_soma_params_global"])
    names, parents, offsets, header = read_skeleton(skeleton)
    index = names.index

    camera = camera_to_world(incam, world)
    turned = camera @ incam[:, :, :3, :3]
    local = turned.copy()
    local[:, 0] = np.eye(3)
    for j in range(2, len(names)):
        local[:, j] = turned[:, parents[j]].transpose(0, 2, 1) @ turned[:, j]
    local = smooth_rotations(local, smooth)
    hips = gaussian_filter1d(joints_cam[:, 0] @ camera.T, 2 * smooth, axis=0, mode="nearest")

    # The BVH skeleton has its own proportions: scale the path by leg length, then put the lower foot on the floor.
    def leg_length(p):
        hip, knee, ankle = (p[:, index(n)] for n in ("LeftLeg", "LeftShin", "LeftFoot"))
        return np.median(np.linalg.norm(knee - hip, axis=-1) + np.linalg.norm(ankle - knee, axis=-1))

    posed = forward_kinematics(parents, offsets, local, np.zeros_like(hips))
    root = (hips - hips[:1]) * leg_length(posed) / leg_length(incam[:, :, :3, 3])
    toes = [index("LeftToeBase"), index("RightToeBase")]
    root[:, 1] = SOLE - posed[:, toes, 1].min(1)

    conditions = prediction["conditions"]
    feet = [index(n) for n in FEET]
    keypoints = conditions["kp2d_native77"][0].numpy()[:, [i - 1 for i in feet], :2]
    intrinsics = conditions["K_fullimg"][0, 0].numpy()
    screen = vertices[::10] @ intrinsics.T
    pixels_per_body = np.median(np.ptp(screen[..., 1] / screen[..., 2], axis=1))
    foot_position = forward_kinematics(parents, offsets, local, root)[:, feet]
    contact = foot_contact(keypoints, foot_position[..., 1], pixels_per_body)
    return header, local, lock_planted_feet(root, foot_position, contact), contact


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("prediction", help="GEM-X output (.pt)")
    p.add_argument("out", help="BVH file to write")
    p.add_argument("--soma-assets", required=True, help="SOMA body model folder used by GEM-X")
    p.add_argument("--skeleton", required=True, help="any BVH on the SOMA skeleton, e.g. a sample from soma-retargeter")
    p.add_argument("--smooth", type=float, default=1.0, help="Gaussian sigma in frames")
    args = p.parse_args()
    prediction = torch.load(args.prediction, map_location="cpu", weights_only=False)
    header, local, hips, contact = convert(prediction, args.soma_assets, args.skeleton, args.smooth)
    write_bvh(args.out, header, local, hips)
    print(f"{args.out}: {len(local)} frames, feet planted {100 * (contact > 0.5).any(1).mean():.0f}% of the time")


if __name__ == "__main__":
    main()
