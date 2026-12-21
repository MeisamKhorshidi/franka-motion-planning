"""Render a validated kinematic RRT-Connect path to a GIF with FFmpeg."""

import argparse
import subprocess
from pathlib import Path

import mujoco
import numpy as np

from benchmark import ANGLES, build_scene, scene_path
from planners import VALID_RES, CollisionChecker, densify, plan_connect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--angle", type=int, choices=ANGLES, default=30)
    parser.add_argument("--out", type=Path, default=Path("runs/replay.gif"))
    args = parser.parse_args()
    model, start, goal = build_scene(scene_path(args.scene), args.angle)
    check = CollisionChecker(model)
    path, _ = plan_connect(start, goal, check, args.seed, 12000)
    if path is None:
        raise RuntimeError("No path found")
    dense = densify(path, VALID_RES)
    if not all(check.valid(q) for q in dense):
        raise RuntimeError("Path failed finer validation")
    # Choose frames from checked configurations. No smoothing across corners.
    indices = np.linspace(0, len(dense) - 1, 84).round().astype(int)
    frames = np.r_[np.repeat(0, 8), indices, np.repeat(len(dense) - 1, 13)]
    width, height = 600, 400
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:] = [0.24, 0.13, 0.49]
    cam.distance, cam.azimuth, cam.elevation = 1.66, 134, -27
    args.out.parent.mkdir(exist_ok=True, parents=True)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        "18",
        "-i",
        "-",
        "-filter_complex",
        "split[a][b];[a]palettegen=max_colors=160[p];[b][p]paletteuse=dither=bayer",
        "-loop",
        "0",
        str(args.out),
    ]
    data = mujoco.MjData(model)
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for idx in frames:
                data.qpos[:] = dense[idx]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=cam)
                proc.stdin.write(renderer.render().tobytes())
        if proc.returncode:
            raise RuntimeError("FFmpeg failed to write the animation")


if __name__ == "__main__":
    main()
