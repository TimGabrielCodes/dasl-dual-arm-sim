"""Offline MuJoCo video rendering for DASL-RB5-Sim."""

from pathlib import Path
import shutil
import subprocess

import mujoco as mj
import numpy as np


WIDTH = 1280
HEIGHT = 720


def configure_camera(view="overview"):
    """Create a fixed recording camera."""

    camera = mj.MjvCamera()

    if view == "overview":
        camera.lookat[:] = [-0.825, 0, 0.90]
        camera.distance = 4.10
        camera.azimuth = 90
        camera.elevation = -14

    elif view == "top":
        camera.lookat[:] = [-0.825, 0, 0.75]
        camera.distance = 4.10
        camera.azimuth = 90
        camera.elevation = -89

    elif view == "follower":
        camera.lookat[:] = [0, 0, 1.05]
        camera.distance = 2.80
        camera.azimuth = 90
        camera.elevation = -20

    elif view == "leader":
        camera.lookat[:] = [-1.65, 0, 0.85]
        camera.distance = 2.10
        camera.azimuth = 90
        camera.elevation = -15

    else:
        raise ValueError(f"Unknown camera: {view}")

    return camera


def encode(path, frames, fps):
    """Encode RGB frames as an H.264 MP4 video."""

    executable = shutil.which("ffmpeg")

    if not executable:
        from imageio_ffmpeg import get_ffmpeg_exe
        executable = get_ffmpeg_exe()

    temporary = path.with_suffix(".partial.mp4")

    command = [
        executable,
        "-loglevel", "error",
        "-y",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{WIDTH}x{HEIGHT}",
        "-r", str(fps),
        "-i", "pipe:0",
        "-an",
        "-c:v", "libx264",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(temporary),
    ]

    with subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
    ) as process:

        for rgb in frames:

            if (
                rgb.shape != (HEIGHT, WIDTH, 3)
                or rgb.dtype != np.uint8
            ):
                raise ValueError("Unexpected RGB frame format.")

            process.stdin.write(rgb.tobytes())

    if process.returncode:
        raise RuntimeError(
            f"FFmpeg exited with {process.returncode}"
        )

    temporary.replace(path)


def render_video(model, recording, view="overview"):
    """Render a recorded episode using the selected camera."""

    recording = Path(recording)

    with np.load(recording, allow_pickle=False) as saved:
        positions = saved["qpos"]
        timestamps = saved["time_s"]
        dt = float(saved["dt"])

    if positions.ndim != 2 or positions.shape[1] != model.nq:
        raise ValueError("Recording and robot model differ.")

    if not np.isfinite(positions).all():
        raise ValueError("Invalid recorded joint positions.")

    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Invalid recording timestep.")

    if len(timestamps) != len(positions):
        raise ValueError("Timestamp count mismatch.")

    if not np.allclose(np.diff(timestamps), dt):
        raise ValueError("Nonuniform recording timestamps.")

    fps = 1.0 / dt

    camera = configure_camera(view)
    data = mj.MjData(model)

    output = recording.with_name(
        f"{recording.stem}_{view}.mp4"
    )

    print("\n===== VIDEO RENDERING =====")
    print("Camera:", view)
    print("Resolution:", WIDTH, "x", HEIGHT)
    print("FPS:", fps)
    print("Frames:", len(positions))

    renderer = mj.Renderer(
        model,
        height=HEIGHT,
        width=WIDTH,
    )

    def generate_frames():
        for index, (timestamp, qpos) in enumerate(
            zip(timestamps, positions)
        ):

            # Restore the recorded kinematic configuration.
            data.qpos[:] = qpos
            data.time = timestamp

            mj.mj_forward(model, data)

            renderer.update_scene(
                data,
                camera=camera,
            )

            yield renderer.render()

            if (index + 1) % 100 == 0:
                print(
                    f"Rendered {index + 1}/{len(positions)} frames"
                )

    try:
        encode(output, generate_frames(), fps)
    finally:
        renderer.close()

    print("Video saved:", output)

    return output
