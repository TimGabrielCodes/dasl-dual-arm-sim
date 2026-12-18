"""Offline RB-Y1 to RB5 replay. Validate the whole sequence before display."""

import time
from importlib import import_module

import numpy as np

leader = import_module("21_virtual_leader")


def targets(settings, start):
    """Smoothly reproduce Script 21 at the configured 50 Hz."""
    left, right = [
        leader.VirtualRBY1Arm(side, settings, start.copy()) for side in ("left", "right")
    ]
    q = np.zeros((2, 7))
    q[:, 3] = np.deg2rad(-45)

    def ramp(i):
        t = np.clip(i / 60, 0, 1)
        return t * t * (3 - 2 * t)

    for i in range(320):
        # While released, reposition the left elbow without moving its RB5.
        q[0, 3] = np.deg2rad(
            -45 - 5 * ramp(i - 25) + 12 * ramp(i - 110) - 2 * ramp(i - 205)
        )
        q[1, 3] = np.deg2rad(-45 - 3 * ramp(i - 110))
        pressed = 2 <= i < 105 or i >= 185
        a = left.update(q[0], leader.handle(pressed, 250))
        b = right.update(q[1], leader.handle(i >= 2, 750))
        yield np.array([a, b])


def main():
    import mujoco as mj
    import mujoco.viewer
    from rb5_model import MODEL_PATH

    scene = import_module("03_dual_arm_replay")
    sim = import_module("08_dual_cartesian_control")
    settings = sim.load_config()
    q0 = np.array(settings.ready_pose.joints_deg, dtype=float)
    start = leader.RB5Model(np.zeros(3)).tcp(q0)[0]
    mapping, _ = leader.load_settings(leader.REPO / "configs/sim.yaml")
    path = np.array(list(targets(mapping, start)))
    np.testing.assert_allclose(
        path[-1] - start, [[2.658, -17.666, 12.561], [1.122, -7.454, 5.586]], atol=0.002
    )

    # Mount whole models so the fixed bases move with the arm roots.
    spec = mj.MjSpec.from_string("""
    <mujoco><worldbody>
      <geom name="floor" type="plane" size="2 2 .1" pos="0 0 -.002"
            rgba=".27 .33 .39 1" contype="0" conaffinity="0"/>
    </worldbody></mujoco>""")
    mounts = {"left_": -0.35, "right_": 0.35}
    children = []
    for prefix, y in mounts.items():
        # White dot stays fixed at the initial flange center.
        spec.worldbody.add_site(
            name=prefix + "origin",
            pos=start / 1000 + [0, y, 0],
            size=[0.004, 0, 0],
            rgba=[1, 1, 1, 1],
        )
        child = mj.MjSpec.from_file(str(MODEL_PATH))
        children.append(child)
        # Script 07 measured this offset along link6's local Y axis.
        child.body("link6").add_site(
            name="flange",
            pos=[0, -0.0967, 0],
            size=[0.008, 0, 0],
            rgba=[1, 0.2, 0.1, 1],
        )
        mount = spec.worldbody.add_frame(pos=[0, y, 0])
        spec.attach(child, prefix=prefix, suffix="", frame=mount)

    model = spec.compile()
    data = mj.MjData(model)
    scene.configure_visuals(model)
    model.geom_rgba[model.geom("floor").id, :3] = [0.27, 0.33, 0.39]
    groups = {p: [] for p in mounts}
    bases = {}
    arms = []
    for p, y in mounts.items():
        ids = scene.get_joint_indices(model, p)
        arms.append(sim.SimulatedArm(p.upper(), ids, q0.copy(), settings))
        for g in range(model.ngeom):
            body = int(model.geom_bodyid[g])
            if model.body(body).name.startswith(p):
                groups[p].append(g)
            elif body == 0 and abs(model.geom_pos[g, 1] - y) < 0.01:
                bases[p] = g
        if len(groups[p]) != 6 or p not in bases:
            raise RuntimeError(f"Unexpected collision geometry for {p}")

    # Check moving links against the opposite links and mounting base.
    L, R = groups.values()
    pairs = [(a, b) for a in L for b in R]
    pairs += [(a, bases["right_"]) for a in L] + [(bases["left_"], b) for b in R]
    frames = []
    minimum = np.inf
    for i, goals in enumerate(path):
        for arm, goal in zip(arms, goals):
            arm.update(goal.copy(), settings)
            arm.write_to_mujoco(data)
        mj.mj_forward(model, data)
        distances = (
            np.array(
                [
                    mj.mj_geomDistance(model, data, a, b, 10.0, np.zeros(6))
                    for a, b in pairs
                ]
            )
            * 1000
        )
        if not np.isfinite(distances).all() or distances.min() < 50:
            raise RuntimeError(f"Frame {i} clearance failed: {distances.min()} mm")
        minimum = min(minimum, distances.min())
        # Compare MuJoCo world positions with local target coordinates.
        actual = np.array(
            [
                1000 * (data.site(p + "flange").xpos - [0, y, 0])
                for p, y in mounts.items()
            ]
        )
        if i in (0, 104, 184, 319):
            print(f"Frame {i} measured displacement (mm)\n{(actual - start).round(3)}")
            np.testing.assert_allclose(actual, goals, atol=0.5, rtol=0)
        frames.append(data.qpos.copy())

    print(f"Minimum sampled clearance {minimum:.3f} mm | No hardware commands")
    print("Forward replay, then rewind. Close the viewer to exit.")
    data.qpos[:] = frames[0]
    mj.mj_forward(model, data)
    with mujoco.viewer.launch_passive(
        model, data, show_left_ui=True, show_right_ui=True
    ) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [0, -0.24, 0.35]
            viewer.cam.distance = 1.8
            viewer.cam.azimuth = 155
            viewer.cam.elevation = -20
        while viewer.is_running():
            for pose in frames + frames[::-1]:
                if not viewer.is_running():
                    return
                with viewer.lock():
                    data.qpos[:] = pose
                    mj.mj_forward(model, data)
                viewer.sync()
                time.sleep(settings.servo.period_s)


if __name__ == "__main__":
    main()
