"""Static trial using saved encoder angles. No network or hardware input."""
import argparse
import time

import mujoco as mj
import numpy as np

from dasl_rb5_sim._teleop.kinematics import RB5Model
from dasl_rb5_sim.adapters.channel import JOINTS
from dasl_rb5_sim.hardware.physical_telemetry_viewer import display_pose
from dasl_rb5_sim.hardware.telemetry import RB5Telemetry
from dasl_rb5_sim.inputs import virtual_leader as virtual
from dasl_rb5_sim.robots.poses import mirrored_ready_pose
from dasl_rb5_sim.safety.arm_monitor import ArmMonitor
from dasl_rb5_sim.safety.collision import WorkstationMonitor
from dasl_rb5_sim.scenes import aligned
from dasl_rb5_sim.scenes.mount_trial import MountTrial

# A single recorded pose. Never use these values as commanded joint targets.
ENCODER = (180.845, -54.481, -16.113, -72.225, 18.365, 97.005)


def build(rig, selected):
    """Build a static scene directly so a rejected reset cannot hide geometry."""
    model, chains, pairs = aligned.make_scene(rig=rig)
    data = mj.MjData(model)
    settings, _ = virtual.load_settings(virtual.REPO / "configs/sim.yaml")
    ready = mirrored_ready_pose(settings.ready_pose.joints_deg)
    homes = [[0, 35, 0, -45, 0, 0, 0], [0, -35, 0, -45, 0, 0, 0]]
    for i, side in enumerate(aligned.SIDES):
        leader = [model.joint(name).id for name in chains[side]]
        data.qpos[model.jnt_qposadr[leader]] = np.deg2rad(homes[i])
        ids = [model.joint(f"{side}_{name}").id for name in JOINTS]
        angles = ENCODER if side == selected else ready[i]
        raw = RB5Telemetry(side, 0.0, tuple(np.deg2rad(angles)), True, 1)
        pose = display_pose(raw, model.jnt_range[ids])
        data.qpos[model.jnt_qposadr[ids]] = pose.joint_positions_rad
        print(side, "RECORDED" if side == selected else "SIMULATED READY",
              "connector axis", rig.rotation(side)[:, 1].round(4))
    mj.mj_forward(model, data)

    # The DASL tip site represents the flange. Do not compare it to tcp_ref.
    flange_mm, _ = RB5Model(np.zeros(3)).tcp(ENCODER)
    predicted = rig.to_world(selected, flange_mm / 1000)
    actual = data.site(selected + "_tip").xpos.copy()
    delta = 1000 * (actual - rig.position(selected))
    print("MuJoCo flange from mount [mm]", delta.round(2))
    print("DH vs MuJoCo [mm]", round(1000*np.linalg.norm(actual-predicted), 5))
    np.testing.assert_allclose(actual, predicted, atol=1e-5, rtol=0)

    # Report, never approve, the static pose. No motion or path is checked.
    ws = WorkstationMonitor(model, limit=0.020)
    dist, link, obstacle = ws.nearest(data)
    inter = np.array([mj.mj_geomDistance(model, data, a, b, 10.0, None)
                      for a, b in pairs])
    if not inter.size or not np.isfinite(inter).all():
        raise ValueError("Missing or invalid distance data")
    print(f"Frame minimum {dist*1000:.2f} mm ({link} / {obstacle})")
    print(f"Between arms {inter.min()*1000:.2f} mm")
    for warning in [ws.violation(data), ArmMonitor(model).violation(data),
                    "Inter-arm distance below 50 mm" if inter.min() < .05 else None]:
        if warning:
            print("WARNING", warning)
    print("Static diagnostic only. The second arm is a placeholder.")
    return model, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", choices=aligned.SIDES, required=True)
    parser.add_argument("--left-twist", type=float, default=0.)
    parser.add_argument("--right-twist", type=float, default=0.)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    rig = MountTrial(left_twist_deg=args.left_twist, right_twist_deg=args.right_twist)
    model, data = build(rig, args.side)
    if args.check_only:
        return
    from dasl_rb5_sim.visualization.viewer import SimulationViewer

    def camera(cam, top):
        cam.lookat[:] = [0, 0, 1.06]
        cam.distance = 3.2
        cam.azimuth = 90
        cam.elevation = -89 if top else -10

    print("V toggles overhead view. Close the window to finish.")
    with SimulationViewer(model, data, camera_callback=lambda c: camera(c, False),
                          top_camera_callback=lambda c: camera(c, True),
                          show_left_ui=False, show_right_ui=False) as viewer:
        while viewer.is_running():
            viewer.sync()
            time.sleep(.02)


if __name__ == "__main__":
    main()
