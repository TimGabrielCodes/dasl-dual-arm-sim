# RB5 mount comparison • offline only

This optional overlay for the 2026-12-21 DASL source snapshot adds three Python files. It leaves the existing viewer, safety settings, controller settings and Taeuk's repository untouched. Use the original Ubuntu environment with MuJoCo 4.2.0, the sibling rb5-lunchbox-packing project and the original rbpodo_ros2 XML and mesh files. The existing DASL_TELEOP_ROOT, DASL_LEADER_URDF and DASL_RB5_XML overrides still work. No controller, RBPodo channel, leader device or network connection is required.

## Run from the project root

    cd ~/Desktop/Dev/dasl-rb5-sim
    unzip -n ~/Downloads/rb5_mount_trial.zip
    PYTHONPATH=src uv run --no-sync python tests/test_mount_trial.py -v
    PYTHONPATH=src uv run --no-sync python examples/preview_mount_twist.py --side left --check-only
    PYTHONPATH=src uv run --no-sync python examples/preview_mount_twist.py --side left --left-twist -90 --check-only

Omit --check-only for an interactive static preview. V switches cameras. Close the window before running the next case. In all previews the unmeasured arm uses the repository's mirrored simulation ready pose. Its geometry affects clearance reports.

To compare the alternative arm assignment, use --side right --right-twist 90. To model both connectors pointing down with the default pitches, use --left-twist -90 --right-twist 90 together. Applying one set of measurements to both arms would give a misleading comparison. The script only assigns it to the selected arm. No calibration is saved.

## Interpretation

The supplied encoder pose in degrees is [180.845, -54.481, -16.113, -72.225, 18.365, 97.005]. The equivalent display J1 is -179.155 degrees if required by the model limits. The predictions below are millimeters from the selected mount, expressed in world axes. They come from Taeuk's DH model with zero tool offset.

| Model side | Twist around local Z | X | Y | Z |
|---|---:|---:|---:|---:|
| Left | 0 | 476.57 | 214.35 | -803.75 |
| Left | -90 | 476.57 | -803.75 | -214.35 |
| Right | 0 | -476.57 | 214.35 | 803.75 |
| Right | +90 | -476.57 | 803.75 | -214.35 |

The strongest independent check is the flange's displacement relative to the mounting center. Both candidate sides predict the same vertical drop. Check the side, depth direction and physical controller identity independently. The photograph supports a downward connector on one base. The second connector and absolute base positions need independent verification.

## Source review

- scenes/workstation.py previously describes pitch in both rotation() and frame(). The trial subclass generates the quaternion once per request and derives the matrix from that same formula. R = Ry(pitch) Rz(local twist). This leaves the outward normal fixed even if the pitch changes. At the default opposing pitches, opposite local twists correspond to the same -90 degree world-X adjustment about each mount.
- scenes/aligned.py uses rig.frame() for attachment. adapters/workstation.py reads rig.rotation() for the channel and uses its transpose in MountedLeader. No second compensation is needed. The test checks the inverse with a synthetic displacement.
- adapters/channel.py uses a local Cartesian TargetFollower and differential joint prediction. The display bridge writes qpos directly without updating the planner's stored joint state. A mirror session must stay separate from command execution.
- The preview uses the existing scene builder and the viewer. It checks the modeled flange site against the zero-offset DH flange within 0.01 mm, mirroring the existing software consistency tolerance. This cannot verify the physical installation. A project-specific TCP, gripper, controller reference and physical flange are not interchangeable.
- The preview prints static self, inter-arm and workstation diagnostics. It does not use the control loop or verify motion, recovery or any path. Do not weaken clearance checks to accept a candidate. A new mount can invalidate the ready pose and any prior motion test.
- The CB06 clock did not advance in the supplied capture. A local packet counter does not establish fresh physical measurements. The preview uses recorded angles only. Keep physical control disabled pending independent checks of the controller identity, encoder freshness, tool, actual mounting geometry and motion safeguards.

## Verification scope

Five isolated tests ran against the uploaded Python geometry and MountedLeader with a minimal stand-in for the MuJoCo frame. The recorded encoder values were evaluated with Taeuk's kinematics. The compiled model, graphical preview, physical geometry and real-device behavior still require local validation. No changes are made to the original SideBySide defaults.
