# DASL RB5 Dual-Arm Simulation

> **Documentation draft — repository audit pending.** This document describes capabilities demonstrated during development. Example filenames, CLI flags, and the precise provenance of upstream files must be verified against the current repository before replacing its existing README.

## Overview

This project develops a MuJoCo-based environment for experimenting with two RB5-850 robotic arms, replaying recorded trajectories, visualizing commanded and actual motion, and evaluating teleoperation driven by RB-Y1 leader arms. The simulation is also a testbed for safety checks and diagnostics, alongside a separate real-hardware teleoperation entry point.

The current work has focused on making the system modular, observable, and testable while preserving Taeuk's reference implementation as an upstream dependency/reference rather than silently attributing it to this project.

## What the examples demonstrate

The example filenames below were supplied from the current `examples/` directory. Their exact CLI flags and hardware side effects still require source verification.

| Example / workflow | What it demonstrates | Hardware required | Status / notes |
| --- | --- | --- | --- |
| RB5 trajectory replay | Load recorded joint positions and replay an RB5 arm trajectory in MuJoCo; inspect motion and Cartesian TCP positions. | No | Earlier replay validation used a 126-frame trajectory. |
| Dual-arm scene | Load two RB5-850 arms in one simulation and inspect their placement. | No | Demonstrated in simulation. |
| Dual-arm replay | Animate both simulated arms, including opposing-phase motion. | No | Demonstrated in simulation. |
| Manual Gradio control | Issue manual commands to the **simulated** robot through a control interface. | No | Gradio is intentionally separate from physical leader-arm control. |
| RB-Y1 leader diagnostics | Check serial/device configuration, scan/monitor leader state, clutch/button status, data rate, and joint-limit readings. | RB-Y1 leaders for live mode | Read-only diagnostic workflow. |
| Live leader-to-simulation shadowing | Read physical leader-arm telemetry and visualize corresponding follower motion in MuJoCo. | RB-Y1 leaders | Physical leader input; simulated RB5 follower. Not physical RB5 actuation. |
| Cartesian/trajectory diagnostics | Compare requested, planned, and actual TCP positions; display joint angles, path, speed, and errors. | No for offline analysis; leaders for live telemetry | Used to diagnose limit recovery and constrained motion. |
| Safety/clearance tests | Exercise joint limits, soft-limit recovery, inter-arm clearance, and motion acceptance/rejection. | No | Automated tests exercised these paths. |
| Recorded-session audit/replay | Inspect CSV timestamps, gaps, angle validity, and recordings from independent/bimanual leader sessions. | No for offline audit | Some recorded frames can violate follower joint-angle assumptions; audit before replay. |
| Viewer visualization | Use the on-screen MuJoCo viewer, overhead camera, and trajectory overlay. | No | Viewer shortcuts used during development include `V` and `F9`; verify current bindings. |
| Read-only RB5 controller integration experiments | Investigate CB06/RBPodo connectivity and follower telemetry without sending motion commands. | Physical RB5/CB06 for live connection | **Experimental / planned**; do not assume validated physical connection. |

## Architecture and responsibilities

The project was refactored toward a reusable Python package under `src/dasl_rb5_sim/`, with separable responsibilities for:

- **Core / engine:** simulation setup, state updates, joint-limit handling, and motion planning interfaces.
- **Visualization / viewer:** MuJoCo viewer management, camera helpers, and trajectory displays.
- **Analysis / Cartesian diagnostics:** TCP position, trajectory comparisons, timing, and diagnostic reporting.
- **Inputs:** recorded trajectories and RB-Y1 leader data, including read-only diagnostics.
- **Interfaces:** manual Gradio controls for simulation, isolated from hardware actuation.
- **Safety:** model-derived joint limits, workspace constraints, inter-arm clearance, and recovery behavior.

Exact package layout and public APIs should be checked against the current tree.

## Taeuk's work vs. our contributions

The comparison below is a **working attribution map**, not a verified file-by-file authorship claim. Use Git history and the upstream repository to confirm the boundaries before publication.

| Area | Taeuk's reference work / reused foundation | Added or changed in this project |
| --- | --- | --- |
| RB5 model and kinematics | RB5-850 model/reference kinematic behavior and associated assets were used for comparison. | MuJoCo-based replay and checks comparing simulated TCP output against the reference. |
| Trajectory inputs | Reference trajectories/configuration and examples from `rb5-lunchbox-packing` were consulted. | Replay loaders, validation, audits, and dual-arm visualization workflows. |
| Simulation organization | Existing reference material was kept conceptually separate. | Reusable `dasl_rb5_sim` package, helper modules, and named examples. |
| Two-arm operation | Reference robot geometry and motion logic inform the setup. | Dual-arm MuJoCo scene, replay, clearance monitoring, and debugging. |
| Leader teleoperation | No claim about upstream ownership without reviewing Git history. | RB-Y1 read-only capture/diagnostics, leader-to-simulation shadowing, independent/bimanual datasets. |
| Safety and observability | Reference limits/model information reused where applicable. | Soft-limit handling, recovery diagnostics, workspace/inter-arm monitoring, detailed telemetry, trajectory overlays, and tests. |
| Operator UI | Not attributed without source comparison. | Simulation-only Gradio controls and reusable on-screen viewer helpers. |
| Physical RB5 communication | CB06/RBPodo integration is being investigated. | Read-only integration planning; **no verified physical follower actuation claimed**. |

**Attribution rule:** Do not claim Taeuk's source code was modified, or that a feature is entirely new, without checking the upstream tree and commit history. Distinguish files copied unchanged, adapted files, and original modules in the final README.

## Setup (Ubuntu)

The development environment has used Python 3.12, `uv`, and MuJoCo 4.2.0. Check the repository's `pyproject.toml` and lockfile for authoritative requirements.

```bash
cd ~/Desktop/Dev/dasl-rb5-main  # replace with your actual checkout
uv sync
PYTHONPATH=src uv run --no-sync python -m pytest tests/ -q
```

At the latest reported test run, the suite completed with **149 passed, 24 subtests passed**. This is a historical result, not a guarantee for every checkout.

### Finding and running examples

The current examples tree has been provided; inspect flags before executing:

```bash
find examples -maxdepth 2 -type f -name '*.py' | sort
```

For an individual script, inspect its documented CLI options first:

```bash
PYTHONPATH=src uv run --no-sync python examples/video_recording.py --help
```

Do not run any script that may open a physical actuator connection until its behavior has been reviewed and explicitly authorized.

## Current example inventory (filenames verified; behavior inferred from names)

The following files exist in the user-provided listing. Descriptions are **tentative** until their source is reviewed; listing a file does not prove hardware operation or CLI support.

| Area | Example files |
| --- | --- |
| **Physical/manual control candidates — inspect before use** | `dual_arm_control.py`, `complete_workstation.py`, `workstation_motion.py`, `gradio_workstation.py` |
| **Video capture** | `video_recording.py` |
| **Live leader input / diagnostics** | `leader_live.py`, `leader_diagnostic.py`, `move_leader.py`, `clutch_tracking.py`, `clutch_table.py` |
| **Leader demonstrations / playback** | `leader_box.py`, `leader_pick_place.py`, `replay_leaders.py` |
| **Simulation / visualization** | `initialize_simulation.py`, `visual_simulation.py`, `dual_station.py`, `dual_pose.py`, `virtual_pick_place.py`, `workstation_preview.py` |
| **Ready poses / geometry** | `mirrored_ready_pose.py`, `original_ready_pose.py`, `preview_mount_twist.py`, `tabletop_yaw.py`, `wrist_check.py` |
| **Trajectory / kinematics** | `cartesian_analysis.py`, `cartesian_trajectory.py`, `custom_kinematics.py`, `custom_planner.py`, `custom_policy.py` |
| **Safety / diagnostics / performance** | `rejection_recovery.py`, `workspace_diagnostics.py`, `workstation_collision_audit.py`, `workstation_recovery.py`, `performance_benchmark.py` |

### Quick command reference

```bash
cd ~/Desktop/Dev/dasl-rb5-main

# Discover exact video recording options
PYTHONPATH=src uv run --no-sync python examples/video_recording.py --help

# Discover manual simulation UI options
PYTHONPATH=src uv run --no-sync python examples/gradio_workstation.py --help

# Inspect physical-control candidates before executing any of them
rg -n 'rbpodo|CB06|movej|movel|servo|connect' examples src

# Inspect leader live and diagnostic options (access physical leaders)
PYTHONPATH=src uv run --no-sync python examples/leader_live.py --help
PYTHONPATH=src uv run --no-sync python examples/leader_diagnostic.py --help

# Regression tests
PYTHONPATH=src uv run --no-sync python -m pytest tests/ -q
```

**Hardware warning:** `--help` can still execute import-time or top-level code in poorly isolated scripts. Inspect scripts that might connect to physical hardware before running even their help commands.

## Practical runbook: manual control, physical followers, and video recording

> **CLI conventions:** The commands in this section are **templates**, not confirmed flags for the current checkout. Replace `<example_script>` with a filename from `examples/` and use `--help` to confirm the actual option names. Do not copy placeholder flags into a hardware run without checking the source. A physical-arm command must never be treated as read-only merely because its name contains `manual` or `demo`.

### 1. Discover the actual entry points and supported flags

```bash
cd ~/Desktop/Dev/dasl-rb5-main
find examples -maxdepth 2 -type f -name '*.py' | sort
rg -n 'ArgumentParser|add_argument|click.option|typer.Option|record|video|RBPodo|CB06|manual|follower' examples src
PYTHONPATH=src uv run --no-sync python examples/video_recording.py --help
```

Do not assume that `--mode` or`--record-video`; check the actual example code or `--help`.

### 2. Manual follower control — simulation first

**Goal:** Issue deliberate manual motions to the simulated RB5 follower arm(s), inspect the commanded versus actual pose, and verify safety limits before connecting hardware.

```bash
# ILLUSTRATIVE ONLY — map to flags shown by the actual script's --help
PYTHONPATH=src uv run --no-sync python examples/gradio_workstation.py --help
PYTHONPATH=src uv run --no-sync python examples/dual_arm_control.py --help
```

Check that the scene starts with the expected ready pose, that each arm can be commanded independently, and that a rejected target produces a visible diagnostic rather than an unexpected jump. If the current interface is Gradio, launch its verified entry point and use its browser controls; Gradio control is for **simulation only** unless the code has been explicitly reviewed otherwise.

### 3. Physical RB5-850 follower teleoperation — supervised hardware mode

**Actual entry point:** `python -m teleop` (not an `examples/*.py` script). The configuration is `configs/rb5_preferred_real.yaml`, and the external reference package must be on `PYTHONPATH`.

```bash
cd ~/Desktop/Dev/dasl-rb5-main

PYTHONPATH="src:external/rb5-lunchbox-packing" \
uv run --no-sync python -m teleop \
  --real \
  --no-gripper \
  --config configs/rb5_preferred_real.yaml
```

| Option | Meaning |
| --- | --- |
| `PYTHONPATH="src:external/rb5-lunchbox-packing"` | Exposes the local source and Taeuk's external reference package for imports. |
| `python -m teleop` | Invokes the teleoperation module. |
| `--real` | Selects the real-hardware execution path; **may actuate the physical arms**. |
| `--no-gripper` | Requests operation without gripper control. |
| `--config configs/rb5_preferred_real.yaml` | Loads the preferred real-hardware configuration. |

**Before running:** Have an authorized operator present; check both CB06 controller connections, the configuration's arm addresses and mapping, joint limits, speed limits, emergency stop, and workspace clearance. Do not run the real-hardware command as a harmless connectivity check. Verify stop/recovery behavior from the source and local lab procedure before enabling motion.

**Inspect supported flags and the configuration without moving the arms:**

```bash
PYTHONPATH="src:external/rb5-lunchbox-packing" \
uv run --no-sync python -m teleop --help

sed -n '1,240p' configs/rb5_preferred_real.yaml
```

The command above was supplied from the project's working workflow; exact controller behavior, leader-to-follower mapping, and whether a particular run succeeded must be confirmed from source and run logs. This is **distinct** from `examples/gradio_workstation.py`, which is for manual simulation control.

### 4. RB-Y1 leader → simulated follower (live shadowing)

**Goal:** Read physical RB-Y1 leader joints and clutch states while the RB5 follower moves **only in MuJoCo**. This is not physical follower teleoperation.

```bash
# Known example used during development; inspect --help before running
PYTHONPATH=src uv run --no-sync python examples/leader_live.py --help
PYTHONPATH=src uv run --no-sync python examples/leader_pick_place.py --help
# Run live mode only after verifying the supported flags and hardware behavior.
```

Confirm the right leader/arm mapping, clutch state, joint-angle validity, TCP targets, limit-recovery behavior, and whether any requested motion is held or clipped.

### 5. Cartesian analysis and trajectory inspection

**Actual example filenames:** `examples/cartesian_analysis.py` and `examples/cartesian_trajectory.py`.

Use these examples to investigate end-effector (TCP) motion in Cartesian space, alongside joint-space motion. In particular, compare requested, planned, and actual TCP coordinates when those values are available; inspect displacement, path length, speed, and tracking error to diagnose unexpected movement or limit-related holds. These are analysis workflows, **not commands to actuate physical follower arms** unless a source review proves otherwise.

```bash
cd ~/Desktop/Dev/dasl-rb5-main

# Inspect supported options first
PYTHONPATH=src uv run --no-sync python examples/cartesian_analysis.py --help
PYTHONPATH=src uv run --no-sync python examples/cartesian_trajectory.py --help

# Inspect the example entry points and any required inputs
sed -n '1,220p' examples/cartesian_analysis.py
sed -n '1,220p' examples/cartesian_trajectory.py
```

If either script is written without an argument parser, `--help` may not be supported. Review its source before invoking it directly, then use the exact input/plot/output flags (if implemented). For reproducible results, record the input trajectory, coordinate frame, units (metres versus millimetres), sampling interval, and any collision or limit constraints. Do not interpret an error of zero as proof of collision-free or hardware-safe motion.

### 6. Record a demonstration video

**Goal:** Capture a reproducible video of manual control, live shadowing, or a supervised physical-follower demonstration. The recording should show the **on-screen viewer** where available, not only headless logs.

1. Start the **verified** example in the intended mode and confirm the viewer is visible.
2. Check the script's `--help` and source for video/recording flags, output directory, start/stop controls, and whether recording captures the viewer or a separate render stream.
3. If the example implements video options, use its **actual** flags. Use the actual file below to discover its flags:

```bash
# ILLUSTRATIVE ONLY — do not assume these options exist
# Actual recording example filename:
PYTHONPATH=src uv run --no-sync python examples/video_recording.py --help

# Find its supported recording arguments (not assumed):
rg -n 'add_argument|record|video|output|fps|start|stop' examples/video_recording.py

# After confirming that it is simulation-only and safe to launch:
# PYTHONPATH=src uv run --no-sync python examples/video_recording.py [SUPPORTED_FLAGS]
```

4. Start recording using the script's documented mechanism, perform a short demonstration, then stop recording **before closing** the application if the recorder needs to finalize the file.
5. Verify the file exists and plays:

```bash
ls -lh recordings/
# Replace with the actual output path
ffprobe recordings/manual_demo.mp4
```

If the example **does not** support built-in video capture, record the visible viewer with an external screen recorder instead; do not invent a `--record-video` capability. Keep video output separate from any leader-joint CSV recording, which is a different dataset.

### 6. Record and audit leader-arm telemetry

The leader diagnostic command below was used during development for **read-only** monitoring:

```bash
PYTHONPATH=src uv run --no-sync python -m \
  dasl_rb5_sim.inputs.leader_diagnostics \
  monitor --seconds 15 --csv /dev/null
```

For an actual dataset, replace `/dev/null` with a reviewed output path only after checking the current module's supported options and ensuring the desired recording mode. Audit timestamps, missing frames, and joint-angle limits before replaying any CSV.

### 7. Live diagnostics, viewer controls, and tests

Use the example's documented diagnostic or verbosity flags to inspect requested/planned/actual TCP coordinates, joint positions, path length, speed, and rejection reasons. Viewer shortcuts previously used include **`V`** (overhead camera) and **`F9`** (trajectory overlay); confirm current bindings.

```bash
PYTHONPATH=src uv run --no-sync python -m pytest tests/ -q
```

The latest reported run completed with **149 passed, 24 subtests passed**. That validates the test suite on that checkout, not physical-arm safety.

### Example documentation checklist

For every example, record its **real filename**, exact `--help` output, supported modes and flags, hardware requirements, expected viewer behavior, start/stop instructions, output paths, and whether the feature was tested in simulation or on physical hardware. Where a video is produced, link to a short sample clip and state whether it shows the viewer, camera feed, or both.

## Safety and operating modes

1. **Offline simulation:** no hardware connection; recommended default for development.
2. **Physical leader / simulated follower:** leader devices are read for telemetry; RB5 arms move only in MuJoCo.
3. **Read-only physical follower diagnostics:** connection to CB06/RBPodo should only query state, after explicit authorization and validation.
4. **Physical follower teleoperation:** `python -m teleop --real` is the identified hardware entry point. Use only under supervised, approved lab procedures; its successful actuation and safeguards have not been independently audited for this README.

The project has investigated hard/soft joint limits, inter-arm clearance, workstation restrictions, and recovery when a requested pose is rejected. Safety checks in simulation are **not** a substitute for hardware-rated safeguards.

## Known limitations and next steps

- Audit recorded CSVs for invalid follower joint angles and irregular timestamps before replay.
- Improve recovery when leader requests cross joint/workspace/clearance constraints.
- Validate coordinate frames, joint mapping, and home/ready poses for both arms.
- Confirm the precise upstream license, attribution, and code modifications.
- Verify the actual CB06/RBPodo integration and whether physical follower commands were tested; do not infer this from filenames.
- Reconcile example names and commands with the latest repository and add a short usage section for every script.

## Credits

- **Taeuk:** upstream/reference RB5 work and assets, subject to verification of exact files and license.
- **DASL RB5 simulation development:** dual-arm simulation, diagnostics, reusable tooling, leader-to-simulation integration, and tests developed in this project.

## Live dual-RB5 digital twin

Real-time visualization of both physical RB5-850 follower arms
using measured encoder positions from their CB06 controllers.

### Capabilities

- Independent connections to both CB06 controllers.
- Live visualization of all 12 follower joints.
- Approximately 50 Hz telemetry reception.
- Support for Real and Simulation controller modes.
- Last valid pose retained during telemetry failures.
- Read-only operation without physical movement commands.
- Calibrated workstation with connector-down mounting.

### Physical workstation dimensions

| Parameter | Measurement |
|---|---:|
| Table height | 32 in / 812.8 mm |
| Table width | 40 in / 1016 mm |
| Table depth | 51 in / 1295.4 mm |
| RB5 mounting height | 64 in / 1625.6 mm |
| RB5 mounting-face separation | 9.3 in / 236.22 mm |
| Vertical support height | 29 in / 736.6 mm |
| Vertical support spacing | 4.4 in / 111.76 mm |
| Mounting plate | 6 x 6 x 0.5 in |

### Implementation

- Calibrated scene: `src/dasl_rb5_sim/scenes/dasl_workstation.py`
- Dual follower viewer: `examples/dual_physical_viewer.py`
- Calibrated digital twin: `examples/dasl_digital_twin.py`

### Controller addresses

| Device | IP |
|---|---|
| Left RB5 | 10.0.2.6 |
| Right RB5 | 10.0.2.7 |

### Running the digital twin

    PYTHONPATH=src uv run --no-sync python examples/dasl_digital_twin.py

Press Ctrl+C to exit.

Some extrusion and leader station dimensions remain estimated.
The digital twin is read-only and has not been validated as a
physical collision-prevention system.
