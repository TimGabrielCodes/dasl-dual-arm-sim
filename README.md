# DASL Dual RB5 Physical Teleoperation

Physical dual-arm teleoperation using the RB-Y1 leader arms,
two Rainbow Robotics RB5-850 followers and MuJoCo collision
validation.

The system supports automatic ready positioning, simultaneous
dual-arm teleoperation and standalone Dynamixel gripper control.

## Current working configuration

| Component | Configuration |
|---|---|
| Branch | Dasl-arms-real |
| Operating system | Ubuntu |
| Python | 3.12 |
| Package manager | uv |
| Leader | RB-Y1 dual seven-joint leader |
| Left follower | RB5-850, CB06, 10.0.2.6 |
| Right follower | RB5-850, CB06, 10.0.2.7 |
| Leader port | /dev/rby1_leader_arm |
| Dynamixel baud | 2,000,000 |
| Default ready profile | Tim |
| Collision checking | Native C++ MuJoCo geometry |
| Workspace | Expanded |
| Control frequency | 50 Hz |
| Dual dispatch | Paired with serial fallback |
| Dual send gap | 50 ms |
| Gripper | MX-106 Protocol 2.0, ID 20 |
| Left trigger | ID 129 |

## 1. First-time installation

Install Git, uv and a C++17-capable compiler before proceeding.

```bash
mkdir -p "$HOME/Desktop/Dev"
cd "$HOME/Desktop/Dev"

git clone --branch Dasl-arms-real --recurse-submodules \
    https://github.com/TimGabrielCodes/dasl-dual-arm-sim.git \
    dasl-arms-real

cd dasl-arms-real

git submodule update --init --recursive

uv sync --locked --dev --python 3.12
```

The two upstream submodules are required.

- external/rb5-lunchbox-packing
- external/rbpodo_ros2

Keep the pinned submodule revisions unchanged.

## 2. Updating an existing installation

Save any local work before updating.

```bash
bash <<'UPDATE'
set -euo pipefail

cd "$HOME/Desktop/Dev/dasl-arms-real"

if [ -n "$(git status --porcelain)" ]; then
    echo "Local changes detected. Save them before updating."
    exit 1
fi

git fetch origin
git switch Dasl-arms-real
git pull --ff-only origin Dasl-arms-real
git submodule update --init --recursive

uv sync --locked --dev --python 3.12
UPDATE
```

## 3. Build the native collision checker

Run this after installation or after updating the native source.

```bash
cd "$HOME/Desktop/Dev/dasl-arms-real"

PYTHONPATH=src:examples uv run --no-sync python \
    -m dasl_rb5_sim.safety.native_geometry
```

The native geometry implementation is located in
`src/dasl_rb5_sim/safety/native_geometry.cpp`.

The compiled library is cached locally.

## 4. Offline regression tests

These tests do not require physical robot movement.

```bash
cd "$HOME/Desktop/Dev/dasl-arms-real"

DASL_TEST_NATIVE=1 PYTHONPATH=src:examples uv run --no-sync python \
    examples/direct_rb5_teleop.py --regression
```

Run the native geometry regression separately.

```bash
cd "$HOME/Desktop/Dev/dasl-arms-real"

PYTHONPATH=src:examples uv run --no-sync python \
    examples/direct_rb5_teleop.py \
    --geometry-regression \
    --native-geometry
```

Both tests must complete successfully before commissioning.

## 5. Hardware preparation

Before starting physical teleoperation, verify the following.

- Both RB5 controllers are initialized and idle.
- Both controller IP addresses are reachable.
- The leader is connected through /dev/rby1_leader_arm.
- Both clutch buttons are released.
- The workstation matches the configured collision geometry.
- The robot workspaces are clear.
- An operator has immediate access to the emergency stop.
- Dynamixel Wizard and other serial control programs are closed.

Check connectivity.

```bash
ls -l /dev/rby1_leader_arm

ping -c 3 10.0.2.6

ping -c 3 10.0.2.7
```

### Important workstation limitation

The automatic ready-positioning configuration currently assumes
the supporting frame is installed and the physical tabletop is absent.

The name `tabletop_ready` identifies the target joint configuration.

Do not use this bare-frame startup configuration after installing
the tabletop until the collision model and paths are revalidated.

## 6. Read-only ready-pose validation

Run this first during each setup or after changing the workstation.

```bash
cd "$HOME/Desktop/Dev/dasl-arms-real"

PYTHONPATH=src:examples uv run --no-sync python \
    -u examples/direct_rb5_teleop.py --ready
```

This checks the current follower positions and the sampled
ready-positioning paths without requesting physical transmission.

Expected completion message:

```text
Read-only validation complete
```

Resolve any reported fault before proceeding.

## 7. MAIN LAUNCH COMMAND — Dual-arm physical teleoperation

This is the normal launch command for the DASL demonstration.

**This command can move both physical robots.**

```bash
cd "$HOME/Desktop/Dev/dasl-arms-real"

PYTHONPATH=src:examples uv run --no-sync python \
    -u examples/direct_rb5_teleop.py --ready --transmit
```

The launcher automatically selects the following configuration.

- Tim motion profile
- Both RB5 followers
- Automatic ready-pose verification
- Expanded Cartesian workspace
- Native C++ collision checking
- Paired physical dispatch
- 50 ms dual send-gap setting
- Configured joint and Cartesian limits

No additional motion-profile flags are required.

### Startup sequence

1. Read the current positions of both followers.
2. Validate the initial configuration.
3. Validate the sequential ready-positioning paths.
4. Request `MOVE` if positioning is necessary.
5. Position the left arm if required.
6. Verify its position and settling.
7. Position the right arm if required.
8. Verify both final positions.
9. Perform the teleoperation arming checks.
10. Request `ARM` before physical teleoperation.

An arm already within the configured ready tolerance is skipped.

Declining ARM leaves any completed ready-positioning movement in place.

### Operator controls

- Hold the left clutch to control the left follower.
- Hold the right clutch to control the right follower.
- Hold both clutches for simultaneous movement.
- Release the clutches to stop requesting motion.
- Press Ctrl+C for normal shutdown.

Confirm that the selected physical stops are acknowledged and the
followers return to idle before leaving the workstation.

Use the physical emergency stop when immediate intervention is required.

## 8. Standalone left gripper

The standalone gripper uses Taeuk's GripperWorker adapted for
the shared RB-Y1 Dynamixel bus.

| Parameter | Value |
|---|---|
| Motor | MX-106 Protocol 2.0 |
| Motor ID | 20 |
| Trigger | Left |
| Trigger ID | 129 |
| Baud rate | 2,000,000 |
| Open position | 2244 ticks |
| Closed position | 4055 ticks |
| Serial port | /dev/rby1_leader_arm |

The gripper and leader arms share the same U2D2 adapter.

**Stop the arm teleoperation process and close Dynamixel Wizard
before running the standalone gripper controller.**

Keep hands clear of the jaws and test with an empty gripper.

```bash
cd "$HOME/Desktop/Dev/dasl-arms-real"

PYTHONPATH=src:examples uv run --no-sync python \
    -u examples/trigger_20.py
```

### Gripper operation

1. Release the left trigger.
2. Confirm the detected gripper position.
3. Type `GRIP` to enable the gripper.
4. Slowly pull the left trigger to the displayed catch value.
5. Wait for the following-mode confirmation.
6. Pull the trigger to open the gripper.
7. Release the trigger to close the gripper.
8. Press Ctrl+C to terminate.

Verify the shutdown result.

```text
Shutdown (torque, mode): (0, 3)
```

The standalone gripper controller does not command either RB5 arm.

Simultaneous arm and gripper operation has not yet been integrated.

## 9. Configuration

The main configuration file is `configs/real.yaml`.

### Tim teleoperation profile

| Parameter | Value |
|---|---|
| Maximum TCP speed | 250 mm/s |
| Maximum tangential speed | 360 mm/s |
| Maximum acceleration | 2500 mm/s² |
| Joint speed caps | 75, 60, 60, 60, 60, 60 deg/s |
| Maximum target lead | 14.4 mm |
| Joint travel envelope | 60 degrees |
| Control period | 20 ms |
| Paired send gap | 50 ms |

### Automatic ready positioning

| Parameter | Value |
|---|---|
| Selected pose | tabletop_ready |
| Joint speed | 42 deg/s |
| Joint acceleration | 60 deg/s² |
| Position tolerance | 0.5 degrees |
| Settling time | 3 seconds |
| Timeout | 90 seconds |
| Movement order | Left then right |

Actual motion also depends on the controller's configured speed scaling.

## 10. Architecture

| Path | Responsibility |
|---|---|
| examples/direct_rb5_teleop.py | Main entry point |
| examples/trigger_20.py | Standalone gripper controller |
| configs/real.yaml | Operating configuration |
| src/dasl_rb5_sim/control/direct_rb5/ | Teleoperation runtime |
| src/dasl_rb5_sim/control/direct_rb5/ready_pose.py | Ready-positioning sequence |
| src/dasl_rb5_sim/control/direct_rb5/ready_path.py | Sampled path validation |
| src/dasl_rb5_sim/control/direct_rb5/ready_driver.py | Ready-positioning driver |
| src/dasl_rb5_sim/safety/native_geometry.cpp | Native geometry implementation |
| src/dasl_rb5_sim/safety/native_geometry.py | Native geometry interface |
| src/dasl_rb5_sim/validation/direct_rb5/ | Regression and performance tests |
| external/rb5-lunchbox-packing/ | Taeuk's upstream implementation |

## 11. Troubleshooting

### Leader port unavailable

```bash
ls -l /dev/serial/by-id/
ls -l /dev/rby1_leader_arm
```

Check the USB connection and local udev configuration.

### Native geometry compilation failure

```bash
g++ --version

cd "$HOME/Desktop/Dev/dasl-arms-real"

PYTHONPATH=src:examples uv run --no-sync python \
    -m dasl_rb5_sim.safety.native_geometry
```

### Consecutive late send-gap cycles

Verify that the main launch command was used and that paired
dispatch and native geometry are selected.

Inspect the timing diagnostics and system load before restarting.

Keep the timing watchdog enabled.

### Collision or ready-positioning failure

Inspect the reported geometry, physical workstation and controller
state before attempting another launch.

Do not bypass collision checks or controller faults.

### Additional command-line options

```bash
cd "$HOME/Desktop/Dev/dasl-arms-real"

PYTHONPATH=src:examples uv run --no-sync python \
    examples/direct_rb5_teleop.py --help
```

## 12. Development status

| Capability | Status |
|---|---|
| Dual-arm teleoperation | Implemented |
| Tim motion profile | Implemented |
| Expanded workspace | Implemented |
| Native C++ geometry | Implemented |
| Paired dispatch | Implemented |
| Automatic ready positioning | Implemented |
| Standalone left gripper | Physically tested |
| Combined arm and gripper control | Pending integration |
| Right gripper | Pending commissioning |

Run the offline and read-only checks on every new workstation
before physical operation.
