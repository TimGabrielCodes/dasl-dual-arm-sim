# DASL Arms Real

Modular dual-arm physical teleoperation for two Rainbow Robotics RB5-850
followers controlled by an RB-Y1 dual-arm leader.

Developed at the Drones and Autonomous Systems Laboratory (DASL).

The controller extends Taeuk Sun's upstream RB5 teleoperation implementation
with independent and coordinated dual-arm operation, DASL workspace
constraints, headless collision monitoring, and dual-arm diagnostics.

## Release status

This branch refactors the previously working feature/dual-arm-robust
implementation without intentionally changing its motion policies.

The refactored revision has passed offline regression, configuration,
geometry, planner benchmark, and mocked paired-dispatch tests.

Physical validation of this exact refactored revision remains outstanding.

## Architecture

| Module | Responsibility |
|---|---|
| examples/direct_rb5_teleop.py | Backward-compatible entry point |
| control/direct_rb5/controller.py | Main dual-arm control loop |
| control/direct_rb5/planning.py | Motion planning and bounded targets |
| control/direct_rb5/transport.py | Recording and physical transport lifecycle |
| control/direct_rb5/telemetry.py | Controller feedback and freshness monitoring |
| control/direct_rb5/geometry.py | Headless MuJoCo clearance checks |
| control/direct_rb5/configuration.py | DASL YAML loading and validation |
| control/direct_rb5/profiles.py | Operating profiles and workspace selection |
| control/direct_rb5/runtime.py | Hardware initialization and session orchestration |
| control/direct_rb5/diagnostics.py | Nonblocking per-arm diagnostics |
| control/direct_rb5/cli.py | Command-line interface |
| control/direct_rb5/common.py | Shared constants and utilities |
| validation/direct_rb5/benchmarks.py | BenchmarkSuite |
| validation/direct_rb5/harness.py | Synthetic and mocked test harness |
| validation/direct_rb5/regression.py | Controller regression tests |
| validation/direct_rb5/configuration_tests.py | Configuration regression tests |

The control and validation packages are located under src/dasl_rb5_sim/.

## Hardware

| Component | Configuration |
|---|---|
| Leader | RB-Y1 dual seven-joint leader |
| Leader serial port | /dev/rby1_leader_arm |
| Left follower | RB5-850 / CB06, 10.0.2.6 |
| Right follower | RB5-850 / CB06, 10.0.2.7 |
| Nominal control frequency | 50 Hz |
| Nominal control period | 20 ms |
| Mounting | Existing DASL connector-down transforms |
| Environment | Ubuntu, Python 3.12, uv |

Both followers are monitored, including during single-arm operation.

## Installation

Clone the dedicated branch:

```bash
git clone --branch Dasl-arms-real --recurse-submodules \
    https://github.com/TimGabrielCodes/dasl-dual-arm-sim.git \
    dasl-arms-real

cd dasl-arms-real

git submodule update --init --recursive
uv sync --locked --dev --python 3.12
```

From the repository root:

```bash
export PYTHONPATH=src:examples
```

The existing upstream submodules remain required:

- external/rb5-lunchbox-packing
- external/rbpodo_ros2

Keep their pinned revisions unchanged.

## DASL configuration

The local configuration file is configs/real.yaml.

It centralizes:

- Operating speed profiles
- Acceleration and joint-speed ceilings
- Timing parameters
- Workspace dimensions
- Leader serial settings
- Follower controller addresses
- Mounting configuration references
- Diagnostic output frequency

Taeuk's original real.yaml and robot.yaml remain upstream references.
His planner, kinematics, leader filter, and configured joint limits are
retained.

Local motion profiles may lower existing ceilings but cannot exceed the
upstream limits enforced by the controller.

For this behavior-preserving refactor, timing, workspace, follower wiring,
and geometry settings are locked to the published baseline. Changes to
these parameters require separate implementation and validation.

### Speed profiles

| Parameter | Commissioning | Taeuk |
|---|---:|---:|
| Radial/vertical speed | 20 mm/s | 250 mm/s |
| Tangential speed | 20 mm/s | 360 mm/s |
| Acceleration | 100 mm/s² | 2500 mm/s² |
| J1 speed cap | 20 deg/s | 75 deg/s |
| J2-J6 speed caps | 20 deg/s | 60 deg/s |
| Target lead ceiling | 2 mm | 14.4 mm |
| Nominal frequency | 50 Hz | 50 Hz |

These are requested ceilings, not guaranteed physical velocities.

Command-line speed overrides remain supported within the configured caps.
The commissioning profile also retains its supported environment overrides.

### Workspace

The DASL workspace remains independent of the upstream motion profile.

The default rectangular mode uses startup-relative world-frame half-widths:

- X: 150 mm
- Y: 150 mm
- Z: 50 mm

The commissioning mode retains its Cartesian radius of at most 25 mm.

The existing expanded workspace candidate retains the following bounds:

| Axis | Lower | Upper |
|---|---:|---:|
| X | -1650 mm | 1650 mm |
| Y | -1300 mm | 150 mm |
| Z | -50 mm | 2550 mm |

Expanded mode requires the Taeuk profile and an explicit joint-travel
argument. Its configured maximum relative joint travel is 60 degrees.
The normal relative joint-travel maximum is 20 degrees.

These workspace bounds do not establish physically reachable or
collision-free motion throughout the whole volume.

### Timing

The physical control loop retains the existing 50 Hz nominal frequency.

- Nominal period: 20 ms
- Controller telemetry freshness limit: 50 ms
- Upstream send-gap threshold: 30 ms
- Consecutive late-cycle limit: 3
- Existing explicit dual-arm serial send-gap candidate: up to 60 ms
- Existing opt-in paired dispatch candidate: up to 50 ms
- Upstream individual submission limit: 30 ms

Paired dispatch remains opt-in, with the existing serial fallback.
The refactor does not introduce a higher physical control frequency.

## Offline validation

No robot or leader connection is required for these tests.

### Regression suite

```bash
PYTHONPATH=src:examples uv run --no-sync python \
    examples/direct_rb5_teleop.py --regression
```

Expected: 109 tests pass.

### Standard unittest discovery

```bash
PYTHONPATH=src:examples uv run --no-sync python \
    -m unittest discover -s tests -p 'test_direct_rb5*.py' -v
```

### Installed geometry regression

```bash
PYTHONPATH=src:examples uv run --no-sync python \
    examples/direct_rb5_teleop.py --geometry-regression
```

Expected: the existing 318 collision pairs and successful checks at the
recorded configurations.

### Taeuk planner benchmark

```bash
PYTHONPATH=src:examples uv run --no-sync python \
    examples/direct_rb5_teleop.py \
    --benchmark --profile taeuk --arm both \
    --workspace rectangular --benchmark-cycles 100
```

### Commissioning planner benchmark

```bash
PYTHONPATH=src:examples uv run --no-sync python \
    examples/direct_rb5_teleop.py \
    --benchmark --profile commissioning --arm both \
    --benchmark-cycles 100
```

Both benchmarks use synthetic feedback and recording transports.

## Live recording-only operation

Recording-only is the default. It reads controller and leader telemetry,
but does not transmit follower motion commands.

```bash
PYTHONPATH=src:examples uv run --no-sync python -u \
    examples/direct_rb5_teleop.py \
    --profile taeuk \
    --arm both \
    --workspace rectangular \
    --check-clearance
```

Arm selection supports left, right, and both.

Single-arm operation retains peer monitoring. The other arm's clutch
must remain released.

## Physical operation

The original physical entry point and launch arguments remain compatible
with feature/dual-arm-robust.

Physical transmission requires the explicit --transmit flag, the Taeuk
profile, the existing geometry and controller checks, and operator
confirmation.

Use the previously established lab launch configuration for the selected
arms and workspace. Review the effective startup configuration before
confirming physical operation.

No separate approval-envelope JSON file is required by this entry point.
The existing ARM confirmation and controller fault checks are retained.

The current revision must undergo supervised physical validation before
being treated as a replacement for the previous working branch.

## Diagnostics

Per-arm diagnostic output retains:

- Measured and proposed TCP
- Left and right clutch state
- Tracking error and telemetry age
- Motion gate and clearance status
- Planning and geometry computation times
- Geometry call count
- Feedback refresh time
- Send gap and consecutive late cycles
- Serial or paired dispatch mode
- Stream lifecycle phase
- Collision history
- Submission counters

The default diagnostics frequency remains 5 Hz.

A successful SDK submission does not prove that the commanded motion
was physically executed.

If a controller, collision, tracking, or timing fault occurs, investigate
the cause rather than bypassing the relevant check.

## Collision and geometry assets

The existing DASL collision model, mounting transforms, workspace
implementation, and pinned upstream assets are retained.

MuJoCo is used for headless geometry checks. No follower physics
simulation or viewer is required by the physical controller.

This refactor makes no changes to the existing collision model.

## Validation record

Recorded on December 30, 2026.

| Test | Result |
|---|---|
| Controller and configuration regression | 109/109 passed |
| Standard unittest discovery | 109/109 passed |
| Existing collision pairs | 318 |
| Paired mock integration | 30/30 cycles |
| Paired integration P95 | 6.963 ms |
| Paired integration maximum | 7.398 ms |
| Taeuk benchmark | Passed; zero late cycles and faults |
| Commissioning benchmark | Passed; zero late cycles and faults |
| Physical servo commands during validation | 0 |

Recorded geometry performance:

| Joint sweep | Median | P95 | Maximum |
|---|---:|---:|---:|
| 0.05 deg | 0.959 ms | 1.105 ms | 1.253 ms |
| 0.20 deg | 1.971 ms | 2.185 ms | 2.416 ms |
| 0.50 deg | 3.943 ms | 4.111 ms | 4.174 ms |

These results are offline measurements at the tested configurations.
They do not establish complete workspace coverage, physical stop
performance, physical network timing, or safety certification.

## Branch strategy

- feature/dual-arm-robust: previous working dual-arm implementation.
- Dasl-arms-real: modular controller and DASL configuration.

Future timing, frequency, and motion-quality experiments should be
validated independently of the structural refactor.
