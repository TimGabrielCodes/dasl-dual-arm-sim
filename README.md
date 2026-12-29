# DASL — direct dual RB5 teleoperation

Control two RB5-850 followers with the physical RB-Y1 leader pair, using
Taeuk Sun's upstream Cartesian planner, kinematics, safety limits and RB5
command interface. The direct entry point is
[`examples/direct_rb5_teleop.py`](examples/direct_rb5_teleop.py).

**Release status:** ready for offline regression and supervised commissioning.
The planner and mocked lifecycle regressions passed, and the actual installed
headless geometry check passed at previously recorded poses on the lab PC.
This updated controller revision has passed offline validation but has not
yet been tested with live physical transmission. Offline tests do not
constitute physical commissioning or a safety rating.

## 1. Architecture and hardware

| Component | Configuration |
|---|---|
| Leader | RB-Y1 dual 7-joint leader, `/dev/rby1_leader_arm` |
| Left follower | RB5-850 / CB06, `10.0.2.6` |
| Right follower | RB5-850 / CB06, `10.0.2.7` |
| Control cycle | Nominal 50 Hz; Taeuk-configured 30 ms late-send threshold |
| Motion | Cartesian translation, with orientation captured at clutch engagement |
| Mounting | Existing DASL connector-down rotations; `configs/direct_rb5_mounts.json` |
| Software | Ubuntu, Python 3.12, uv, pinned repository dependencies |

No simulator viewer, physics stepping, simulated follower control, or
automatic ready-pose motion is part of this script. Upstream configuration
and existing simulation code are unchanged. MuJoCo is used **only for headless
geometry distance checks** when requested in read-only mode or required in
physical mode. The existing model and sampled clearance thresholds are reused.

The default transport records planned targets in memory; it does not issue
follower motion commands. Physical commands require an explicit `--transmit`
flag, Taeuk settings, and operator confirmation.

## 2. Installation (Joel)

After these files are committed to the shared branch, clone it (GitHub access
to the private repository is required):

```bash
cd ~/Desktop/Dev
git clone --branch feature/dual-arm-physical-teleop --recurse-submodules \
  https://github.com/TimGabrielCodes/dasl-dual-arm-sim.git dasl-rb5-joel
cd dasl-rb5-joel

git submodule update --init --recursive
uv sync --locked --dev --python 3.12
```

For an existing checkout, enter that checkout, inspect `git status`, and
update the branch with `git pull --ff-only` only if the working tree is clean.
Do not overwrite a collaborator's local changes.

In **each new terminal**, from the repository root:

```bash
export PYTHONPATH=src:examples
PY=.venv/bin/python
SCRIPT=examples/direct_rb5_teleop.py

# Clear legacy planner overrides so the examples use documented defaults.
unset DASL_ARM DASL_SPEED_MM_S DASL_ACCEL_MM_S2 DASL_JOINT_SPEED_DEG_S
unset DASL_TRAVEL_MM DASL_JOINT_TRAVEL_DEG DASL_LEAD_MM
```

The lab PC can reuse its existing Python environment instead, if it contains
the same locked dependencies:

```bash
PY=~/Desktop/Dev/dasl-rb5-main/.venv/bin/python
```

Verify dependencies and files without opening hardware:

```bash
"$PY" -c 'import numpy, mujoco, rbpodo, dynamixel_sdk, yaml; print("Dependencies OK")'
test -f external/rb5-lunchbox-packing/configs/real.yaml
test -f external/rb5-lunchbox-packing/configs/robot.yaml
test -f configs/direct_rb5_mounts.json
"$PY" "$SCRIPT" --help
```

Keep the submodule revisions pinned. The default asset paths use both
`external/rb5-lunchbox-packing` and `external/rbpodo_ros2`; their existing assets
are required for the geometry regression. Avoid stale overrides of
`DASL_TELEOP_ROOT`, `DASL_LEADER_URDF`, or `DASL_RB5_XML` from other projects.

The included mounting file reproduces the previously verified lab matrices,
rounded to their exact orthogonal values. It is installation-specific, not a
calibration for a different workstation. Confirm the installed hardware still
matches these transforms and the existing TCP/tool configuration before any
physical use. The headless guard also compares the base rotations with
`DASLWorkstation.rotation(side)`.

## 3. Operation modes

Two independent selectors determine the speed limits and which arm(s) may
produce targets. The workspace selector is separate from the speed profile.

### Speed profiles

| Requested planner ceiling | `--profile commissioning` | `--profile taeuk` |
|---|---:|---:|
| Radial/vertical TCP speed | 20 mm/s | 250 mm/s* |
| Tangential TCP speed | 20 mm/s | 360 mm/s* |
| Acceleration | 100 mm/s² | 2500 mm/s²* |
| Joint speed (J1…J6) | 20 deg/s uniform | 75, 60, 60, 60, 60, 60 deg/s* |
| Lead ceiling | 2 mm | 14.4 mm* |
| Joint travel from startup | 20 deg | 20 deg |
| Control frequency | 50 Hz | 50 Hz |

* Taeuk values are the previously observed upstream profile. The code reads the
actual local `external/rb5-lunchbox-packing/configs/real.yaml` and `robot.yaml`
at runtime. The startup banner is authoritative for the selected effective
limits. Requested caps are not guarantees of measured velocity; the planner,
joint limits, workspace, tracking and controller constraints can reduce speed.
The commissioning profile is the default. Physical admission ceilings can
be lower than either profile. Do not interpret the upstream profile as an
automatic approval to run these speeds on this cell.

### Arm selection

| Flag | Behavior |
|---|---|
| `--arm left` | Left clutch and left follower selected; right follower monitored |
| `--arm right` | Right clutch and right follower selected; left follower monitored |
| `--arm both` | Either clutch can act independently; both may engage together |

Both controllers must be available and monitored in every live mode, including
single-arm mode. Pressing an unselected clutch causes a fault. The script
requires clutch release before engagement; disengagement requests that
selected stream to stop. No stream is automatically restarted after a fault.

### Workspace

- `--workspace rectangular`: existing DASL world-frame box centered on each
  follower's startup TCP, with X/Y/Z half-widths 150/150/50 mm (total
  300 × 300 × 100 mm). No additional 25 mm spherical cap. The startup joint
  travel limits and clearance checks still apply.
- `--workspace commissioning`: retains the previous Cartesian sphere, with a
  maximum radius of 25 mm, inside the existing box. Use `--travel` to lower
  the radius. A legacy `DASL_TRAVEL_MM` value selects this mode if the
  workspace is omitted; unset it for rectangular mode.

Live mode defaults to rectangular, unless a legacy travel override is present.
Benchmarks default to the commissioning sphere for backwards comparison.
Use an explicit workspace flag in all commissioning and handoff commands.

## 4. Offline testing — no leader or motor connection required

Run the actual scripted regression suite:

```bash
"$PY" "$SCRIPT" --regression
```

Expected: 64 tests pass. This exercises the upstream planner, integrated
loop, workspace behavior, mocked physical admission, and fault/stop lifecycle.
The standard unittest wrapper also exists:

```bash
"$PY" -m unittest discover -s tests -p 'test_direct_rb5.py' -v
```

### Five-speed reduced-profile benchmark

```bash
"$PY" "$SCRIPT" --profile commissioning --arm both \
  --workspace rectangular --benchmark \
  --benchmark-speeds 4 8 12 16 20 --benchmark-cycles 200
```

### Five-speed Taeuk benchmark

```bash
"$PY" "$SCRIPT" --profile taeuk --arm both \
  --workspace rectangular --benchmark --benchmark-cycles 200
```

The five default speeds are 20%, 40%, 60%, 80%, 100% of the requested radial
cap. For Taeuk benchmark sweeps the tangential cap scales proportionally.
Change `--arm both` to `--arm left` or `--arm right` for independent timing.
These tests model feedback using the kinematics and synthetic leader samples;
they do not include real controller I/O or the live geometry gate. A pass
does not establish end-to-end physical timing or safety.

### Actual headless geometry regression

```bash
"$PY" "$SCRIPT" --geometry-regression
```

This builds the existing collision model once and checks recorded lab joint
poses and small sampled joint sweeps. It has no motor or serial I/O. Expected
on the unchanged workstation: 318 pairs and measured-state clearance pass.

Recorded lab-PC results:

| Dual joint sweep | Median | P95 | Maximum |
|---|---:|---:|---:|
| 0.05 deg | 2.248 ms | 2.422 ms | 2.479 ms |
| 0.20 deg | 4.474 ms | 5.081 ms | 5.842 ms |
| 0.50 deg | 6.410 ms | 9.296 ms | 9.546 ms |

All three tested sweeps passed at the recorded poses. The measurements do
not cover the full workspace or arbitrary motion and do not guarantee that
the combined planner, geometry and physical I/O will meet the configured send-gap threshold.

## 5. Live read-only operation (commands disabled)

Connect the RB-Y1 and both CB06 telemetry channels using the lab-approved
network and serial setup. Verify the assigned interfaces:

```bash
ls -l /dev/rby1_leader_arm
ip -brief address
```

Use the existing lab setup for leader-device permissions and the controller
network; do not change the controller configuration merely to make a test pass.

### Reduced speed — all three arm selections

```bash
"$PY" "$SCRIPT" --profile commissioning --arm left  --workspace rectangular
"$PY" "$SCRIPT" --profile commissioning --arm right --workspace rectangular
"$PY" "$SCRIPT" --profile commissioning --arm both  --workspace rectangular
```

### Taeuk profile — all three arm selections

```bash
"$PY" "$SCRIPT" --profile taeuk --arm left  --workspace rectangular
"$PY" "$SCRIPT" --profile taeuk --arm right --workspace rectangular
"$PY" "$SCRIPT" --profile taeuk --arm both  --workspace rectangular
```

Run one command at a time. Read-only operation should show
`Transmission: DISABLED (recording only)`. There is no simulated follower
and the actual robots will not move in response to the software's targets.

Use the following read-only option to include the same headless clearance
gate as physical operation:

```bash
"$PY" "$SCRIPT" --profile commissioning --arm both \
  --workspace rectangular --check-clearance --debug-hz 5
```

Do not mistake `ACCEPTED (planner only)` or `CHECKED (sampled model)` for a
physical motion acknowledgement. With stationary followers the target lead
and frozen feedback may limit or reject proposals; that is expected.
Exit with Ctrl+C. Verify the physical submission count is zero.

## 6. Physical teleoperation

Physical transmission uses Taeuk settings and MuJoCo clearance.
No separate approval JSON file is required.

The physical motion path has not yet been validated on hardware.
Confirm controller state, starting poses, clear workspace, and
physical stop readiness before transmission.

### Timing and late-cycle handling

Physical operation retains Taeuk's nominal 50 Hz control frequency.
The send-gap threshold and consecutive late-cycle limit are read directly
from the upstream configuration:

- `servo.period_s`: 0.02 seconds
- `safety.max_gap_s`: 0.03 seconds
- `safety.max_late_cycles`: 3

Late-cycle recovery retains previously submitted targets and revalidates
the resulting motion against fresh feedback and the geometry model.
The third consecutive late cycle requests a coordinated stop.

The offline recording benchmark retains its strict 20 ms budget for
performance comparison.

### Read-only launch

    uv run --no-sync python examples/direct_rb5_teleop.py --profile taeuk --arm both --workspace rectangular --check-clearance

### Physical launch: left

    uv run --no-sync python examples/direct_rb5_teleop.py --transmit --profile taeuk --arm left --workspace rectangular

### Physical launch: right

    uv run --no-sync python examples/direct_rb5_teleop.py --transmit --profile taeuk --arm right --workspace rectangular

### Physical launch: both

    uv run --no-sync python examples/direct_rb5_teleop.py --transmit --profile taeuk --arm both --workspace rectangular

Physical transmission requires typing ARM at the operator confirmation.
The script does not request an approval JSON file.

Use read-only mode first. Verify both controller states and leader
mapping before testing controlled physical motion. Stop immediately
if unexpected movement or controller faults occur.

## 7. Speed tuning and CLI reference

Flags lower existing profile ceilings; they do not increase them. For example, to test a reduced configuration offline:

```bash
"$PY" "$SCRIPT" --profile commissioning --arm both \
  --workspace rectangular --speed 12 --accel 100 --joint-speed 20 \
  --benchmark --benchmark-cycles 200
```

In the Taeuk profile, `--speed` only lowers radial/vertical speed. Use
`--tangential-speed` as well to lower the tangent cap. Use either
`--joint-speed` or `--joint-speeds`, not both.

| CLI option | Meaning |
|---|---|
| `--profile commissioning\|taeuk` | Select reduced or upstream limits |
| `--arm left\|right\|both` | Select independently controlled followers |
| `--workspace rectangular\|commissioning` | Select box or legacy sphere |
| `--speed`, `--speed-mm-s` | Radial/vertical TCP ceiling, mm/s; uniform TCP ceiling in commissioning |
| `--tangential-speed` | Separate tangential ceiling, mm/s (Taeuk only) |
| `--accel`, `--accel-mm-s2` | Acceleration ceiling, mm/s² |
| `--joint-speed`, `--joint-speed-deg-s` | Uniform joint-speed ceiling, deg/s |
| `--joint-speeds J1 J2 J3 J4 J5 J6` | Per-joint ceilings, deg/s (Taeuk only) |
| `--lead`, `--lead-mm` | Target lead ceiling, mm; effective cap may be lower |
| `--joint-travel`, `--joint-travel-deg` | Joint travel from startup; max 20 deg |
| `--travel`, `--travel-mm` | Legacy sphere radius (max 25 mm); incompatible with rectangular mode |
| `--debug-hz` | Status output rate, greater than 0 and at most 5 Hz; default 5 |
| `--leader-port` | Leader serial path; default `/dev/rby1_leader_arm` |
| `--check-clearance` | Add actual geometry checks to read-only live operation; mandatory automatically in physical mode |
| `--regression` | Offline unit/integration regression |
| `--geometry-regression` | Offline actual-model recorded-pose test |
| `--benchmark` | Offline planner timing sweep |
| `--benchmark-speeds` | Exactly five distinct speed caps within the profile |
| `--benchmark-cycles` | Cycles per profile: 20–5000 (default 100) |
| `--transmit` | Explicit physical transport, not enabled by default |
| `--help` | Show current parser help |

`--regression`, `--geometry-regression`, `--benchmark` and `--transmit` are mutually
exclusive. Without any of them the script uses live input and memory-only
target recording.

CLI flags take precedence over supported environment variables. The
commissioning profile also accepts `DASL_SPEED_MM_S`, `DASL_ACCEL_MM_S2`,
`DASL_JOINT_SPEED_DEG_S`, `DASL_TRAVEL_MM`, `DASL_JOINT_TRAVEL_DEG` and
`DASL_LEAD_MM`. Use CLI flags for Taeuk overrides; `DASL_ARM` remains a fallback
for arm selection. A legacy travel environment variable affects workspace
selection. The legacy async script's `DASL_DRY_RUN`, `DASL_WORKSPACE`,
`DASL_TIMING_POLICY` and `--commission-dual` are not selectors for this direct
entry point.

## 8. Diagnostics and troubleshooting

The restored per-arm `[DIAG]` output includes:

| Field | Interpretation |
|---|---|
| `arm`, `side`, `mode`, `selection` | Active streams, follower, configured selection, monitored vs selected |
| `clutch` | Left and right clutch states |
| `measured_tcp`, `proposed_tcp` | Controller TCP and proposed target in the same follower base frame (mm) |
| `displacement_from_start` | Proposed target distance from startup TCP (mm), not the workspace test itself |
| `tracking` | Controller joint reference tracking error (deg) |
| `gate` | Planner-only acceptance, geometry-checked acceptance, SDK submission, monitor-only, fault, or n/a |
| `clearance` | Not evaluated, or sampled-model result; physical mode also checks Taeuk joint limits |
| `transmission` | Recording-only vs physical SDK submissions |
| `telemetry_age`, `cycle` | Feedback age and elapsed cycle time (ms) |
| `send_gap` | Interval between SDK submission starts for the arm (ms) |
| `late_cycles` | Consecutive late-cycle count; resets after an on-time cycle |
| `records` | Memory records or SDK submissions, depending on transport |

Release both clutches if a stream must stop; a physical stop is independently
verified via acknowledged stop and fresh idle samples. The shutdown summary
reports approved, rejected and transmitted submissions, worst cycle and
dropped diagnostic lines. An SDK submission is **not proof of execution**.

Common issues:

- **Leader missing**: verify the lab device symlink and serial adapter access.
  Offline regression and benchmark need no connection.
- **Upstream YAML/assets missing**: initialize both pinned submodules in the
  checkout and check the paths in section 2. Do not edit Taeuk's YAML as a fix.
- **Unexpected workspace**: clear `DASL_TRAVEL_MM` and supply
  `--workspace rectangular`; do not use `--travel` with the box.
- **Left/right-only mode faults on peer clutch**: release the unselected clutch.
- **No fresh paired feedback**: both CB06 telemetry endpoints must be healthy.
  Do not disable peer monitoring or increase freshness timeouts.
- **Clearance, joint, tracking or timing fault**: stop the test. Review the
  actual installation, configured limits and logs with the lab operator. Do not
  loosen clearance thresholds or override the configured timing policy to continue.
- **Stop not confirmed**: follow the independent physical stop procedure;
  do not restart until the responsible operator resolves the fault.

## 9. Source layout and verification record

- `examples/direct_rb5_teleop.py`: complete direct controller, profiles,
  read-only/mocked transports, physical admission, headless clearance,
  lifecycle, CLI, diagnostic output and regression fixtures.
- `tests/test_direct_rb5.py`: unittest discovery wrapper for the controller's
  regression tests.
- `configs/direct_rb5_mounts.json`: existing lab's validated leader and base
  mounting transforms, not an independent physical safety system.
- `external/rb5-lunchbox-packing`: upstream Taeuk code/configuration,
  unchanged.
- `src/dasl_rb5_sim/`: existing kinematics adapters, hardware telemetry,
  scene, workspace, and geometry safety implementations, unchanged.
- `examples/dual_cb06_cartesian_async.py`: legacy implementation; retained
  for historical comparison. Its flags and physical admission scheme differ.

### Latest offline validation

- 64 regression tests passed.
- MuJoCo geometry regression passed at the recorded poses (318 pairs).
- Five-speed Taeuk planner benchmark: zero late cycles and zero faults
  across 500 timed cycles.
- Existing diagnostic fields and default 5 Hz output retained.
- Added send-gap and consecutive late-cycle diagnostics.

The moving-feedback timing test used actual MuJoCo geometry, synthetic
controller feedback and mocked command transports.

| Arm selection | Cycles | P95 computation | Max computation | Max send gap | Late holds |
|---|---:|---:|---:|---:|---:|
| Left | 60 | 8.310 ms | 8.961 ms | 23.414 ms | 0 |
| Right | 60 | 7.279 ms | 7.702 ms | 21.664 ms | 0 |
| Both | 60 | 21.741 ms | 23.148 ms | 24.196 ms | 0 |

Physical servo commands sent during validation: zero.

These results establish offline behavior at the tested configurations,
not physical trajectories, real network latency, stop performance,
or complete physical safety coverage. Physical validation of this
revision remains an on-site commissioning task.
