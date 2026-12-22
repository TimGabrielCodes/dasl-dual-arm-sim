# DASL RB5 dual-arm digital twin

MuJoCo visualization of two RB5-850 followers and RB-Y1 leaders. The offline
snapshot displays one recorded left-arm pose and a simulated right-arm pose.
The read-only viewer receives encoder angles. The controller clock remains
unverified. This milestone does not implement physical follower motion.

## Dependencies

Use Ubuntu, Python 3.12 and uv. Each private repository requires separate
read access. Clone the simulator and its pinned dependencies together.

```bash
git clone --branch feature/extensible-collision-monitoring --recurse-submodules https://github.com/TimGabrielCodes/dasl-dual-arm-sim.git dasl-rb5-sim
cd dasl-rb5-sim
```

After pulling changes, run `git submodule update --init --recursive`.

- [sunuk00/rb5-lunchbox-packing](https://github.com/sunuk00/rb5-lunchbox-packing/tree/bbb75b9669a31c2afcfcd36958b9b2dee23e895c) at `bbb75b9669a3`
- [RainbowRobotics/rbpodo_ros2](https://github.com/RainbowRobotics/rbpodo_ros2/tree/5e8294a985e7ce5e20e70564c2681130afc5f502) at `5e8294a985e7`

Taeuk Sun's teleoperation package, configuration and leader URDF come from
the first project. Rainbow Robotics supplies the RB5-850E XML and meshes.
The simulator looks under `external/` first, then beside the simulator checkout.
Set `DASL_TELEOP_ROOT`, `DASL_LEADER_URDF` or `DASL_RB5_XML` for custom
paths. Keep the XML's mesh files in their expected locations.

## Offline quick start

Run from this repository's root with a graphical desktop for the viewer.

```bash
uv sync --frozen
PYTHONPATH=src uv run --no-sync python tests/test_mount_trial.py -v
PYTHONPATH=src uv run --no-sync python tests/test_connector_down.py -v
PYTHONPATH=src uv run --no-sync python -m dasl_rb5_sim.hardware.physical_telemetry_viewer --mount connector-down --snapshot
```

Press V for the overhead view. The connector-down mounting and reset poses
are simulation assumptions. For synthetic telemetry, run the following.

```bash
PYTHONPATH=src uv run --no-sync python -m dasl_rb5_sim.hardware.mock_telemetry_viewer --mount connector-down
```

The package is in [src/dasl_rb5_sim](src/dasl_rb5_sim). See [examples](examples)
and [tests](tests). Earlier demonstrations are under [legacy](legacy).
