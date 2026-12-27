# DASL RB5-850 Physical Teleoperation

Control the physical right Rainbow Robotics RB5-850 follower using the RB-Y1 leader arm.

## 1. Installation

Requires Ubuntu, Python 3.12 and uv.

```bash
git clone --recurse-submodules \
  -b feature/right-arm-physical-teleop \
  https://github.com/TimGabrielCodes/dasl-dual-arm-sim.git

cd dasl-dual-arm-sim
uv sync --python 3.12
```

## 2. Hardware connections

| Device | Address |
|---|---|
| Left RB5-850 | `10.0.2.6` |
| Right RB5-850 | `10.0.2.7` |
| RB-Y1 Leaders | `/dev/rby1_leader_arm` |

Connect both followers and the RB-Y1 leaders.
Both followers are monitored. Only the right follower is controlled.

## 3. Run

**Warning: Physical transmission is enabled on this branch.**

Use only on the commissioned DASL workstation, with an authorized operator, verified controller settings, a clear workspace and accessible emergency stop.

Review the [commissioning procedure](docs/right_arm_commissioning_procedure.md) before operation.

```bash
DASL_SPEED_MM_S=20 \
DASL_ACCEL_MM_S2=100 \
DASL_JOINT_SPEED_DEG_S=20 \
DASL_TRAVEL_MM=25 \
DASL_JOINT_TRAVEL_DEG=20 \
DASL_LEAD_MM=2 \
.venv/bin/python examples/dual_cb06_cartesian_async.py
```

## 4. Controls

| Input | Action |
|---|---|
| Right clutch held | Follow right leader |
| Right clutch released | Request motion stop |
| Left clutch | Abort session |
| Ctrl+C | Exit teleoperation |

Confirm controller idle state after stopping. Use the physical emergency stop for unexpected motion.

## Acknowledgements

Built on Taeuk's [RB5 teleoperation implementation](https://github.com/sunuk00/rb5-lunchbox-packing) and Rainbow Robotics RBPodo.
