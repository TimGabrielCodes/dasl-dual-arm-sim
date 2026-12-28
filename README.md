# DASL · Single-arm RB5 teleoperation

Connect both RB5-850 followers and the RB-Y1 leaders. Both CB06 controllers supply telemetry. Only the selected follower can receive commands. The application rejects `both`.

| Follower | Controller | TCP offset (mm) |
|---|---|---|
| Left | 10.0.2.6 | 0, −187, −40 |
| Right | 10.0.2.7 | 0, 0, 0 |

## Setup

Use Ubuntu, Python 3.12, uv and a readable/writable `/dev/rby1_leader_arm` device. Use the DASL connector-down mounting and verify the tool offsets above.

```bash
git clone --recurse-submodules --branch feature/single-arm-physical-teleop \
  https://github.com/TimGabrielCodes/dasl-dual-arm-sim.git dasl-single
cd dasl-single
uv sync --frozen --python 3.12
```

## Run one arm

Start with a dry run. Change `left` to `right` to select the other side. These settings apply to one invocation.

```bash
env -u DASL_LATE_RECOVERY -u DASL_TIMING_POLICY \
  DASL_ARM=left DASL_DRY_RUN=1 \
  DASL_SPEED_MM_S=20 DASL_ACCEL_MM_S2=100 DASL_JOINT_SPEED_DEG_S=20 \
  DASL_TRAVEL_MM=25 DASL_JOINT_TRAVEL_DEG=20 DASL_LEAD_MM=2 \
  .venv/bin/python examples/dual_cb06_cartesian_async.py
```

Dry run is the default. It reads both controllers without opening a command connection. Confirm the selected follower, mode and pendant poses before typing `ARM`.

**Live motion** requires an explicit `DASL_ARM` and `DASL_DRY_RUN=0`. This opens the selected command connection at startup. Use only under the lab's supervised commissioning procedure with a safeguarded cell, verified stop controls and an operator at the E-stop.

Hold the selected clutch to follow. Release it to request a stop. The other clutch aborts the session. Use Ctrl+C to exit. If motion is unexpected or fails to stop, use the E-stop. Check live shutdown for `stop_ack=True`, `idle=True` and `errors=[]`.
