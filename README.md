# DASL · Dual RB5 physical teleoperation

One RB-Y1 leader pair, two RB5-850 followers. The left and right CB06 controllers
use `10.0.2.6` and `10.0.2.7`. Connect both and verify `/dev/rby1_leader_arm`.

## Setup and dry run

From this branch on Ubuntu, use Python 3.12 and uv. The dry run reads both controllers.

```bash
git submodule update --init
uv sync --locked --dev
export DASL_ARM=both DASL_SPEED_MM_S=20 DASL_ACCEL_MM_S2=100 DASL_JOINT_SPEED_DEG_S=20
export DASL_TRAVEL_MM=25 DASL_JOINT_TRAVEL_DEG=20 DASL_LEAD_MM=2
export DASL_WORKSPACE=commissioning DASL_LATE_RECOVERY=0 DASL_TIMING_POLICY=our_20ms_budget
DASL_ARM=both DASL_DRY_RUN=1 .venv/bin/python examples/dual_cb06_cartesian_async.py
```

## Supervised live operation

Use the same shell and settings. Only run with lab clearance, a safeguarded cell,
verified pendant poses and an operator at the E-stop. **This enables both robots.**

```bash
DASL_ARM=both DASL_DRY_RUN=0 .venv/bin/python examples/dual_cb06_cartesian_async.py --commission-dual
```

Verify the live dual banner before typing `ARM`. Each clutch controls its own arm.
Release to stop. Use Ctrl+C to exit and verify both stop acknowledgements and idle states.
Stop on faults, unexpected motion or a missed deadline. Follow the lab emergency procedure
if stopping is unconfirmed. Left-only mode has a separate live default.
