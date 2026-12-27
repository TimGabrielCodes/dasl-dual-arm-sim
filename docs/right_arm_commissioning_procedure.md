# Supervised right-arm commissioning: procedure and blockers

Status: **software engineering phase concluded; development frozen. Prepared, not run.**
Open commissioning concerns are listed in section 1 (B1, B2, B3 and B5).
Transmission is **enabled** in the repository (`TRANSMIT_ENABLED = True`, approved by Tim for the
first supervised right-arm run), with `ACTIVE_ARMS = ("right",)`. Launching the physical script now
commands the right arm. Do not launch it without the operator at the E-stop and the stage-4 checks.

## 1. Blockers (in priority order)

### B1. Controller power-down event `[M0] Power Down Detected. Re-initialize the robot!` (right, UI 8.4.4)

Status: **unexplained. Handled separately by the lab, per your instruction. Must be resolved before hardware operation.**

What the code does (reviewed):

- The physical loop, the shadow and the readiness scripts make **no** call to
  `activate()`, `shutdown()`, `set_operation_mode()`, `set_speed_bar()`,
  `set_freedrive_mode()`, collision-setting, tool/payload or task-control methods.
- The physical loop constructs a command channel (`rb.Cobot`) only when transmission is
  enabled, and only for the right arm. With transmission disabled it opens only the
  read-only port-5001 channel.
- The command-path calls that are in use when transmitting are `enable/disable_waiting_ack`,
  `flush`, `move_servo_l`, `task_stop` (stop path) and `move_speed_j(0)` (normal end of
  servo mode). None of these switches controller mode or powers the arm.
- Taeuk's `teleop/__main__.py` calls `set_operation_mode(Real)` and `set_speed_bar` at
  start-up. Our physical loop does not call that path.
- The **legacy scripts** (`dual_cb06_first_motion.py`, `dual_cb06_leader_motion.py`,
  `dual_cb06_continuous_teleop.py`, `dual_cb06_cartesian_teleop.py`) construct `rb.Cobot`,
  call `move_j`, `task_stop` and `move_speed_j`. They were run on the hardware earlier in
  this project. The repository tests refuse to run them, but that does not explain
  an earlier event. **Whether any earlier legacy run coincided with the power event is
  unknown; I have no session logs of those runs.**

Documentation checked (rbpodo 0.16.14 stubs; Rainbow Robotics RB-series docs):

- rbpodo documents `activate()` as "turn on the power supply for the robot arm" and
  `shutdown()` as "turn off the power supply". Neither is called in our code.
- The docs do not contain the message `Power Down Detected`. The recovery steps in the
  Rainbow start guide are: control-box power on, release E-stop, Connect on the tablet,
  press **Control** (initializes the arm and releases the brakes), check LEDs, then
  Real Robot. The guide's causes for failed activation are E-stop/jog switch, cable
  seating, terminal-block short bars, and the fuse. Power loss and controller restart are
  not listed as causes on the pages read.
- rbpodo exposes `SD_POWER_STATE` and `SD_ARM_POWER` as system variables. Our telemetry
  reader does not read them. Reading them needs a port-5000 query, which needs your
  approval for this purpose.

Needed before any motion (no transmission):

1. Physical inspection by the operator: E-stop and jog switch state, the control-box
   cable and terminal-block short bars, the fuse, the 24 V supply.
2. Export the right controller's log (Rainbow log utility) covering the power-down
   events, including error-only and failure filters. Send to Rainbow support if the
   cause is not visible in the log.
3. With your approval, one read-only query of `SD_POWER_STATE`, `SD_ARM_POWER`,
   `SD_INIT_ERR`, `SD_INIT_STATE_INFO` and `SD_EMG_BUTTON_STATE` on port 5000 for the right
   arm, so the power state can be recorded. (This is a read; it opens the port-5000
   channel, so it is not part of the transmission-disabled run.)

### B2. Controller-side freshness is unresolved

Status: **blocks first motion.** The header time field at byte offset 4 stays constant
across 150 stationary frames per arm (raw bytes `0x7f91` / `0x7fa4`), and the joint and
TCP frames are identical at rest. The reader's 50 ms host-side age check bounds how
old the *received* data can be, but it cannot detect a controller that keeps sending
an identical, well-formed frame. Freshness can only be shown with motion, which is
not approved.

### B3. Stop and idle semantics are verified only with mocks

Status: **blocks first motion.** The stop acknowledgement, idle-state and shutdown paths
have been tested against mocked backends (17 scenarios, including ack failure and
idle timeout). The real controller's response to `task_stop`, `move_speed_j(0)` and the
idle state transitions has not been observed. This needs a supervised check at
the E-stop with the operator present.

### B4. Physical-vs-shadow differences

Status: **resolved for the physical loop.** The envelope, gate-input construction, leader
check and controller-fault reasons are now shared (`safety/cycle_gate.py`). The remaining
residual that matters is item 4 in [physical_vs_shadow_differences.md](physical_vs_shadow_differences.md):
the shadow does not evaluate the cross-arm interlock, because it reads only the right arm.
The physical loop evaluates it every cycle. It does not block the physical loop.

- **Operator visibility:** implemented. The physical loop shows 5 Hz status lines, prompt
  events and a shutdown summary (see *Operator diagnostics*). It does not print one line per
  approved command.

### B5. Intermittent servo-cycle timing failure (unresolved)

Status: **unresolved commissioning concern. Must be understood before first motion.**
A later supervised Stage 2 dry run ran 328 approvals with no deadline failure. That does not
explain the earlier stop.
The deadline protection operated as designed: the run stopped on a missed servo deadline.

Observed in a transmission-disabled run (after the dry-run progress fix):

- 189 approvals, 0 rejections, 0 transmissions, then a missed servo deadline at 33.70 ms
  (gate 30 ms; control period 20 ms).
- Failing cycle stage timings: before_plan 3.97 ms, plan 11.95 ms, validation 6.79 ms,
  preflight 22.72 ms.

Measurements in the mocked harness on the development machine (not the hardware):

- Planner about 2.2 ms per cycle, envelope and collision validation about 2.2 ms.
- Not reproduced at the hardware's stage costs. One mocked run stopped early and its
  error was not captured. Six later runs completed without a deadline failure.

Not established: the cause. Candidates are the planner's workspace-clamp path (pose-dependent),
operator-machine load or speed, and intermittent host stalls. The next evidence should come
from a supervised run, not from the mocked harness.

Rules until this is resolved:

- Do not increase the 30 ms gate or the control period, and do not disable or weaken any
  collision, workspace or timing check to clear this.
- A deadline stop is a valid stop. Record the full `timing` message, the machine load, and the
  run number. Do not restart a run that stopped on a deadline without the operator's review.

### Not blocking

- Planner rejection on the physical path was exercised with a forced rejection, not a
  real planner rejection. The latch behaviour is tested; the trigger is not.
- The commissioning profile comes from `DASL_*` environment variables. Set them
  explicitly for each run.

## 2. Procedure

Do not start a step until the previous step's check has passed and been recorded.

### Stage 0: before power-up

1. Confirm the cell is approved and the safeguards are in place.
2. Confirm the E-stop and jog switches are released and the terminal-block short bars
   are seated.
3. Check that `TRANSMIT_ENABLED = False` and `ACTIVE_ARMS = ("right",)` in
   `examples/dual_cb06_cartesian_async.py`:

   ```bash
   grep -n "TRANSMIT_ENABLED = \|ACTIVE_ARMS = " examples/dual_cb06_cartesian_async.py
   ```

4. Run the regression suite. It must pass with no failures:

   ```bash
   .venv/bin/python -m pytest -q tests
   ```

### Stage 1: controller recovery (operator at the pendant)

5. Power up the control box, wait for the default program screen.
6. Release the E-stop, Connect on the tablet, press **Control** on the right controller,
   and check that all LEDs are green.
7. If `[M0]` appears again, **stop**. Do not continue to Stage 2. Record the time and
   the controller log, and complete B1.

### Stage 2: transmission-disabled dry run (no motion)

8. Set the commissioning profile and run the physical loop with transmission disabled:

   ```bash
   DASL_SPEED_MM_S=15 DASL_ACCEL_MM_S2=100 DASL_JOINT_SPEED_DEG_S=10 \
   DASL_TRAVEL_MM=25 DASL_JOINT_TRAVEL_DEG=20 DASL_LEAD_MM=2 \
   .venv/bin/python examples/dual_cb06_cartesian_async.py
   ```

9. Type `ARM` only after confirming the actual pendant poses match the expected start.
10. Hold the right clutch and move the leader for a few seconds, then release. In dry run the
    encoder-progress check is skipped (nothing is transmitted, so no motion is expected).
    While the clutch
    is held, `[DIAG] arm=right ...` status lines appear at 5 Hz (see *Operator diagnostics*
    below). There is still **no line for each approved command**; approvals are only counted.
    Check that the status lines show `transmission=DISABLED (dry run)` and `gate=ACCEPTED`
    while moving, and that no `[DIAG] PROPOSAL REJECTED`, `TELEMETRY CYCLE FAILED`,
    `STOP NOT CONFIRMED` or `FAULT:` line appeared unless you expected it. The run must stay
    in `CARTESIAN TELEOP ACTIVE` while the clutch is held.
11. Press Ctrl+C. The run must end with `DRY RUN: no controller stop sent`, then a
    `[DIAG] SHUTDOWN SUMMARY` line, and no error. In dry run the summary must show
    `transmitted=0`. Record the `approved` and `rejected` counts; they should match what the
    operator saw during the hold.
12. **Stop** if any of these appear: `TELEMETRY CYCLE FAILED` more than once, `STOP NOT
    CONFIRMED`, `deadline` (see B5), `left arm is not enabled` (unless it follows a deliberate
    left-clutch press during the test, which is the expected interlock termination), or
    `watchdog latched`.

**Stage 2 result (supervised dry run, recorded):** passed. 328 approvals, 0 rejections,
0 transmissions, no deadline failure, right-clutch operation correct. The deliberate
left-clutch press ended the run through the expected interlock termination. Stage 2 is
complete; Stage 3 is next.

### Operator diagnostics (what the console shows)

The physical loop writes diagnostics on a background thread. The servo loop never waits for
them. Lines are queued, and if the queue is full a status line is dropped and counted.

- **Status (5 Hz, while the loop runs):** one `[DIAG] arm=... clutch: left=... right=... |
  measured_tcp=... proposed_tcp=... | displacement_from_start=... | tracking=... |
  gate=... | transmission=... | telemetry_age=... cycle=...` line. `gate` shows `ACCEPTED`
  or `REJECTED: <reasons>` for the last proposal. `displacement_from_start` is the proposed
  TCP's distance from the startup TCP, and `tracking` is the follower tracking error.
- **Prompt events (not rate-limited):** `[DIAG] PROPOSAL REJECTED (...)`, `[DIAG] telemetry
  failure: ...`, `[DIAG] FAULT: telemetry watchdog latched; run ends`, and
  `[DIAG] <side> latch cleared by clutch release`.
- **Shutdown summary (once, at exit):** `[DIAG] SHUTDOWN SUMMARY: approved=N rejected=N
  transmitted=N dropped_status_lines=N`. `dropped_status_lines` above 0 means the console
  fell behind. It does not mean a command was lost.

These lines are informational only. Stop conditions and safeguards are unchanged, and the
diagnostics never send commands or change a safety decision.

### Stage 3: live shadow (no transmission)

Status: **complete (supervised run recorded).** All displayed right-arm proposals were accepted,
the planner respected its 0.6 mm lead, FK residual was 0.000 mm, leader joint-limit protection
and clutch release worked. Shutdown printed `sender disabled=True | transmitted=0 | ok=True`.
No RB5 commands were sent.

13. Run the shadow with the same flags as the physical run:

    ```bash
    .venv/bin/python examples/physical_rectangular_shadow.py \
        --speed 15 --accel 100 --joint-speed 10 --lead 2 --joint-travel 20
    ```

14. Confirm the left arm stays locked and every proposal is shown as `NOT SENT`.

### Stage 4: first motion (requires your separate written approval)

Status: **approved to proceed (Tim, written approval for `TRANSMIT_ENABLED = True`).** Still open:
B1 (lab confirmation of `[M0]` not in record), B2, B3 and B5 (see section 1). Operator-run only.

15. Enabling transmission is a code change to `TRANSMIT_ENABLED`. It is **not** part of
    this document. Do not perform it without your approval.
16. Operator stays at the E-stop for the whole run. First run: right clutch only, a
    short leader movement of a few millimetres, then release.
17. Stop immediately on any `STOP NOT CONFIRMED`, controller state message, or `[M0]`.

## 3. Stop conditions (any stage)

- Any `[M0]` or other controller power or error message
- Any missed servo deadline (B5); record it and stop
- `STOP NOT CONFIRMED` or `watchdog latched`
- Left-arm clutch pressed, or left-arm output appearing
- Telemetry failure repeated, or any unexplained change in the shadow proposals
- Operator uncertainty at any point
