# TCP offset and kinematics verification (read-only, NOT EXECUTED)

Status: prepared, not run. Do not run until the lab approves.

## Purpose

Decide the real tool-frame offset the CB06 controller uses, and confirm the
joint sign and zero convention, by comparing controller forward kinematics
with MuJoCo forward kinematics at measured poses.

Open question this resolves: the controller has (0, -187, -40) mm set
(PROVISIONAL, `configs/real.yaml` `tcp.expected_offset_mm`), while the
simulation uses a flange-only TCP (zero offset). A 2026-10-16 note says
nothing is mounted on the flange. The two must agree before any workspace or
collision margin computed in simulation is trusted for hardware.

## Safety constraints

- No motion commands. Do not call `move_j`, `move_l`, `move_servo_*`,
  `move_speed_*`, `task_stop` or any `end_streaming` path.
- No write to the controller. Do not call `set_tcp`, `set_tfc`, mode, speed
  bar, freedrive or collision settings.
- Arms stay where they are. Only pose reads.
- Use `CobotData(ip).request_data()` for measured state. Use `calc_fk_tcp` and
  `get_tcp_info` only if the lab confirms they are query-only on this
  controller (they are used read-only in the upstream preflight; confirm
  before running). If the lab does not confirm, run only the telemetry steps.
- Abort on any fault, init state other than 6, or any unexpected change in
  the measured pose between reads.

## Prerequisites

1. Both CB06 controllers reachable at the configured addresses (10.0.2.6,
   10.0.2.7). Arms initialized (init state 6), real mode (mode 0).
2. Collision detection state recorded, not changed.
3. Lab present, E-stop in reach, cell clear. Nobody touches the pendant.
4. Test poses chosen by the lab from positions the arm is already in. No
   pose is commanded.

## Steps

1. **Record context (read-only).** For each arm: mode, init state, collision
   detect state, robot_state, and `get_tcp_info` / `get_tfc_info` if
   confirmed read-only. Save to a log file, not the repo.
2. **Capture N = 10 static samples per arm** at 0.5 s spacing. Keep only
   samples where `jnt_ang` is constant within 0.02 deg over the window
   (stationary). Save `jnt_ang`, `jnt_ref`, `robot_state`, controller time.
3. **Controller FK.** For each stationary sample, call `calc_fk_tcp(jnt_ang)`
   if confirmed read-only. Record position (mm) and orientation (deg, ZYX').
   Cross-check against `get_tcp_info` at the same instant if available.
4. **MuJoCo FK, candidate A (flange, zero offset).** Use
   `RB5Model(np.zeros(3)).tcp(jnt_ang_deg)` from the repo's
   `_teleop/kinematics`. This is the current simulation convention.
5. **MuJoCo FK, candidate B (controller offset applied).** Take the flange
   pose from step 4 and add the offset expressed in the flange frame:
   `p_tcp = p_flange + R_flange @ (0, -187, -40)`, orientation unchanged
   (offset orientation 0). Record this as the hypothesis; the frame
   convention is part of what this check tests, so also record the
   alternative `p_flange + (0, -187, -40)` in the base frame.
6. **Sign and zero check.** If candidate A and the controller disagree by an
   amount that is not explained by an offset, test joint sign hypotheses per
   joint (flip each of J1..J6 sign, recompute the FK, see whether any single
   flip reduces the residual to near zero). Record the result; do not assume.
7. **Residuals.** For each sample compute |controller - candidate| in mm and
   deg. Report max and mean per arm, per candidate.

## Pass / fail criteria

- **Pass (offset confirmed):** one candidate matches the controller within
  1.0 mm position and 0.5 deg orientation at all stationary samples, on both
  arms, with the same convention. Then update `configs/real.yaml` and
  `configs/sim.yaml` with the confirmed value (a separate reviewed change).
- **Pass (flange):** candidate A matches. Then the controller offset is
  wrong for an empty flange; the lab must set it to zero before any
  physical motion, and the simulation convention is confirmed.
- **Fail:** neither candidate matches, or a sign flip is needed. Stop. No
  physical motion. Investigate the joint convention first.

## Output

- A log with raw samples and residuals (not committed).
- One line per arm: candidate chosen, max residuals, pass or fail.
- Lab sign-off on the chosen offset before any change to configuration.
