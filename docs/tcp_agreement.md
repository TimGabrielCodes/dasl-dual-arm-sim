# Per-arm TCP configuration and FK agreement

## Verified configuration

Confirmed on the controllers with the port-5000 getters `get_tcp_info` and
`get_tfc_info` (read-only), and re-confirmed after the controller restart.

| Arm   | IP        | Flange-frame TCP offset (mm) | Orientation offset |
|-------|-----------|------------------------------|--------------------|
| LEFT  | 10.0.2.6  | (0, -187, -40)               | 0                  |
| RIGHT | 10.0.2.7  | (0, 0, 0)                    | 0                  |

The provisional offset in `configs/real.yaml` (`[0, -187, -40]`) is not applied to
both arms. It is not used anywhere; the per-arm values above are the source
(`src/dasl_rb5_sim/hardware/tcp_config.py`).

## Reconfirmation (read-only, this session)

`get_tcp_info` and `get_tfc_info` return the **global** pose of the TCP and TFC,
not the configured offset. The offset is checked indirectly:

- LEFT: TCP − TFC = (30.952, 187.894, 17.518) mm, length 191.23 mm.
  R · (0, −187, −40) with R from the reported TCP orientation =
  (30.951, 187.894, 17.517) mm. Difference about 1 µm.
- RIGHT: TCP = TFC exactly, consistent with zero offset.

## FK agreement at the stationary pose

Read-only telemetry (port 5001), 20 samples per arm, same pose:

| Arm   | Residual, controller TCP − model TCP (verified offset) | Spread across samples |
|-------|--------------------------------------------------------|-----------------------|
| LEFT  | (0.99, −1.45, 0.47) mm, norm about 1.8 mm              | 0 mm (constant)       |
| RIGHT | norm about 0.025 mm                                    | 0 mm (constant)       |

The left residual is a stable systematic difference, not noise. The physical
application's startup FK check treats it as a bias (limits: 5 mm position, 0.025
orientation). The shadow and the physical disabled path now compute the same bias
at startup from one telemetry frame (`read_startup_bias`).

## Lead values (for the 0.6 mm question)

- `plan_candidate` checks the Cartesian lead against `LEAD_MM` (2.0 mm, the profile
  value).
- The planner's own limit, `Limits.max_lead_mm = lead_per_step × max step`, is
  2.0 × 0.3 mm = **0.6 mm** under the commissioning profile. It binds when the
  follower does not move, which is the case in the shadow.
- The command gate has no lead check; it limits joint increments only.
