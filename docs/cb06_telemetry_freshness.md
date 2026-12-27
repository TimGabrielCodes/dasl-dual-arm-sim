# CB06 telemetry freshness

Checked against rbpodo v0.16.14 (`f6ef41a`), the version installed in `.venv`,
and against the manufacturer's reqdata page
(https://rainbowrobotics.github.io/rb_cobot_docs/technical_docs/data_structure).

## What the controller actually sends

- `CobotData.request_data()` sends `reqdata` on port 5001 and copies the reply
  into `SystemState` (`src/cobot_data.cpp`). The reply header is `$`, a 16-bit
  size field, then type byte `3`.
- Live replies on both controllers are 580 bytes. The size field is 576, which
  matches `sizeof(SystemState) == 580`. The layout is consistent with upstream.
- `SystemState::Data::time` is a `float` at byte offset 4 per the manufacturer's
  reqdata page ("Basic Timer, unit: second"). Our live bytes there decode as a
  denormal float (about 4.6e-41) and as small integers (0x7fa4, 0x7f91). They
  did not advance over 6 seconds of sampling on either controller. The page is
  written for software 4.3.1 and the controllers' firmware version is not
  recorded here, so the timer cannot be confirmed. It is not used as a clock.
- `op_stat_self_collision` is a packed field, not a 0/1 flag. Per the
  manufacturer: bits 0-1 = self-collision, bits 2-3 = previous out-collision
  state, bits 4-31 = control box time zone. Live word 2094772640 (0x7CDBB1A0)
  has bits 0-3 clear, so the decoded state is clear. The earlier "misparsed"
  diagnosis was wrong; see the note below.

## Upstream risks we cannot fix in our code

- `CobotData::request_data()` makes one `recv()` of at most 1024 bytes and
  accepts the first chunk that starts with `$` and has type 3. It does not
  check that the chunk holds the full 576-byte body. It then `memcpy`s
  `min(sizeof, len+4)` bytes into an uninitialised `SystemState`, so any bytes
  beyond the copied length are stack garbage. A split TCP segment could expose
  this. Our Python side cannot see the raw size, so we cannot detect it there.
  Reported as an unverified upstream risk.

## Correction

An earlier version of this note called the self-collision word "pointer-like"
and "not 0/1", and treated `& 3` as fail-open. That was wrong: the manufacturer
defines the low two bits as the self-collision state. `& 0b11` is the
documented decoding. The strict decoder in `cb06_health.py` now follows the
documented masks.

## Firmware

Read-only `get_control_box_info()` on both controllers (approved query):
`system_version = 26042604`, `robot_box_type = 0`, identical on right and left.
The reqdata page is labelled v6.10 and "based on software 4.3.1", so it may not
match this build. The timer field is therefore still unconfirmed.

## App-side complete-frame reader (not yet wired)

`src/dasl_rb5_sim/hardware/reqdata_reader.py` opens its own port-5001 socket,
sends only `reqdata`, and accepts a reply only if it is exactly 580 bytes with
header `$`, size field 576 and type 3, and no trailing bytes. Any other case
raises `FrameError` and drops the connection. It decodes fields with offsets
checked against the upstream struct. It cross-checked equal to rbpodo's
`CobotData` on both arms (read-only). It is not used by the physical scripts yet.

## Freshness mechanism used by the gates

1. Host receipt time, `time.monotonic()` taken before and after each
   `request_data` call. `rbpodo_telemetry.py` already does this. A reply slower
   than 50 ms is a timeout.
2. A missing reply, or a reply that fails the strict field checks, fails closed.
   Nothing in the command path depends on `sdata.time`.
3. `sdata.time` and its repeat counter are diagnostics only.
   `controller_clock_advancing` is informational and gates nothing.
   Stage 1 still reports the clock check as FAIL. That check is kept, not
   relaxed, because the field is not a valid clock.

## Not changed

No threshold was loosened. No check was removed. A replacement freshness
signal based on packet content was considered and rejected: a stationary arm
produces identical packets, which would look stale.
