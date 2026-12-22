"""Standalone, read-only source for the physical RB-Y1 leader arms.

This module is hardware-only. It does not import the simulation, the
engine, or Gradio. Teleoperation uses it through ``rby1.main()``, and
the diagnostics CLI uses it through ``leader_diagnostics``.

Read-only guarantee
-------------------
Every byte the DYNAMIXEL SDK transmits passes through
``PortHandler.writePort``. ``install_read_only`` wraps that method on
the port instance before the bus is opened, so the first ping is
already checked. Each outgoing packet is parsed from its raw bytes
(header, LENGTH, CRC, byte stuffing) and must match one of three
allowed forms:

* PING of a leader ID with no parameters;
* READ of the present-position register (address 132, length 4)
  from a leader ID;
* SYNC_READ of the same register, broadcast, for IDs 0-13.

Anything else, including every write, reboot, factory reset, and
action, raises ``ReadOnlyViolation`` before a byte is written.

Known limitations (verify on hardware before relying on them)
-------------------------------------------------------------
* The guard covers bytes sent through ``PortHandler.writePort``. It
  does not cover code that calls ``port.ser.write`` directly. Nothing
  in this package does that.
* The SDK's ``addStuffing`` rebinds a local list, so it does not stuff
  the caller's buffer. Packets whose body contains FF FF FD are
  therefore malformed on the wire. The guard rejects them.
* Serial reads are bounded by the SDK's packet timeouts. Pyserial is
  opened with ``timeout=0``. Whether any real hang escapes those
  bounds can only be measured with hardware.
* A reader stuck inside a bus read cannot be stopped. ``close()``
  reports it as orphaned and leaves the port open.
* Importing this module imports ``rby1``, which imports the package
  ``Simulation``. This is existing package behaviour. This module does
  not use the simulation.
"""

import math
import threading
import time
from collections import namedtuple
from dataclasses import dataclass

import numpy as np

from .rby1 import DualRBY1Leader


DEFAULT_PORT = "/dev/rby1_leader_arm"

# Protocol 2 instructions used on the leader path.
INST_PING = 1
INST_READ = 2
INST_SYNC_READ = 130

# Present-position register: address 132, length 4, little-endian.
PRESENT_POSITION_PARAMS = bytes([132, 0, 4, 0])

HEADER = b"\xff\xff\xfd\x00"
BROADCAST_ID = 0xFE
JOINT_IDS = frozenset(range(14))
TOOL_IDS = frozenset({0x80, 0x81})
LEADER_IDS = JOINT_IDS | TOOL_IDS

Packet = namedtuple("Packet", "dxl_id instruction params")


class LeaderError(RuntimeError):
    """Base class for leader hardware failures."""


class LeaderConnectionError(LeaderError):
    """The leader cannot be opened, or repeated reads have failed."""


class LeaderTimeoutError(LeaderError):
    """No frame has arrived, or the newest frame is too old to use."""


class LeaderStaleError(LeaderError):
    """The newest frame is older than the stale limit."""


class LeaderFrameError(LeaderError):
    """A read returned data that cannot be a valid leader frame."""


class ReadOnlyViolation(PermissionError):
    """A transmitted packet is not on the read-only allowlist."""


def crc16(data):
    """Protocol 2 CRC-16 (polynomial 0x8005, zero initial value).

    Written independently of the SDK so that tests can compare the two.
    """
    crc = 0
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x8005) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def parse_packet(data):
    """Return the Packet encoded by raw bytes, or raise ReadOnlyViolation.

    Checks the header, reserved byte, LENGTH field, total size (no
    truncation and no trailing bytes), CRC, and byte stuffing. In the
    body, FF FF FD must be followed by FD. The stuffed FD is removed
    before the instruction and parameters are returned.
    """
    try:
        data = bytes(data)
    except (TypeError, ValueError) as error:
        raise ReadOnlyViolation(f"packet is not bytes: {error}") from None

    if len(data) < 10:
        raise ReadOnlyViolation("packet is shorter than the minimum")

    if data[:4] != HEADER:
        raise ReadOnlyViolation("bad header or reserved byte")

    length = data[5] | (data[6] << 8)

    if length < 3:
        raise ReadOnlyViolation(f"LENGTH {length} is below the minimum")

    if len(data) != 7 + length:
        raise ReadOnlyViolation(
            f"LENGTH {length} does not match {len(data)} bytes received"
        )

    if data[-2] | (data[-1] << 8) != crc16(data[:-2]):
        raise ReadOnlyViolation("CRC mismatch")

    body = data[7:-2]
    out = bytearray()
    i = 0

    while i < len(body):
        out.append(body[i])

        if out[-3:] == b"\xff\xff\xfd":
            if i + 1 >= len(body) or body[i + 1] != 0xFD:
                raise ReadOnlyViolation("header pattern without stuffing")
            i += 2
            continue

        i += 1

    return Packet(
        dxl_id=data[4],
        instruction=out[0],
        params=bytes(out[1:]),
    )


def check_packet(data):
    """Raise ReadOnlyViolation unless the packet is on the allowlist."""
    packet = parse_packet(data)

    if packet.instruction == INST_PING:
        if packet.params or packet.dxl_id not in LEADER_IDS:
            raise ReadOnlyViolation("PING is only allowed for leader IDs")
        return

    if packet.instruction == INST_READ:
        if (
            packet.params != PRESENT_POSITION_PARAMS
            or packet.dxl_id not in LEADER_IDS
        ):
            raise ReadOnlyViolation(
                "READ is only allowed for present position of leader IDs"
            )
        return

    if packet.instruction == INST_SYNC_READ:
        if packet.dxl_id != BROADCAST_ID:
            raise ReadOnlyViolation("SYNC_READ must be broadcast")

        if packet.params[:4] != PRESENT_POSITION_PARAMS:
            raise ReadOnlyViolation(
                "SYNC_READ is only allowed for present position"
            )

        ids = list(packet.params[4:])

        if (
            not ids
            or len(set(ids)) != len(ids)
            or any(i not in JOINT_IDS for i in ids)
        ):
            raise ReadOnlyViolation(
                "SYNC_READ must list unique joint IDs 0-13"
            )
        return

    raise ReadOnlyViolation(
        f"instruction {packet.instruction} is not permitted"
    )


def install_read_only(port):
    """Guard every transmission made through a DYNAMIXEL PortHandler.

    The SDK calls ``port.writePort(packet)`` for every packet. The
    instance attribute replaces the method, so the check runs before the
    bytes reach the serial object. Idempotent.
    """
    original = port.writePort

    if getattr(original, "read_only_guard", False):
        return port

    def guarded_write(packet):
        check_packet(packet)
        return original(packet)

    guarded_write.read_only_guard = True
    port.writePort = guarded_write
    return port


@dataclass(frozen=True)
class LeaderFrame:
    """One complete acquisition from both leader arms.

    q has shape (2, 7) in radians: row 0 is left, row 1 is right.
    Raw tool registers keep the clutch in bits 8-15 and the gripper
    trigger in bits 16-31.
    """

    q: np.ndarray
    raw_left: int
    raw_right: int
    clutch_left: bool
    clutch_right: bool
    trigger_left: int
    trigger_right: int
    seq: int
    t_mono: float
    read_ms: float


@dataclass
class SourceStats:
    acquisitions: int = 0
    unchanged: int = 0
    failures: int = 0
    late: int = 0


class HardwareLeaderSource:
    """Background reader that exposes the newest leader frame.

    Only the reader thread touches the bus after ``start()``. Consumers
    call ``read()`` (drive-compatible) or ``latest()``. Those methods
    check frame age, not sequence numbers, so a consumer that runs
    faster than the hardware simply receives the same frame again.
    """

    def __init__(
        self,
        port_name=DEFAULT_PORT,
        *,
        bus_factory=None,
        clock=time.monotonic,
        max_age_s=0.05,
        timeout_s=0.1,
        max_failures=3,
        poll_s=0.002,
    ):
        if not 0 < max_age_s < timeout_s:
            raise ValueError("Expected 0 < max_age_s < timeout_s")

        if max_failures < 1:
            raise ValueError("max_failures must be at least 1")

        self._port_name = port_name
        self._factory = bus_factory or DualRBY1Leader
        self._clock = clock
        self._max_age_s = float(max_age_s)
        self._timeout_s = float(timeout_s)
        self._max_failures = int(max_failures)
        self._poll_s = float(poll_s)

        self._bus = None
        self._frame = None
        self._seq = 0
        self._failures = 0
        self._fatal = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._port_closed = False

        self.orphaned = False
        self.stats = SourceStats()

    # Lifecycle

    def open(self):
        """Create the bus, install the read-only guard, and open it.

        The guard is installed before ``bus.open()``, so the initial
        pings are checked too.
        """
        if self._bus is not None:
            return

        try:
            bus = self._factory(self._port_name)
        except Exception as error:
            raise LeaderConnectionError(
                f"cannot create leader bus: {error}"
            ) from error

        port = getattr(bus, "port", None)

        if port is not None and hasattr(port, "writePort"):
            install_read_only(port)

        self._bus = bus

        try:
            errors = bus.open()
        except Exception as error:
            self._close_bus()
            raise LeaderConnectionError(f"cannot open leader: {error}") from error

        if errors:
            self._close_bus()
            raise LeaderConnectionError("; ".join(str(e) for e in errors))

    def start(self):
        """Start the reader thread. Call open() first."""
        if self._bus is None:
            raise LeaderConnectionError("open() must succeed before start()")

        if self._thread is not None:
            return

        self._thread = threading.Thread(
            target=self._run,
            name="leader-reader",
            daemon=True,
        )
        self._thread.start()

    def close(self, join_timeout_s=1.0):
        """Stop the reader and close the port. Returns True when complete.

        If the reader is still inside a bus read after the join timeout,
        the port is left open and ``orphaned`` is set. Closing a port
        while the reader is inside it could corrupt the read. A later
        ``close()`` completes the shutdown.
        """
        self._stop.set()

        if self._thread is not None:
            self._thread.join(join_timeout_s)
            self.orphaned = self._thread.is_alive()

            if self.orphaned:
                return False

        self._close_bus()
        return True

    def __enter__(self):
        self.open()
        self.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
        return False

    def thread_alive(self):
        return self._thread is not None and self._thread.is_alive()

    def _close_bus(self):
        if self._bus is not None and not self._port_closed:
            self._port_closed = True
            self._bus.close()

    # Acquisition

    def _run(self):
        while not self._stop.is_set():
            if not self._step():
                return
            self._stop.wait(self._poll_s)

    def _step(self):
        """Perform one acquisition. Return False once failures are fatal."""
        try:
            self._acquire()
            return True
        except Exception as error:
            with self._lock:
                self._failures += 1
                self.stats.failures += 1

                if self._failures >= self._max_failures:
                    self._fatal = LeaderConnectionError(
                        f"{self._failures} consecutive read failures; "
                        f"last error: {error}"
                    )
                    return False

            return True

    def _acquire(self):
        start = self._clock()
        q, raw_left, raw_right = self._bus.read_raw_frame()
        end = self._clock()

        q = np.asarray(q, dtype=float)

        if q.shape != (2, 7) or not np.isfinite(q).all():
            raise LeaderFrameError("joints must be finite with shape (2, 7)")

        for raw in (raw_left, raw_right):
            if not isinstance(raw, int) or not 0 <= raw <= 0xFFFFFFFF:
                raise LeaderFrameError("tool register must be an unsigned 32-bit value")

            if ((raw >> 8) & 0xFF) not in (0, 1):
                raise LeaderFrameError("clutch byte must be 0 or 1")

        with self._lock:
            previous = self._frame
            self._seq += 1

            frame = LeaderFrame(
                q=q.copy(),
                raw_left=raw_left,
                raw_right=raw_right,
                clutch_left=bool(raw_left & 256),
                clutch_right=bool(raw_right & 256),
                trigger_left=(raw_left >> 16) & 0xFFFF,
                trigger_right=(raw_right >> 16) & 0xFFFF,
                seq=self._seq,
                t_mono=end,
                read_ms=(end - start) * 1000.0,
            )

            self._frame = frame
            self._failures = 0
            self._fatal = None

            self.stats.acquisitions += 1

            if (
                previous is not None
                and previous.raw_left == raw_left
                and previous.raw_right == raw_right
                and np.array_equal(previous.q, frame.q)
            ):
                self.stats.unchanged += 1

            if (end - start) > self._timeout_s:
                self.stats.late += 1

    # Consumer interface

    def latest(self):
        """Return the newest frame if it is fresh enough to use."""
        with self._lock:
            fatal = self._fatal
            frame = self._frame

        if fatal is not None:
            raise fatal

        if (
            self._thread is not None
            and not self._thread.is_alive()
            and not self._stop.is_set()
        ):
            raise LeaderConnectionError("leader reader thread stopped")

        if frame is None:
            raise LeaderTimeoutError("no leader frame received yet")

        age = self._clock() - frame.t_mono

        if age > self._timeout_s:
            raise LeaderTimeoutError(
                f"newest frame is {age * 1000:.0f} ms old "
                f"(timeout {self._timeout_s * 1000:.0f} ms)"
            )

        if age > self._max_age_s:
            raise LeaderStaleError(
                f"newest frame is {age * 1000:.0f} ms old "
                f"(stale above {self._max_age_s * 1000:.0f} ms)"
            )

        return frame

    def read(self):
        """Return (q, (left_clutch, right_clutch)) for rby1.drive()."""
        frame = self.latest()
        return frame.q.copy(), (frame.clutch_left, frame.clutch_right)

    def wait_first_frame(self, timeout_s):
        """Block until a frame exists, or raise LeaderTimeoutError."""
        deadline = time.monotonic() + timeout_s

        while time.monotonic() < deadline:
            try:
                return self.latest()
            except LeaderTimeoutError:
                if self._frame is not None:
                    raise
            time.sleep(0.005)

        raise LeaderTimeoutError("no leader frame within the startup timeout")
