"""Complete-frame reader for the CB06 reqdata status packet (port 5001).

Why this exists: rbpodo's CobotData.request_data() makes one recv() of up to
1024 bytes, accepts the first chunk that starts with '$' and type byte 3, and
memcpy's min(sizeof, size+4) bytes into an uninitialised SystemState. It never
checks that the whole frame arrived, so a split TCP read can leave trailing
fields as stack garbage. Taeuk's upstream code is not modified. This reader
owns its own TCP connection and only accepts a frame whose header, length and
trailing bytes are exact.

Layout: offsets from the upstream SystemState::Data (rbpodo v0.16.14,
`include/rbpodo/data_type.hpp`), verified with offsetof. Size 580 bytes,
size field 576, header '$' 0x24, size low/high, type 3.

Read-only. Sends only the 'reqdata' query. Never touches the command channel.
"""

from dataclasses import dataclass
import select
import socket
import struct
import time
from types import SimpleNamespace

FRAME_BYTES = 580          # sizeof(SystemState::Data) in rbpodo v0.16.14
BODY_BYTES = FRAME_BYTES - 4
HEADER_START = 0x24
HEADER_TYPE = 3
REQUEST = b"reqdata\n"

# name, offset, struct code, count (1 = scalar)
FIELDS = (
    ("time", 4, "f", 1),
    ("jnt_ref", 8, "f", 6),
    ("jnt_ang", 32, "f", 6),
    ("jnt_cur", 56, "f", 6),
    ("tcp_ref", 80, "f", 6),
    ("tcp_pos", 104, "f", 6),
    ("task_state", 332, "i", 1),
    ("default_speed", 336, "f", 1),
    ("robot_state", 340, "i", 1),
    ("information_chunk_1", 344, "i", 1),
    ("collision_detect_onoff", 396, "i", 1),
    ("is_freedrive_mode", 400, "i", 1),
    ("real_vs_simulation_mode", 404, "i", 1),
    ("init_state_info", 408, "i", 1),
    ("init_error", 412, "i", 1),
    ("op_stat_collision_occur", 444, "i", 1),
    ("op_stat_sos_flag", 448, "i", 1),
    ("op_stat_self_collision", 452, "i", 1),
    ("op_stat_soft_estop_occur", 456, "i", 1),
    ("op_stat_ems_flag", 460, "i", 1),
)


class FrameError(RuntimeError):
    """A reply was incomplete, mis-framed or had unexpected bytes."""


def parse_frame(frame):
    """Validate one complete 580-byte frame and decode the fields we use.

    Raises FrameError for anything that is not exactly one well-formed frame.
    """
    frame = bytes(frame)
    if len(frame) != FRAME_BYTES:
        raise FrameError(f"frame is {len(frame)} bytes, expected {FRAME_BYTES}")
    if frame[0] != HEADER_START:
        raise FrameError(f"bad header start 0x{frame[0]:02x}")
    if frame[3] != HEADER_TYPE:
        raise FrameError(f"bad header type {frame[3]}")
    size = frame[1] | (frame[2] << 8)
    if size != BODY_BYTES:
        raise FrameError(f"size field {size}, expected {BODY_BYTES}")

    values = {}
    for name, offset, code, count in FIELDS:
        if count == 1:
            values[name] = struct.unpack_from("<" + code, frame, offset)[0]
        else:
            values[name] = list(struct.unpack_from("<" + code * count, frame, offset))
    return SimpleNamespace(**values)


@dataclass
class ReceiveStats:
    frames: int = 0
    framing_errors: int = 0


class CompleteStateReader:
    """Persistent port-5001 connection that accepts only exact frames.

    Any framing error closes the connection and raises FrameError. The next
    call reconnects, so stray bytes from an earlier reply cannot be attached
    to a later frame.
    """

    def __init__(self, address, port=5001, timeout_s=0.05, connect=None):
        self.address = address
        self.port = port
        self.timeout_s = timeout_s
        self._connect = connect or self._default_connect
        self._sock = None
        self.stats = ReceiveStats()

    def _default_connect(self):
        sock = socket.create_connection((self.address, self.port), timeout=self.timeout_s)
        return sock

    def close(self):
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None

    def request(self):
        """Send one reqdata query and return the decoded, validated state."""
        if self._sock is None:
            self._sock = self._connect()
        try:
            self._sock.sendall(REQUEST)
            frame = self._read_exact_frame()
            state = parse_frame(frame)
        except FrameError:
            self.stats.framing_errors += 1
            self.close()
            raise
        except OSError as exc:
            self.close()
            raise FrameError(f"socket error: {exc}") from exc
        self.stats.frames += 1
        return state

    def _read_exact_frame(self):
        deadline = time.monotonic() + self.timeout_s
        buf = bytearray()
        while len(buf) < FRAME_BYTES:
            if time.monotonic() > deadline:
                raise FrameError(f"timeout with {len(buf)} of {FRAME_BYTES} bytes")
            chunk = self._sock.recv(FRAME_BYTES - len(buf))
            if not chunk:
                raise FrameError("connection closed mid-frame")
            buf.extend(chunk)
            if len(buf) >= 4 and (buf[0] != HEADER_START or buf[3] != HEADER_TYPE):
                raise FrameError("stream is not aligned to a frame header")
        # One query, one frame. Any byte already waiting is stray data.
        ready, _, _ = select.select([self._sock], [], [], 0.0)
        if ready:
            peek = self._sock.recv(1, socket.MSG_PEEK)
            if peek:
                raise FrameError("unexpected bytes after frame")
            # Orderly close after a complete frame: the next call reconnects.
            self.close()
        return bytes(buf)


class CompleteChannel:
    """Drop-in for rbpodo.CobotData in read-only telemetry code.

    request_data(timeout) returns an object with .sdata, or None when the
    frame is incomplete or malformed. Callers already treat None as a
    telemetry timeout and fail closed. Framing errors are counted in stats.
    """

    def __init__(self, address, port=5001):
        self._reader = CompleteStateReader(address, port=port)

    @property
    def stats(self):
        return self._reader.stats

    def request_data(self, timeout=0.05):
        self._reader.timeout_s = float(timeout)
        try:
            state = self._reader.request()
        except FrameError:
            return None
        return SimpleNamespace(sdata=state)

    def close(self):
        self._reader.close()
