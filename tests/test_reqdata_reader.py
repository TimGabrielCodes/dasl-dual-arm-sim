"""Offline tests for the app-side complete-frame reqdata reader.

No hardware. Frames are built to the rbpodo v0.16.14 layout. Offsets were
checked with offsetof against upstream data_type.hpp.
"""
import socket
import struct
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dasl_rb5_sim.hardware import reqdata_reader as rr  # noqa: E402
from dasl_rb5_sim.hardware.reqdata_reader import (  # noqa: E402
    FRAME_BYTES,
    CompleteStateReader,
    FrameError,
    parse_frame,
)

REALISTIC_SELF_WORD = 2094772640  # 0x7CDBB1A0 as read on hardware


def make_frame(**over):
    buf = bytearray(FRAME_BYTES)
    buf[0] = 0x24
    size = FRAME_BYTES - 4
    buf[1] = size & 0xFF
    buf[2] = (size >> 8) & 0xFF
    buf[3] = 3
    values = dict(
        time=0.0, jnt_ref=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], jnt_ang=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        default_speed=0.1, robot_state=1, collision_detect_onoff=1, is_freedrive_mode=0,
        real_vs_simulation_mode=0, init_state_info=6, op_stat_collision_occur=0,
        op_stat_sos_flag=0, op_stat_self_collision=REALISTIC_SELF_WORD,
        op_stat_soft_estop_occur=0, op_stat_ems_flag=0,
    )
    values.update(over)
    fmt = {"time": "f", "default_speed": "f", "jnt_ref": "6f", "jnt_ang": "6f"}
    offsets = {name: (off, code, cnt) for name, off, code, cnt in rr.FIELDS}
    for name, value in values.items():
        off, code, cnt = offsets[name]
        if cnt == 1:
            struct.pack_into("<" + code, buf, off, value)
        else:
            struct.pack_into("<" + code * cnt, buf, off, *value)
    return bytes(buf)


# ---- parse_frame ------------------------------------------------------------

def test_valid_frame_decodes_known_fields():
    s = parse_frame(make_frame(jnt_ang=[0.5, -1.25, 3.0, 4.0, 5.0, -165.5]))
    assert s.jnt_ang[0] == pytest.approx(0.5)
    assert s.jnt_ang[5] == pytest.approx(-165.5)
    assert s.op_stat_self_collision == REALISTIC_SELF_WORD
    assert s.init_state_info == 6
    assert s.default_speed == pytest.approx(0.1, rel=1e-6)


def test_frame_length_must_be_exact():
    frame = make_frame()
    for bad in (frame[:-1], frame + b"\x00"):
        with pytest.raises(FrameError):
            parse_frame(bad)


def test_bad_header_start_rejected():
    frame = bytearray(make_frame())
    frame[0] = 0x25
    with pytest.raises(FrameError, match="header start"):
        parse_frame(bytes(frame))


def test_bad_type_byte_rejected():
    frame = bytearray(make_frame())
    frame[3] = 2
    with pytest.raises(FrameError, match="type"):
        parse_frame(bytes(frame))


def test_size_field_must_match_frame():
    frame = bytearray(make_frame())
    frame[1], frame[2] = 0x10, 0x02  # 528, not 576
    with pytest.raises(FrameError, match="size field"):
        parse_frame(bytes(frame))


def test_realistic_self_word_is_not_truncated():
    # Decoding keeps the full int. Masking to bits 0-1 happens in cb06_health.
    assert parse_frame(make_frame()).op_stat_self_collision == REALISTIC_SELF_WORD


# ---- socket framing ---------------------------------------------------------

class ScriptedSocket:
    """Fake socket that returns scripted chunks, then reports closed."""

    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.sent = []
        self.closed = False

    def sendall(self, data):
        self.sent.append(data)

    def recv(self, n, flags=0):
        if not self.chunks:
            return b""
        head = self.chunks[0]
        out = head[:n]
        if not flags & socket.MSG_PEEK:
            rest = head[n:]
            if rest:
                self.chunks[0] = rest
            else:
                self.chunks.pop(0)
        return out

    def close(self):
        self.closed = True

    def fileno(self):
        return -1


def reader_for(sockets):
    queue = list(sockets)

    def connect():
        return queue.pop(0)

    return CompleteStateReader("10.0.2.7", connect=connect, timeout_s=1.0)


def test_frame_assembled_from_split_reads(monkeypatch):
    frame = make_frame(robot_state=3)
    chunks = [frame[:100], frame[100:300], frame[300:]]
    sock = ScriptedSocket(chunks)
    monkeypatch.setattr(rr.select, "select", lambda r, w, x, t: ([], [], []))
    reader = reader_for([sock])
    state = reader.request()
    assert state.robot_state == 3
    assert sock.sent == [rr.REQUEST]


def test_extra_bytes_after_frame_rejected_and_connection_dropped(monkeypatch):
    frame = make_frame()
    sock = ScriptedSocket([frame + b"junk"])
    monkeypatch.setattr(rr.select, "select", lambda r, w, x, t: ([sock], [], []))
    reader = reader_for([sock])
    with pytest.raises(FrameError):
        reader.request()
    assert sock.closed
    assert reader.stats.framing_errors == 1


def test_connection_closed_mid_frame_is_rejected(monkeypatch):
    frame = make_frame()
    sock = ScriptedSocket([frame[:200]])
    monkeypatch.setattr(rr.select, "select", lambda r, w, x, t: ([], [], []))
    reader = reader_for([sock])
    with pytest.raises(FrameError, match="closed"):
        reader.request()
    assert sock.closed


def test_misaligned_stream_is_rejected(monkeypatch):
    sock = ScriptedSocket([b"\x00" * 10 + make_frame()])
    monkeypatch.setattr(rr.select, "select", lambda r, w, x, t: ([], [], []))
    reader = reader_for([sock])
    with pytest.raises(FrameError, match="aligned"):
        reader.request()


def test_reconnects_after_a_framing_error(monkeypatch):
    bad = ScriptedSocket([make_frame() + b"x"])
    good = ScriptedSocket([make_frame(robot_state=1)])
    monkeypatch.setattr(rr.select, "select", lambda r, w, x, t: ([bad], [], []) if r and r[0] is bad else ([], [], []))
    reader = reader_for([bad, good])
    with pytest.raises(FrameError):
        reader.request()
    assert reader.request().robot_state == 1


def test_real_socket_pair_delivers_one_complete_frame():
    """End to end over a real socket: the server sends the frame in pieces."""
    server_side, client_side = socket.socketpair()
    frame = make_frame(jnt_ang=[9.0, 8.0, 7.0, 6.0, 5.0, 4.0])

    def serve():
        server_side.recv(64)
        for i in range(0, len(frame), 97):
            server_side.sendall(frame[i:i + 97])
        server_side.close()

    t = threading.Thread(target=serve)
    t.start()
    reader = CompleteStateReader("unused", connect=lambda: client_side, timeout_s=2.0)
    state = reader.request()
    t.join()
    assert list(state.jnt_ang) == pytest.approx([9.0, 8.0, 7.0, 6.0, 5.0, 4.0])
    reader.close()


def test_timeout_is_a_framing_error(monkeypatch):
    class Silent(ScriptedSocket):
        def recv(self, n):
            raise socket.timeout("no data")

    sock = Silent([])
    reader = reader_for([sock])
    with pytest.raises(FrameError):
        reader.request()
    assert sock.closed


def test_reader_only_sends_the_status_query():
    src = (ROOT / "src/dasl_rb5_sim/hardware/reqdata_reader.py").read_text()
    assert "Cobot(" not in src
    assert "get_" not in src and "set_" not in src and "move_" not in src
    assert rr.REQUEST == b"reqdata\n"


# ---- CompleteChannel (drop-in for rbpodo.CobotData in read-only code) ----------

def test_complete_channel_returns_sdata_like_rbpodo(monkeypatch):
    sock = ScriptedSocket([make_frame(robot_state=3)])
    monkeypatch.setattr(rr.select, "select", lambda r, w, x, t: ([], [], []))
    ch = rr.CompleteChannel("10.0.2.7")
    ch._reader._connect = lambda: sock
    packet = ch.request_data(0.05)
    assert packet is not None and packet.sdata.robot_state == 3


def test_complete_channel_returns_none_on_bad_frame(monkeypatch):
    sock = ScriptedSocket([make_frame() + b"junk"])
    monkeypatch.setattr(rr.select, "select", lambda r, w, x, t: ([sock], [], []))
    ch = rr.CompleteChannel("10.0.2.7")
    ch._reader._connect = lambda: sock
    assert ch.request_data(0.05) is None


def test_async_script_uses_validated_reader_only_when_transmission_disabled():
    src = (ROOT / "examples/dual_cb06_cartesian_async.py").read_text()
    # The channel constructor is ProductionHardware.make_channel: validated reader when disabled.
    body = src.split("def make_channel(self, side, ip):", 1)[1].split("def startup_channel", 1)[0]
    assert "if not TRANSMIT_ENABLED:\n            return CompleteChannel(ip, 5001)" in body
    assert "return rb.CobotData(ip, 5001)" in body
