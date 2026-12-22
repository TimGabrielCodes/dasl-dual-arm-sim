"""Read-only guard tests for the physical RB-Y1 leader path.

No hardware is used. Packets are produced by the DYNAMIXEL SDK's own
encoder (PacketHandler.txPacket and helpers) and captured by a fake port,
so the guard is exercised against real SDK byte output, including the
SDK's own (known-faulty) byte-stuffing behaviour.
"""

import unittest
from pathlib import Path

from dynamixel_sdk import GroupSyncRead, PacketHandler

from dasl_rb5_sim.inputs.leader_hardware import (
    ReadOnlyViolation,
    check_packet,
    crc16,
    install_read_only,
    parse_packet,
)

PH = PacketHandler(2.0)

HEADER = b"\xff\xff\xfd\x00"


class CapturePort:
    """Stands in for dynamixel_sdk.PortHandler at the byte level.

    writePort records the bytes the SDK would transmit. Receive calls
    return nothing, so every read transaction ends as a fast timeout.
    """

    def __init__(self):
        self.is_using = False
        self.sent = []

    def clearPort(self):
        pass

    def writePort(self, packet):
        self.sent.append(bytes(packet))
        return len(packet)

    def readPort(self, length):
        return b""

    def getBytesAvailable(self):
        return 0

    def setPacketTimeout(self, length):
        pass

    def setPacketTimeoutMillis(self, msec):
        pass

    def isPacketTimeout(self):
        return True


def guarded_port():
    port = CapturePort()
    install_read_only(port)
    return port


def encode(dxl_id, instruction, params=b""):
    """Build a packet with the SDK's txPacket encoder (stuffing and CRC applied)."""
    length = len(params) + 3
    buf = [0] * (length + 7)
    buf[4] = dxl_id
    buf[5] = length & 0xFF
    buf[6] = length >> 8
    buf[7] = instruction
    buf[8:8 + len(params)] = list(params)
    port = CapturePort()
    result = PH.txPacket(port, buf)
    assert result == 0, result
    return port.sent[-1]


def raw_packet(dxl_id, instruction, params=b""):
    """Build a packet with a correct CRC but no SDK involvement."""
    length = len(params) + 3
    body = bytes([*HEADER, dxl_id, length & 0xFF, length >> 8, instruction, *params])
    crc = crc16(body)
    return body + bytes([crc & 0xFF, crc >> 8])


class CrcTests(unittest.TestCase):
    def test_independent_crc_matches_sdk_on_sdk_packets(self):
        samples = [
            encode(1, 1),
            encode(0x80, 2, b"\x84\x00\x04\x00"),
            encode(0xFE, 130, b"\x84\x00\x04\x00\x00\x01"),
        ]
        for packet in samples:
            self.assertEqual(crc16(packet[:-2]), packet[-2] | (packet[-1] << 8))

    def test_known_ping_vector(self):
        # Protocol 2 PING for ID 1 with the standard DYNAMIXEL CRC.
        self.assertEqual(
            encode(1, 1).hex(" "),
            "ff ff fd 00 01 03 00 01 19 4e",
        )


class AllowedSdkPacketTests(unittest.TestCase):
    """Packets the leader path legitimately sends must pass the guard."""

    def test_ping_for_every_leader_id_passes(self):
        port = guarded_port()
        for dxl_id in [*range(14), 0x80, 0x81]:
            port.is_using = False
            PH.ping(port, dxl_id)
        self.assertEqual(len(port.sent), 16)

    def test_present_position_read_for_both_tools_passes(self):
        port = guarded_port()
        for tool in (0x80, 0x81):
            port.is_using = False
            PH.read4ByteTxRx(port, tool, 132)
        self.assertEqual(len(port.sent), 2)
        self.assertEqual(port.sent[0][8:12], b"\x84\x00\x04\x00")

    def test_sync_read_of_all_fourteen_joints_passes(self):
        port = guarded_port()
        sync = GroupSyncRead(port, PH, 132, 4)
        for dxl_id in range(14):
            sync.addParam(dxl_id)
        sync.txPacket()
        self.assertEqual(len(port.sent), 1)
        packet = port.sent[0]
        self.assertEqual(packet[4], 0xFE)
        self.assertEqual(packet[7], 130)

    def test_sdk_encoding_is_what_the_guard_parses(self):
        parsed = parse_packet(encode(0x80, 2, b"\x84\x00\x04\x00"))
        self.assertEqual(parsed.dxl_id, 0x80)
        self.assertEqual(parsed.instruction, 2)
        self.assertEqual(parsed.params, b"\x84\x00\x04\x00")


class BlockedOperationTests(unittest.TestCase):
    """Every SDK write path must raise before any byte is transmitted."""

    def assertBlocked(self, call):
        port = guarded_port()
        with self.assertRaises(ReadOnlyViolation):
            call(port)
        self.assertEqual(port.sent, [])

    def test_write4byte_is_blocked(self):
        self.assertBlocked(lambda p: PH.write4ByteTxRx(p, 1, 116, 0))

    def test_write1byte_is_blocked(self):
        self.assertBlocked(lambda p: PH.write1ByteTxRx(p, 1, 64, 1))

    def test_write_tx_only_is_blocked(self):
        self.assertBlocked(lambda p: PH.writeTxOnly(p, 1, 116, 4, [0, 0, 0, 0]))

    def test_torque_enable_write_is_blocked(self):
        self.assertBlocked(lambda p: PH.write1ByteTxRx(p, 0x80, 64, 1))

    def test_sync_write_is_blocked(self):
        self.assertBlocked(lambda p: PH.syncWriteTxOnly(p, 116, 4, [1, 0, 0, 0, 0], 5))

    def test_reboot_is_blocked(self):
        self.assertBlocked(lambda p: PH.reboot(p, 1))

    def test_factory_reset_is_blocked(self):
        self.assertBlocked(lambda p: PH.factoryReset(p, 1, 0xFF))

    def test_clear_is_blocked(self):
        self.assertBlocked(lambda p: PH.clearMultiTurn(p, 1))

    def test_action_is_blocked(self):
        self.assertBlocked(lambda p: PH.action(p, 0xFE))


class MalformedPacketTests(unittest.TestCase):
    """The guard must reject malformed bytes even when they look like reads."""

    def good(self):
        return bytearray(encode(1, 1))

    def assertRejected(self, data):
        with self.assertRaises(ReadOnlyViolation):
            check_packet(bytes(data))

    def test_valid_ping_is_accepted(self):
        check_packet(bytes(self.good()))

    def test_empty_input_rejected(self):
        self.assertRejected(b"")

    def test_truncated_packet_rejected(self):
        self.assertRejected(self.good()[:-1])

    def test_trailing_byte_rejected(self):
        self.assertRejected(self.good() + b"\x00")

    def test_two_concatenated_packets_rejected(self):
        packet = bytes(self.good())
        self.assertRejected(packet + packet)

    def test_bad_header_rejected(self):
        data = self.good()
        data[2] = 0xFC
        self.assertRejected(data)

    def test_protocol1_header_rejected(self):
        data = bytearray(encode(1, 1))
        data[0] = 0xAA
        self.assertRejected(data)

    def test_nonzero_reserved_byte_rejected(self):
        data = self.good()
        data[3] = 0x01
        self.assertRejected(data)

    def test_bad_crc_rejected(self):
        data = self.good()
        data[-1] ^= 0x01
        self.assertRejected(data)

    def test_length_field_mismatch_rejected(self):
        data = self.good()
        data[5] += 1
        self.assertRejected(data)

    def test_length_below_minimum_rejected(self):
        data = self.good()
        data[5] = 2
        data[6] = 0
        self.assertRejected(data)

    def test_non_bytes_input_rejected(self):
        with self.assertRaises(ReadOnlyViolation):
            check_packet([0xFF, 0xFF])

    def test_disallowed_id_rejected(self):
        self.assertRejected(raw_packet(0x20, 1))

    def test_ping_with_parameters_rejected(self):
        self.assertRejected(raw_packet(1, 1, b"\x00"))

    def test_read_of_other_address_rejected(self):
        # Address 64 is the torque-enable register on this servo family.
        self.assertRejected(raw_packet(0x80, 2, b"\x40\x00\x01\x00"))

    def test_read_of_other_length_rejected(self):
        self.assertRejected(raw_packet(0x80, 2, b"\x84\x00\x01\x00"))

    def test_read_with_broadcast_id_rejected(self):
        self.assertRejected(raw_packet(0xFE, 2, b"\x84\x00\x04\x00"))

    def test_sync_read_with_tool_id_rejected(self):
        self.assertRejected(raw_packet(0xFE, 130, b"\x84\x00\x04\x00\x80"))

    def test_sync_read_with_out_of_range_id_rejected(self):
        self.assertRejected(raw_packet(0xFE, 130, b"\x84\x00\x04\x00\x0e"))

    def test_sync_read_without_ids_rejected(self):
        self.assertRejected(raw_packet(0xFE, 130, b"\x84\x00\x04\x00"))

    def test_sync_read_with_non_broadcast_id_rejected(self):
        self.assertRejected(raw_packet(0x01, 130, b"\x84\x00\x04\x00\x00"))

    def test_sync_read_with_duplicate_id_rejected(self):
        self.assertRejected(raw_packet(0xFE, 130, b"\x84\x00\x04\x00\x00\x00"))

    def test_disallowed_opcodes_rejected(self):
        for instruction in (3, 4, 5, 8, 16, 85, 131, 146, 147):
            with self.subTest(instruction=instruction):
                self.assertRejected(raw_packet(1, instruction))


class StuffingTests(unittest.TestCase):
    """Protocol 2 byte stuffing: FF FF FD inside the body is followed by FD."""

    def test_correctly_stuffed_write_is_parsed_with_payload_restored(self):
        # Body: WRITE(3), address 0x0A 0x00, payload FF FF FD.
        # On the wire the payload is stuffed to FF FF FD FD.
        params = b"\x0a\x00\xff\xff\xfd\xfd"
        packet = raw_packet(1, 3, params)
        parsed = parse_packet(packet)
        self.assertEqual(parsed.instruction, 3)
        self.assertEqual(parsed.params, b"\x0a\x00\xff\xff\xfd")

    def test_correctly_stuffed_write_is_rejected_by_opcode(self):
        packet = raw_packet(1, 3, b"\x0a\x00\xff\xff\xfd\xfd")
        with self.assertRaises(ReadOnlyViolation):
            check_packet(packet)

    def test_unstuffed_header_pattern_in_body_is_rejected(self):
        # FF FF FD not followed by FD is a malformed packet.
        packet = raw_packet(1, 3, b"\x0a\x00\xff\xff\xfd\x01")
        with self.assertRaises(ReadOnlyViolation):
            check_packet(packet)

    def test_sdk_does_not_stuff_payload_and_guard_refuses_it(self):
        # Finding: the SDK's addStuffing rebinds a local list, so the
        # caller's buffer is sent without stuffing. The guard therefore
        # rejects any SDK write whose body contains FF FF FD.
        port = guarded_port()
        with self.assertRaises(ReadOnlyViolation):
            PH.writeTxOnly(port, 1, 10, 3, [0xFF, 0xFF, 0xFD])
        self.assertEqual(port.sent, [])

    def test_stuffing_of_read_params_cannot_hide_an_opcode(self):
        # A header pattern inside a read's parameters must not change which
        # instruction the guard sees (instruction is always byte 7).
        packet = raw_packet(0x80, 2, b"\xff\xff\xfd\xfd")
        with self.assertRaises(ReadOnlyViolation):
            check_packet(packet)


class StaticInventoryTests(unittest.TestCase):
    """Defense in depth: hardware code must not reference write or torque operations.

    Only identifiers in code are checked (names, attributes, imports),
    not comments or docstrings.
    """

    FORBIDDEN = {
        "write1ByteTxRx", "write2ByteTxRx", "write4ByteTxRx",
        "writeTxOnly", "writeTxRx", "syncWriteTxOnly", "syncWriteTxRx",
        "bulkWriteTxOnly", "reboot", "factoryReset", "clearMultiTurn",
        "action", "ADDR_TORQUE", "TORQUE_ENABLE", "regWrite",
        "INST_WRITE", "INST_REG_WRITE", "INST_ACTION", "ser",
    }

    @staticmethod
    def identifiers(path):
        import ast

        tree = ast.parse(path.read_text())
        found = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                found.add(node.id)
            elif isinstance(node, ast.Attribute):
                found.add(node.attr)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                found.update(alias.name for alias in node.names)
        return found

    def test_hardware_modules_reference_no_write_or_torque_operation(self):
        root = Path(__file__).resolve().parents[1] / "src" / "dasl_rb5_sim" / "inputs"
        for name in ("leader_hardware.py", "leader_diagnostics.py"):
            with self.subTest(module=name):
                overlap = self.identifiers(root / name) & self.FORBIDDEN
                self.assertEqual(overlap, set())


if __name__ == "__main__":
    unittest.main()
