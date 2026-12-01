"""Listen to replies already elicited by the project encoder gateway on the NUC."""
import json
import select
import socket
import struct
import sys
import time
from contextlib import ExitStack

BUSES = ("can0", "can1")
IDS = range(0x11, 0x19)
# Linux SO_TIMESTAMPNS on the lab's 64-bit NUC. The kernel timestamps reception.
TIMESTAMPNS = getattr(socket, "SO_TIMESTAMPNS", 35)
TIMESPEC = struct.Struct("@ll")
RXQ_OVFL = getattr(socket, "SO_RXQ_OVFL", 40)
MAX_AGE_NS = 250_000_000


def decode_reply(packet):
    if len(packet) not in (16, 72):  # struct can_frame or canfd_frame
        raise ValueError("invalid CAN frame size")
    can_id, length = struct.unpack_from("=IB", packet)
    if can_id not in IDS or length != 8 or packet[8] & 15 != can_id - 0x10:
        raise ValueError("unexpected motor reply ID, DLC or motor index")
    # Parameter query replies share the feedback IDs and have no drive-state nibble.
    if packet[8] == can_id - 0x10 and packet[9] == 0 and packet[10] in (0x33, 0x55):
        return None
    return can_id, packet[8] >> 4


def watch():
    with ExitStack() as stack:
        sockets = {}
        for bus in BUSES:
            sock = stack.enter_context(socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW))
            sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FD_FRAMES, 1)
            # CAN_ERR_FLAG in a filter mask selects the kernel's error-frame list.
            mask = socket.CAN_EFF_FLAG | socket.CAN_RTR_FLAG | socket.CAN_SFF_MASK
            filters = b"".join(struct.pack("=II", i, mask) for i in IDS)
            sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, filters)
            sock.setsockopt(socket.SOL_SOCKET, TIMESTAMPNS, 1)
            sock.setsockopt(socket.SOL_SOCKET, RXQ_OVFL, 1)
            sock.bind((bus,))
            sockets[sock] = bus
        seen = {}
        started = time.monotonic()
        last_report = 0.0
        while True:
            ready, _, _ = select.select(list(sockets), [], [], .025)
            for sock in ready:
                packet, ancillary, flags, _ = sock.recvmsg(72, socket.CMSG_SPACE(TIMESPEC.size) + socket.CMSG_SPACE(4))
                if flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC) or any(
                        level == socket.SOL_SOCKET and kind == RXQ_OVFL and struct.unpack("=I", buf)[0]
                        for level, kind, buf in ancillary):
                    raise ValueError(f"{sockets[sock]} dropped motor feedback")
                reply = decode_reply(packet)
                if reply is None:
                    continue
                motor, status = reply
                key = (sockets[sock], motor)
                if status != 0:
                    raise ValueError(f"{key[0]} 0x{motor:02x}: drive status {status}, expected disabled (0)")
                sec, nsec = next(TIMESPEC.unpack(buf) for level, kind, buf in ancillary
                                 if level == socket.SOL_SOCKET and kind == TIMESTAMPNS)
                seen[key] = sec * 10**9 + nsec
            now = time.time_ns()
            missing = [(bus, hex(i)) for bus in BUSES for i in IDS
                       if not 0 <= now - seen.get((bus, i), 0) <= MAX_AGE_NS]
            if missing:
                if last_report or time.monotonic() - started > 4:
                    raise ValueError(f"missing fresh disabled-state feedback: {missing}")
            elif time.monotonic() - last_report >= .1:
                print(json.dumps({"oldest_motor_stamp_ns": min(seen.values())}), flush=True)
                last_report = time.monotonic()


if __name__ == "__main__":
    try:
        watch()
    except (OSError, ValueError, StopIteration) as exc:
        print(json.dumps({"error": str(exc) or "missing kernel receive timestamp"}), flush=True)
        sys.exit(1)
