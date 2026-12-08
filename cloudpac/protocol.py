"""Wire protocol: length-prefixed binary messages over one TCP connection.

    message := type:u8  length:u32  payload[length]          (network byte order)

The layout below is the stable contract. A new game changes the HELLO control
catalog (how many buttons, their labels, select_one vs hold_many). It does not
need a new INPUT layout. Readers ignore unknown HELLO keys, unknown message
types, and bytes trailing a known payload, so fields can be appended later.

Message types
    HELLO     json.
              client -> server first: {"proto", "client"}
              server -> client: {"proto", "game", "width", "height", "fps", "codec",
                "controls": {"mode": "select_one"|"hold_many",
                             "buttons": [{"id": int, "label": str, "keys": [str, ...]}]}
              }
    INPUT     client -> server. The set replaces the previous set; the server
              keeps the set with the highest seq.
              seq:u32  client_ts:f64  count:u16  ids:u16[count]
    FRAME     server -> client: FrameHeader + intra1 image bytes
              (4:4:4 chroma, 8x8 DCT, quantized zigzag RLE; see codec.py)
    FEEDBACK  client -> server: periodic receive statistics (input for
              server-side netmon + future adaptive pacing / bitrate).
              Payload: last_tick:u32 frames:u32 bytes:u64 interval_ms:u32
              [echo_server_ts:f64]. The optional echo is the server_ts of the
              latest displayed frame so the server can estimate RTT.
    INPUT_STATUS server -> client JSON: seq, status (applied|superseded), tick.
              Optional evaluation events; HELLO advertises input_status=true.
    BYE       either direction, empty payload.

FRAME header fields map onto the spec's "frames tagged with the starting game
state, input sequence, and display deadline":
    tick         game tick this frame depicts
    base_tick    tick of the game state it was rendered from (== tick for
                 non-speculative frames; earlier for speculative ones)
    input_seq    highest client input seq applied to the state shown; the
                 client uses this to measure input-to-display latency
    deadline_ms  how long after server_ts the frame is still useful
    With client HELLO preview_v1=true, the server advertises preview_buttons.
    Speculative FRAME branch_id indexes this array (1-based). Its input_seq is
    the confirmed base sequence. Its payload is an empty patch for unchanged
    pixels or x:u16 y:u16 followed by an independent intra-coded rectangle.
    Negotiated preview_alias_v1 allows a one-byte reference to an earlier
    nonempty sibling patch from the same base, identified by branch_id.
    flags        bit 0: speculative, bit 1: sibling patch reference
    branch_id    which speculative alternative (0 = the actual state)
"""

from __future__ import annotations

import asyncio
import json
import struct
from dataclasses import dataclass

from .controls import MAX_BUTTONS

PROTO_VERSION = 2

MSG_HELLO = 1
MSG_INPUT = 2
MSG_FRAME = 3
MSG_FEEDBACK = 4
MSG_BYE = 5
MSG_INPUT_STATUS = 6  # JSON: seq, status (applied|superseded), tick

FLAG_SPECULATIVE = 0x01
# Negotiated preview_alias_v1: payload is the full patch's branch_id (u8), same base.
FLAG_PREVIEW_ALIAS = 0x02

_MSG = struct.Struct("!BI")
_INPUT_HEAD = struct.Struct("!IdH")  # seq, client_ts, count; ids follow, trailing bytes ignored
_FRAME = struct.Struct("!IIIdIBB")
_FEEDBACK = struct.Struct("!IIQI")
_FEEDBACK_ECHO = struct.Struct("!d")  # optional trailing echo_server_ts

MAX_PAYLOAD = 16 * 1024 * 1024


@dataclass
class FrameHeader:
    tick: int
    base_tick: int
    input_seq: int
    server_ts: float
    deadline_ms: int
    flags: int = 0
    branch_id: int = 0

    @property
    def speculative(self) -> bool:
        return bool(self.flags & FLAG_SPECULATIVE)


@dataclass
class Feedback:
    last_tick: int
    frames_received: int
    bytes_received: int
    interval_ms: int
    echo_server_ts: float = 0.0


def pack_message(msg_type: int, payload: bytes = b"") -> bytes:
    return _MSG.pack(msg_type, len(payload)) + payload


async def read_message(reader: asyncio.StreamReader) -> tuple[int, bytes]:
    head = await reader.readexactly(_MSG.size)
    msg_type, length = _MSG.unpack(head)
    if length > MAX_PAYLOAD:
        raise ValueError(f"payload too large: {length}")
    payload = await reader.readexactly(length) if length else b""
    return msg_type, payload


def pack_hello(**fields) -> bytes:
    return pack_message(MSG_HELLO, json.dumps({"proto": PROTO_VERSION, **fields}).encode())


def unpack_hello(payload: bytes) -> dict:
    return json.loads(payload.decode())


def pack_input(seq: int, buttons, client_ts: float) -> bytes:
    ids = tuple(int(b) for b in buttons)
    if len(ids) > MAX_BUTTONS:
        raise ValueError(f"too many buttons in one input: {len(ids)}")
    if any(i < 0 or i > 0xFFFF for i in ids):
        raise ValueError("button id out of range 0..65535")
    payload = _INPUT_HEAD.pack(seq, float(client_ts), len(ids))
    if ids:
        payload += struct.pack(f"!{len(ids)}H", *ids)
    return pack_message(MSG_INPUT, payload)


def unpack_input(payload: bytes) -> tuple[int, float, tuple[int, ...]]:
    """Return (seq, client_ts, button ids). Bytes after the ids are ignored."""
    if len(payload) < _INPUT_HEAD.size:
        raise ValueError("short INPUT payload")
    seq, client_ts, count = _INPUT_HEAD.unpack_from(payload)
    if count > MAX_BUTTONS:
        raise ValueError(f"too many buttons in one input: {count}")
    end = _INPUT_HEAD.size + count * 2
    if len(payload) < end:
        raise ValueError("short INPUT payload")
    ids = struct.unpack_from(f"!{count}H", payload, _INPUT_HEAD.size) if count else ()
    return seq, float(client_ts), ids


def pack_frame(header: FrameHeader, image: bytes) -> bytes:
    h = _FRAME.pack(
        header.tick, header.base_tick, header.input_seq, header.server_ts,
        header.deadline_ms, header.flags, header.branch_id,
    )  # fmt: skip
    return pack_message(MSG_FRAME, h + image)


def unpack_frame(payload: bytes) -> tuple[FrameHeader, bytes]:
    fields = _FRAME.unpack_from(payload)
    return FrameHeader(*fields), payload[_FRAME.size :]


def pack_feedback(fb: Feedback) -> bytes:
    payload = _FEEDBACK.pack(fb.last_tick, fb.frames_received, fb.bytes_received, fb.interval_ms)
    if fb.echo_server_ts > 0.0:
        payload += _FEEDBACK_ECHO.pack(float(fb.echo_server_ts))
    return pack_message(MSG_FEEDBACK, payload)


def unpack_feedback(payload: bytes) -> Feedback:
    """Parse FEEDBACK. Extra trailing bytes beyond the known layout are ignored."""
    if len(payload) < _FEEDBACK.size:
        raise ValueError("short FEEDBACK payload")
    last_tick, frames_received, bytes_received, interval_ms = _FEEDBACK.unpack_from(payload)
    echo = 0.0
    if len(payload) >= _FEEDBACK.size + _FEEDBACK_ECHO.size:
        (echo,) = _FEEDBACK_ECHO.unpack_from(payload, _FEEDBACK.size)
    return Feedback(last_tick, frames_received, bytes_received, interval_ms, float(echo))
