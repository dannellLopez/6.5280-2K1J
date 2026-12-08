"""A one-tick preview patch relative to the last confirmed image."""
import struct

import numpy as np

from .codec import decode_frame, encode_frame

_ORIGIN = struct.Struct("!HH")


def encode_patch(base, future, quality):
    changed = base != future
    rows = np.flatnonzero(changed.any(axis=(1, 2)))
    if not rows.size:
        return b""
    cols = np.flatnonzero(changed.any(axis=(0, 2)))
    # Match the DCT grid of the confirmed frame.
    y, x = int(rows[0]) // 8 * 8, int(cols[0]) // 8 * 8
    bottom, right = (rows[-1] // 8 + 1) * 8, (cols[-1] // 8 + 1) * 8
    return _ORIGIN.pack(x, y) + encode_frame(future[y:bottom, x:right], quality)


def apply_patch(base, payload):
    if not payload:
        return base
    x, y = _ORIGIN.unpack_from(payload)
    patch = decode_frame(payload[_ORIGIN.size:])
    result = base.copy()
    h, w, _ = patch.shape
    result[y:y + h, x:x + w] = patch
    return result
