"""A one-tick preview patch relative to the parent image the client already holds.

Two self-describing patch formats share one decoder (`apply_patch`):

* bounding box (default): ``u16 x, u16 y`` followed by one intra-coded crop that
  covers every changed pixel. Cheap when changes are local, but two distant
  changes (for example Pac-Man and a ghost) force a crop that spans both.
* changed blocks (`blocks=True`): only the 8x8 blocks that differ from the
  parent are sent. Layout::

      u16  0xFFFF            marker (an origin x of 65535 is impossible)
      u8   version = 1
      varint  N              number of changed blocks
      varint  gap * N        block index gaps: idx - previous idx - 1, in
                             row-major order over the padded 8x8 block grid
      bytes                  intra-coded mosaic of the N blocks, packed
                             row-major, `cols` blocks per row (see _mosaic_cols)

  The mosaic is coded with the ordinary intra codec at the same quality, so the
  DCT grid of every block is unchanged.

The parent is whatever image the client reconstructs for the preview's parent:
the confirmed frame, or the parent tree node when a path is applied step by step.
"""
import struct

import numpy as np

from .codec import decode_frame, encode_frame

_ORIGIN = struct.Struct("!HH")
_BLOCK = 8
_BLOCKS_MARKER = 0xFFFF
_BLOCKS_VERSION = 1
_MARKER_HEADER = struct.Struct("!HB")


def _extent(base, future):
    """Block-aligned (top, bottom, left, right) around every changed pixel, or None."""
    changed = base != future
    rows = np.flatnonzero(changed.any(axis=(1, 2)))
    if not rows.size:
        return None
    cols = np.flatnonzero(changed.any(axis=(0, 2)))
    # Match the DCT grid of the confirmed frame.
    return (int(rows[0]) // _BLOCK * _BLOCK, (int(rows[-1]) // _BLOCK + 1) * _BLOCK,
            int(cols[0]) // _BLOCK * _BLOCK, (int(cols[-1]) // _BLOCK + 1) * _BLOCK)


def _bbox_patch(future, extent, quality):
    top, bottom, left, right = extent
    return _ORIGIN.pack(left, top) + encode_frame(future[top:bottom, left:right], quality)


def _put_varint(out: bytearray, value: int) -> None:
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)


def _get_varint(data, pos: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        if pos >= len(data) or shift > 28:
            raise ValueError("truncated block patch")
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, pos
        shift += 7


def _grid(height: int, width: int) -> tuple[int, int]:
    return -(-height // _BLOCK), -(-width // _BLOCK)


def _mosaic_cols(count: int) -> int:
    """Blocks per mosaic row. Even, so the mosaic width is a multiple of 16 and
    the codec's edge padding adds no blocks; capped to keep the mosaic compact."""
    cols = 2
    while cols * cols < count and cols < 32:
        cols += 2
    return cols


def _tiles(image, gh: int, gw: int) -> np.ndarray:
    """View an image, edge-padded to whole blocks, as (gh * gw, 8, 8, 3) tiles."""
    height, width, _ = image.shape
    pad_h, pad_w = gh * _BLOCK - height, gw * _BLOCK - width
    if pad_h or pad_w:
        image = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    return image.reshape(gh, _BLOCK, gw, _BLOCK, 3).swapaxes(1, 2).reshape(gh * gw, _BLOCK, _BLOCK, 3)


def changed_blocks(base, future) -> np.ndarray:
    """Row-major indices of the 8x8 blocks where `future` differs from `base`."""
    gh, gw = _grid(*base.shape[:2])
    diff = _tiles(base, gh, gw) != _tiles(future, gh, gw)
    return np.flatnonzero(diff.reshape(len(diff), -1).any(axis=1))


def _block_patch(future, indices, shape, quality):
    gh, gw = _grid(*shape[:2])
    tiles = _tiles(future, gh, gw)[indices]
    cols = _mosaic_cols(len(indices))
    rows = -(-len(indices) // cols)
    if len(indices) < rows * cols:
        # Pad with copies of the last block: flat edges cost almost nothing.
        tiles = np.concatenate([tiles, np.repeat(tiles[-1:], rows * cols - len(indices), axis=0)])
    mosaic = tiles.reshape(rows, cols, _BLOCK, _BLOCK, 3).swapaxes(1, 2).reshape(
        rows * _BLOCK, cols * _BLOCK, 3)
    out = bytearray(_MARKER_HEADER.pack(_BLOCKS_MARKER, _BLOCKS_VERSION))
    _put_varint(out, len(indices))
    previous = -1
    for index in indices.tolist():
        _put_varint(out, index - previous - 1)
        previous = index
    return bytes(out) + encode_frame(np.ascontiguousarray(mosaic), quality)


def encode_patch(base, future, quality, *, blocks=False):
    """Encode `future` against `base`. `blocks=True` sends only changed 8x8 blocks.

    The block form is used only when it is the smaller of the two; an empty
    payload means the images are identical.
    """
    extent = _extent(base, future)
    if extent is None:
        return b""
    box = _bbox_patch(future, extent, quality)
    if not blocks:
        return box
    top, bottom, left, right = extent
    indices = changed_blocks(base, future)
    if len(indices) * _BLOCK * _BLOCK >= (bottom - top) * (right - left):
        return box  # the changed blocks already fill their bounding box
    sparse = _block_patch(future, indices, base.shape, quality)
    return sparse if len(sparse) < len(box) else box


def apply_patch(base, payload):
    """Apply either patch format to `base`; returns a new image."""
    if not payload:
        return base
    marker, version = _MARKER_HEADER.unpack_from(payload) if len(payload) >= 3 else (0, 0)
    if marker == _BLOCKS_MARKER:
        if version != _BLOCKS_VERSION:
            raise ValueError(f"unsupported block patch version {version}")
        return _apply_block_patch(base, payload)
    if len(payload) <= _ORIGIN.size:
        raise ValueError("truncated preview patch")
    x, y = _ORIGIN.unpack_from(payload)
    patch = decode_frame(payload[_ORIGIN.size:])
    result = base.copy()
    h, w, _ = patch.shape
    result[y:y + h, x:x + w] = patch
    return result


def _apply_block_patch(base, payload):
    gh, gw = _grid(*base.shape[:2])
    pos = _MARKER_HEADER.size
    count, pos = _get_varint(payload, pos)
    if not 0 < count <= gh * gw:
        raise ValueError("invalid block patch")
    indices, previous = [], -1
    for _ in range(count):
        gap, pos = _get_varint(payload, pos)
        previous += gap + 1
        indices.append(previous)
    if previous >= gh * gw:
        raise ValueError("block patch index out of range")
    mosaic = decode_frame(payload[pos:])
    cols = _mosaic_cols(count)
    rows = -(-count // cols)
    if mosaic.shape[:2] != (rows * _BLOCK, cols * _BLOCK):
        raise ValueError("block patch mosaic has the wrong size")
    tiles = mosaic.reshape(rows, _BLOCK, cols, _BLOCK, 3).swapaxes(1, 2).reshape(
        rows * cols, _BLOCK, _BLOCK, 3)[:count]
    height, width, _ = base.shape
    canvas = _tiles(base, gh, gw).copy()
    canvas[indices] = tiles
    full = canvas.reshape(gh, gw, _BLOCK, _BLOCK, 3).swapaxes(1, 2).reshape(gh * _BLOCK, gw * _BLOCK, 3)
    return np.ascontiguousarray(full[:height, :width])
