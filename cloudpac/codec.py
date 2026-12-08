"""Intra-frame codec. Each frame stands alone so the client can show any one
frame without decoding another.

Pipeline, in order:

1. RGB to YCbCr.
2. 4:2:0 chroma (2x2 box average). Luma stays full resolution.
3. 8x8 DCT on each plane, then JPEG quantization scaled by `quality`.
4. Zigzag order and run-length encoding of the zeros. No Huffman yet.

Wire format, big-endian:

    magic     4s   b"CPAC"
    version   u8   1
    sampling  u8   1 (4:2:0)
    quality   u8   1..95, the quantizer scale
    width     u16
    height    u16

Then planes Y, Cb, Cr. The frame is edge-padded to a multiple of 16. Y is
split into 8x8 blocks in row-major order. Cb and Cr are the subsampled planes,
also in 8x8 blocks. Each block is:

    dc_delta  i16  difference from the previous DC in this plane
    (zero_run u8, amplitude i16) for each later nonzero zigzag coefficient
    (0, 0) is end-of-block, and is omitted when coefficient 63 is nonzero

Samples are level-shifted by 128 before the DCT. Coefficients are rounded to
the nearest integer after dividing by the quant table.
"""

from __future__ import annotations

import array
import struct
from functools import lru_cache

import numpy as np

CODEC_ID = "intra1"
_MAGIC = b"CPAC"
_VERSION = 1
_SAMPLING_420 = 1
_HEADER = struct.Struct("!4sBBBHH")
_BLOCK = 8
_PAD = 16
_MAX_DIM = 4096

# JPEG K.1 tables in natural (u, v) order, not zigzag order.
_LUMA_Q = np.array(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=np.int32,
)
_CHROMA_Q = np.array(
    [
        [17, 18, 24, 47, 99, 99, 99, 99],
        [18, 21, 26, 66, 99, 99, 99, 99],
        [24, 26, 56, 99, 99, 99, 99, 99],
        [47, 66, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
    ],
    dtype=np.int32,
)

# Natural (row-major) index of each zigzag step. zz[k] = block[ZIGZAG[k]].
_ZIGZAG = np.array(
    [
        0, 1, 8, 16, 9, 2, 3, 10,
        17, 24, 32, 25, 18, 11, 4, 5,
        12, 19, 26, 33, 40, 48, 41, 34,
        27, 20, 13, 6, 7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36,
        29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46,
        53, 60, 61, 54, 47, 55, 62, 63,
    ],
    dtype=np.intp,
)

# JFIF full-range conversion. Rows are Y, Cb, Cr. Cb/Cr offsets are applied separately.
_TO_YCBCR = np.array(
    [
        [0.299, 0.587, 0.114],
        [-0.168736, -0.331264, 0.5],
        [0.5, -0.418688, -0.081312],
    ],
    dtype=np.float64,
)
_FROM_YCBCR = np.linalg.inv(_TO_YCBCR)


def _dct_matrix() -> np.ndarray:
    """Orthonormal 8-point DCT-II. Matches the JPEG forward transform."""
    t = np.empty((_BLOCK, _BLOCK), dtype=np.float64)
    for u in range(_BLOCK):
        alpha = 1.0 / np.sqrt(2.0) if u == 0 else 1.0
        for x in range(_BLOCK):
            t[u, x] = 0.5 * alpha * np.cos((2 * x + 1) * u * np.pi / 16.0)
    return t


_T = _dct_matrix()


def _clamp_quality(quality: int) -> int:
    return max(1, min(95, int(quality)))


@lru_cache(maxsize=64)
def _quant_tables(quality: int) -> tuple[np.ndarray, np.ndarray]:
    """IJG quality scale. 50 keeps the JPEG tables; higher is finer."""
    quality = _clamp_quality(quality)
    scale = 5000 // quality if quality < 50 else 200 - quality * 2

    def scale_table(base: np.ndarray) -> np.ndarray:
        table = (base * scale + 50) // 100
        return np.clip(table, 1, 255).astype(np.float64)

    return scale_table(_LUMA_Q), scale_table(_CHROMA_Q)


def _rgb_to_ycbcr(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ycbcr = rgb.astype(np.float64) @ _TO_YCBCR.T
    ycbcr[..., 1] += 128.0
    ycbcr[..., 2] += 128.0
    return ycbcr[..., 0], ycbcr[..., 1], ycbcr[..., 2]


def _ycbcr_to_rgb(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    shifted = np.empty(y.shape + (3,), dtype=np.float64)
    shifted[..., 0] = y
    shifted[..., 1] = cb - 128.0
    shifted[..., 2] = cr - 128.0
    return shifted @ _FROM_YCBCR.T


def _subsample_420(plane: np.ndarray) -> np.ndarray:
    height, width = plane.shape
    grouped = plane.reshape(height // 2, 2, width // 2, 2)
    return grouped.mean(axis=(1, 3))


def _upsample_420(plane: np.ndarray) -> np.ndarray:
    return np.repeat(np.repeat(plane, 2, axis=0), 2, axis=1)


def _pad_frame(rgb: np.ndarray) -> np.ndarray:
    height, width, _ = rgb.shape
    pad_h = (-height) % _PAD
    pad_w = (-width) % _PAD
    if pad_h == 0 and pad_w == 0:
        return np.ascontiguousarray(rgb)
    return np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")


def _to_blocks(plane: np.ndarray) -> np.ndarray:
    height, width = plane.shape
    bh, bw = height // _BLOCK, width // _BLOCK
    view = plane.reshape(bh, _BLOCK, bw, _BLOCK).transpose(0, 2, 1, 3)
    return np.ascontiguousarray(view)


def _from_blocks(blocks: np.ndarray) -> np.ndarray:
    bh, bw, _, _ = blocks.shape
    view = blocks.transpose(0, 2, 1, 3)
    return np.ascontiguousarray(view.reshape(bh * _BLOCK, bw * _BLOCK))


def _dct8(blocks: np.ndarray) -> np.ndarray:
    return np.einsum("ux,...xy,vy->...uv", _T, blocks, _T, optimize=True)


def _idct8(freq: np.ndarray) -> np.ndarray:
    # f = T.T @ F @ T, with _T indexed [u, x].
    return np.einsum("ux,...uv,vy->...xy", _T, freq, _T, optimize=True)


def _zigzag(blocks: np.ndarray) -> np.ndarray:
    flat = blocks.reshape(*blocks.shape[:-2], _BLOCK * _BLOCK)
    return np.ascontiguousarray(flat[..., _ZIGZAG])


def _unzigzag(zz: np.ndarray, bh: int, bw: int) -> np.ndarray:
    natural = np.empty((bh, bw, _BLOCK * _BLOCK), dtype=np.float64)
    natural[..., _ZIGZAG] = zz.reshape(bh, bw, _BLOCK * _BLOCK)
    return natural.reshape(bh, bw, _BLOCK, _BLOCK)


def _rle_encode(zz: np.ndarray) -> bytes:
    """Encode (nblocks, 64) quantized zigzag coefficients.

    Worst case per block is a 16-bit DC delta plus 63 (run, amplitude) tokens.
    """
    rows = zz.tolist()
    raw = bytearray(len(rows) * (2 + 63 * 3))
    o = 0
    prev = 0
    for row in rows:
        dc = row[0]
        delta = dc - prev
        prev = dc
        raw[o] = (delta >> 8) & 0xFF
        raw[o + 1] = delta & 0xFF
        o += 2
        i = 1
        while i < 64:
            run = 0
            while i < 64 and row[i] == 0:
                run += 1
                i += 1
            if i == 64:
                raw[o] = 0
                raw[o + 1] = 0
                raw[o + 2] = 0
                o += 3
                break
            amp = row[i]
            raw[o] = run
            raw[o + 1] = (amp >> 8) & 0xFF
            raw[o + 2] = amp & 0xFF
            o += 3
            i += 1
    return bytes(raw[:o])


def _rle_decode(buf: memoryview, offset: int, nblocks: int) -> tuple[np.ndarray, int]:
    flat = array.array("h", [0]) * (nblocks * 64)
    limit = len(buf)
    base = 0
    prev = 0
    for _ in range(nblocks):
        if offset + 2 > limit:
            raise ValueError("truncated intra frame")
        delta = (buf[offset] << 8) | buf[offset + 1]
        if delta >= 0x8000:
            delta -= 0x10000
        offset += 2
        prev += delta
        if prev < -32768 or prev > 32767:
            raise ValueError("DC coefficient out of range")
        flat[base] = prev
        i = 1
        while i < 64:
            if offset + 3 > limit:
                raise ValueError("truncated intra frame")
            run = buf[offset]
            amplitude = (buf[offset + 1] << 8) | buf[offset + 2]
            if amplitude >= 0x8000:
                amplitude -= 0x10000
            offset += 3
            if run == 0 and amplitude == 0:
                break
            i += run
            if i >= 64:
                raise ValueError("bad RLE run")
            flat[base + i] = amplitude
            i += 1
        base += 64
    coeffs = np.frombuffer(flat, dtype=np.int16).reshape(nblocks, 64).copy()
    return coeffs, offset


def _encode_plane(plane: np.ndarray, table: np.ndarray) -> bytes:
    blocks = _to_blocks(plane)
    quantized = np.rint(_dct8(blocks - 128.0) / table).astype(np.int16)
    return _rle_encode(_zigzag(quantized).reshape(-1, 64))


def _decode_plane(buf: memoryview, offset: int, height: int, width: int, table: np.ndarray) -> tuple[np.ndarray, int]:
    bh, bw = height // _BLOCK, width // _BLOCK
    zz, offset = _rle_decode(buf, offset, bh * bw)
    freq = _unzigzag(zz, bh, bw) * table
    spatial = _from_blocks(_idct8(freq) + 128.0)
    return spatial, offset


def _as_rgb(rgb: np.ndarray) -> np.ndarray:
    frame = np.asarray(rgb)
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError(f"expected uint8 HxWx3, got {frame.dtype} {frame.shape}")
    height, width, _ = frame.shape
    if height < 1 or width < 1 or height > _MAX_DIM or width > _MAX_DIM:
        raise ValueError(f"frame size {width}x{height} is out of range")
    return frame


def encode_frame(rgb: np.ndarray, quality: int = 80) -> bytes:
    frame = _pad_frame(_as_rgb(rgb))
    height, width, _ = np.asarray(rgb).shape
    quality = _clamp_quality(quality)
    y, cb, cr = _rgb_to_ycbcr(frame)
    luma_q, chroma_q = _quant_tables(quality)
    payload = bytearray(_HEADER.pack(_MAGIC, _VERSION, _SAMPLING_420, quality, width, height))
    payload += _encode_plane(y, luma_q)
    payload += _encode_plane(_subsample_420(cb), chroma_q)
    payload += _encode_plane(_subsample_420(cr), chroma_q)
    return bytes(payload)


def decode_frame(data: bytes) -> np.ndarray:
    if len(data) < _HEADER.size or data[:4] != _MAGIC:
        raise ValueError("not an intra1 frame")
    magic, version, sampling, quality, width, height = _HEADER.unpack_from(data)
    if magic != _MAGIC or version != _VERSION or sampling != _SAMPLING_420:
        raise ValueError("unsupported intra frame")
    if not (1 <= width <= _MAX_DIM and 1 <= height <= _MAX_DIM and 1 <= quality <= 95):
        raise ValueError("bad intra frame header")
    padded_h = height + (-height % _PAD)
    padded_w = width + (-width % _PAD)
    luma_q, chroma_q = _quant_tables(quality)
    buf = memoryview(data)
    offset = _HEADER.size
    y, offset = _decode_plane(buf, offset, padded_h, padded_w, luma_q)
    cb, offset = _decode_plane(buf, offset, padded_h // 2, padded_w // 2, chroma_q)
    cr, offset = _decode_plane(buf, offset, padded_h // 2, padded_w // 2, chroma_q)
    if offset != len(data):
        raise ValueError("trailing bytes in intra frame")
    rgb = _ycbcr_to_rgb(y, _upsample_420(cb), _upsample_420(cr))
    return np.clip(np.rint(rgb[:height, :width]), 0, 255).astype(np.uint8)
