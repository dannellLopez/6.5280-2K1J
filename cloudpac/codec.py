"""Stream video codec with I-frames (intra) and P-frames (inter residuals).

Standalone `encode_frame` / `decode_frame` are always intra. `StreamCodec`
defaults to a periodic I-frame every `_KEYFRAME_INTERVAL` frames, with
block-skipping P-frames in between.

Pipeline, in order:

1. RGB to YCbCr.
2. 4:4:4 chroma by default (sampling 0). 4:2:0 (sampling 1) is available for
   bandwidth experiments but smears GBA pixel art.
3. 8x8 DCT on each plane. Chroma uses the chroma quant table at 4:2:0.
4. Zigzag + one entropy path per frame: Huffman for intras and busy inters,
   raw RLE for sparse inters. Near-equal inter blocks (small L1) are skipped.
   No dual raw/Huffman size bake-off.

Wire format, big-endian:

    magic     4s   b"CPAC"
    version   u8   1 raw intra, 2 raw difference, 3 Huffman intra, 4 Huffman difference
    sampling  u8   0 (4:4:4) or 1 (4:2:0)
    quality   u8   1..95, the quantizer scale
    width     u16
    height    u16

Version 5 carries zlib-compressed, pixel-exact RGB bytes. DCT versions carry planes Y, Cb, Cr. The frame is edge-padded to a multiple of 16. Each plane
is split into 8x8 blocks in row-major order. At 4:4:4 the color planes are full
resolution; at 4:2:0 they are 2x2 box-averaged. Each block is:

    dc_delta  i16  difference from the previous DC in this plane
    (zero_run u8, amplitude i16) for each later nonzero zigzag coefficient
    (0, 0) is end-of-block, and is omitted when coefficient 63 is nonzero

Samples are level-shifted by 128 before the DCT. Coefficients are rounded to
the nearest integer after dividing by the quant table.
"""

from __future__ import annotations

import array
import ctypes
import struct
import zlib
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

CODEC_ID = "intra1"


def _native_library():
    """Load the native codec when it has been built.

    Windows: native/intra.dll
    macOS:   native/libintra.dylib
    Linux:   native/libintra.so

    From the repo root::

        c++ -O3 -shared -std=c++17 -DINTRA_BUILD -I native -o native/libintra.dylib native/intra.cpp

    On Windows the output name is native/intra.dll. INTRA_THREADS sets the
    worker count (default 8).
    """
    if sys.platform == "win32":
        filename = "intra.dll"
    elif sys.platform == "darwin":
        filename = "libintra.dylib"
    else:
        filename = "libintra.so"
    path = Path(__file__).resolve().parent.parent / "native" / filename
    if not path.is_file():
        return None
    lib = ctypes.CDLL(str(path))
    lib.intra_encode.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
    ]
    lib.intra_encode.restype = ctypes.c_int
    lib.intra_decode.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    lib.intra_decode.restype = ctypes.c_int
    lib.intra_isa.argtypes = []
    lib.intra_isa.restype = ctypes.c_char_p
    lib.intra_stream_create.argtypes = [ctypes.c_int]
    lib.intra_stream_create.restype = ctypes.c_void_p
    lib.intra_stream_destroy.argtypes = [ctypes.c_void_p]
    lib.intra_stream_encode.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
    ]
    lib.intra_stream_encode.restype = ctypes.c_int
    lib.intra_stream_decode.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    lib.intra_stream_decode.restype = ctypes.c_int
    return lib


_NATIVE = _native_library()


def _native_out_cap(height: int, width: int) -> int:
    """Room for a raw intra frame: header plus a DC and 63 tokens on every 8x8 block.

    4:4:4 has three full-resolution planes, so a fine quantizer can be larger
    than the RGB frame. Huffman and block-skip are only used when smaller.
    """
    padded_h = height + (-height % _PAD)
    padded_w = width + (-width % _PAD)
    blocks = 3 * (padded_h // _BLOCK) * (padded_w // _BLOCK)
    return _HEADER.size + blocks * (2 + 63 * 3)


def _native_encode(rgb: np.ndarray, quality: int) -> bytes:
    frame = np.ascontiguousarray(rgb)
    height, width, _ = frame.shape
    out = np.empty(_native_out_cap(height, width), dtype=np.uint8)
    size = _NATIVE.intra_encode(
        frame.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        width, height, int(quality),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(out.shape[0]),
    )
    if size < 0:
        raise ValueError("native intra encode failed")
    return out[:size].tobytes()


def _native_decode(data: bytes) -> np.ndarray:
    encoded = np.frombuffer(data, dtype=np.uint8)
    width = ctypes.c_int()
    height = ctypes.c_int()
    # Header width/height are big-endian at bytes 7 and 9. Allocate from those
    # so a truncated buffer cannot ask for an unbounded image.
    if len(data) < _HEADER.size:
        raise ValueError("not an intra1 frame")
    width.value = int.from_bytes(data[7:9], "big")
    height.value = int.from_bytes(data[9:11], "big")
    if not (1 <= width.value <= _MAX_DIM and 1 <= height.value <= _MAX_DIM):
        raise ValueError("bad intra frame header")
    rgb = np.empty(height.value * width.value * 3, dtype=np.uint8)
    size = _NATIVE.intra_decode(
        encoded.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        len(data),
        rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(rgb.shape[0]),
        ctypes.byref(width), ctypes.byref(height),
    )
    if size < 0:
        raise ValueError("native intra decode failed")
    return rgb.reshape(height.value, width.value, 3)


_MAGIC = b"CPAC"
_VERSION = 1
_SAMPLING_444 = 0
_SAMPLING_420 = 1
_SAMPLING_DEFAULT = _SAMPLING_444
# Sum of abs coeff diffs; below this an inter block is treated as unchanged.
# Keep at 0: a nonzero deadzone makes neighboring tiles/HUD "swim" under motion.
_BLOCK_DIFF_L1 = 0
# Force a full intra (I-frame) every N stream frames; other frames are inter
# (P-frames). 1 = intra-only; 0 = inter after the first frame / size change.
# 15 ≈ 0.5s at 30 fps — periodic refresh without all-I bandwidth.
_KEYFRAME_INTERVAL = 15
# Prefer Huffman when at least this many 8x8 blocks changed (busy frame).
_HUFFMAN_BUSY_BLOCKS = 48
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


def encode_frame(rgb: np.ndarray, quality: int = 95) -> bytes:
    """Stateless intra encode via the native C++ codec."""
    if _NATIVE is None:
        raise RuntimeError("native intra codec is required to encode frames")
    return _native_encode(_as_rgb(rgb), _clamp_quality(quality))



def encode_pixel_exact(rgb: np.ndarray) -> bytes:
    """Encode emulator RGB pixels losslessly, avoiding DCT ringing on tile edges."""
    frame = np.ascontiguousarray(_as_rgb(rgb))
    height, width, _ = frame.shape
    payload = zlib.compress(frame.tobytes(), level=1)
    return _HEADER.pack(_MAGIC, 5, _SAMPLING_444, 95, width, height) + payload


def _decode_pixel_exact(data: bytes) -> np.ndarray:
    if len(data) < _HEADER.size:
        raise ValueError("short pixel-exact frame")
    magic, version, sampling, quality, width, height = _HEADER.unpack_from(data)
    if magic != _MAGIC or version != 5 or sampling != _SAMPLING_444 or quality != 95:
        raise ValueError("unsupported pixel-exact frame")
    if not (1 <= width <= _MAX_DIM and 1 <= height <= _MAX_DIM):
        raise ValueError("bad pixel-exact frame dimensions")
    try:
        raw = zlib.decompress(data[_HEADER.size:])
    except zlib.error as exc:
        raise ValueError("invalid pixel-exact frame payload") from exc
    if len(raw) != width * height * 3:
        raise ValueError("pixel-exact frame has the wrong decoded size")
    return np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3).copy()

def decode_frame(data: bytes) -> np.ndarray:
    """Stateless decode: pixel-exact (v5) in Python, otherwise native C++."""
    if len(data) > 4 and data[4] == 5:
        return _decode_pixel_exact(data)
    if _NATIVE is None:
        raise RuntimeError("native intra codec is required to decode frames")
    return _native_decode(data)


def _block_counts(height: int, width: int, sampling: int = _SAMPLING_444) -> tuple[int, int]:
    padded_h = height + (-height % _PAD)
    padded_w = width + (-width % _PAD)
    luma = (padded_h // _BLOCK) * (padded_w // _BLOCK)
    chroma = (padded_h // _PAD) * (padded_w // _PAD) if sampling == _SAMPLING_420 else luma
    return luma, chroma


def _quantize_planes(
    rgb: np.ndarray,
    quality: int,
    sampling: int = _SAMPLING_DEFAULT,
) -> tuple[list[np.ndarray], int, int, int, int]:
    frame = _pad_frame(_as_rgb(rgb))
    height, width, _ = np.asarray(rgb).shape
    quality = _clamp_quality(quality)
    if sampling not in (_SAMPLING_444, _SAMPLING_420):
        raise ValueError("unsupported sampling")
    y, cb, cr = _rgb_to_ycbcr(frame)
    luma_q, chroma_q = _quant_tables(quality)
    if sampling == _SAMPLING_420:
        cb, cr = _subsample_420(cb), _subsample_420(cr)
        tables = (luma_q, chroma_q, chroma_q)
    else:
        tables = (luma_q, luma_q, luma_q)
    planes = []
    for plane, table in zip((y, cb, cr), tables):
        quantized = np.rint(_dct8(_to_blocks(plane) - 128.0) / table).astype(np.int16)
        planes.append(np.ascontiguousarray(_zigzag(quantized).reshape(-1, 64)))
    return planes, height, width, quality, sampling


def _blocks_changed(cur: np.ndarray, prev: np.ndarray, l1_thresh: int = _BLOCK_DIFF_L1) -> np.ndarray:
    """True where an 8x8 block differs enough to be worth sending."""
    diff = np.abs(cur.astype(np.int32) - prev.astype(np.int32)).sum(axis=1)
    return diff > int(l1_thresh)


def _render_planes(planes: list[np.ndarray], quality: int, height: int, width: int, sampling: int = _SAMPLING_444) -> np.ndarray:
    padded_h = height + (-height % _PAD)
    padded_w = width + (-width % _PAD)
    luma_q, chroma_q = _quant_tables(quality)
    if sampling == _SAMPLING_444:
        chroma_q = luma_q

    def spatial(zz: np.ndarray, bh: int, bw: int, table: np.ndarray) -> np.ndarray:
        freq = _unzigzag(zz, bh, bw) * table
        return _from_blocks(_idct8(freq) + 128.0)

    y = spatial(planes[0], padded_h // _BLOCK, padded_w // _BLOCK, luma_q)
    if sampling == _SAMPLING_420:
        cb = _upsample_420(spatial(planes[1], padded_h // _PAD, padded_w // _PAD, chroma_q))
        cr = _upsample_420(spatial(planes[2], padded_h // _PAD, padded_w // _PAD, chroma_q))
    else:
        cb = spatial(planes[1], padded_h // _BLOCK, padded_w // _BLOCK, chroma_q)
        cr = spatial(planes[2], padded_h // _BLOCK, padded_w // _BLOCK, chroma_q)
    rgb = _ycbcr_to_rgb(y, cb, cr)
    return np.clip(np.rint(rgb[:height, :width]), 0, 255).astype(np.uint8)


def _mag_bits(value: int) -> int:
    value = abs(int(value))
    bits = 0
    while value:
        value >>= 1
        bits += 1
    return bits


def _extra_bits(value: int, size: int) -> int:
    if size == 0:
        return 0
    if value < 0:
        return value + (1 << size) - 1
    return value


def _value_from_extra(extra: int, size: int) -> int:
    if size == 0:
        return 0
    if extra < (1 << (size - 1)):
        return extra - (1 << size) + 1
    return extra


def _huffman_lengths(freq: dict[int, int]) -> dict[int, int] | None:
    if not freq:
        return None
    if len(freq) == 1:
        return {next(iter(freq)): 1}
    heap = [(count, seq, sym, None, None) for seq, (sym, count) in enumerate(freq.items())]
    import heapq
    heapq.heapify(heap)
    seq = len(heap)
    while len(heap) > 1:
        a = heapq.heappop(heap)
        b = heapq.heappop(heap)
        heapq.heappush(heap, (a[0] + b[0], seq, -1, a, b))
        seq += 1
    lengths: dict[int, int] = {}

    def walk(node, depth: int) -> None:
        if node[3] is None:
            lengths[node[2]] = max(depth, 1)
            return
        walk(node[3], depth + 1)
        walk(node[4], depth + 1)

    walk(heap[0], 0)
    if any(length > 16 for length in lengths.values()):
        return None
    return lengths


class _BitWriter:
    def __init__(self) -> None:
        self.data = bytearray()
        self.acc = 0
        self.nbits = 0

    def put(self, code: int, length: int) -> None:
        for shift in range(length - 1, -1, -1):
            self.acc = ((self.acc << 1) | ((code >> shift) & 1)) & 0xFFFFFFFF
            self.nbits += 1
            if self.nbits == 8:
                self.data.append(self.acc & 0xFF)
                self.acc = 0
                self.nbits = 0

    def flush(self) -> bytes:
        if self.nbits:
            self.data.append((self.acc << (8 - self.nbits)) & 0xFF)
            self.nbits = 0
        return bytes(self.data)


class _BitReader:
    def __init__(self, data: bytes, offset: int) -> None:
        self.data = data
        self.pos = offset
        self.acc = 0
        self.nbits = 0

    def bit(self) -> int:
        if self.nbits == 0:
            if self.pos >= len(self.data):
                raise ValueError("truncated intra frame")
            self.acc = self.data[self.pos]
            self.pos += 1
            self.nbits = 8
        self.nbits -= 1
        return (self.acc >> self.nbits) & 1

    def bits(self, count: int) -> int:
        value = 0
        for _ in range(count):
            value = (value << 1) | self.bit()
        return value


def _canonical(lengths: dict[int, int]) -> tuple[list[int], dict[int, tuple[int, int]]]:
    ordered = sorted((length, sym) for sym, length in lengths.items())
    counts = [0] * 17
    for length, _sym in ordered:
        counts[length] += 1
    codes: dict[int, tuple[int, int]] = {}
    symbols: list[int] = []
    code = 0
    at = 0
    for length in range(1, 17):
        for _ in range(counts[length]):
            _len, sym = ordered[at]
            at += 1
            codes[sym] = (code, length)
            symbols.append(sym)
            code += 1
        code <<= 1
    return symbols, codes


def _write_table(payload: bytearray, lengths: dict[int, int], wide: bool) -> None:
    symbols, _codes = _canonical(lengths)
    counts = [0] * 17
    for length in lengths.values():
        counts[length] += 1
    payload.extend(counts[1:])
    for sym in symbols:
        if wide:
            payload.append((sym >> 8) & 0xFF)
            payload.append(sym & 0xFF)
        else:
            payload.append(sym)


def _read_table(data: bytes, offset: int, wide: bool) -> tuple[dict[tuple[int, int], int], int]:
    counts = list(data[offset:offset + 16])
    offset += 16
    total = sum(counts)
    symbols = []
    for _ in range(total):
        if wide:
            symbols.append((data[offset] << 8) | data[offset + 1])
            offset += 2
        else:
            symbols.append(data[offset])
            offset += 1
    table: dict[tuple[int, int], int] = {}
    code = 0
    at = 0
    for length, count in enumerate(counts, start=1):
        for _ in range(count):
            table[(code, length)] = symbols[at]
            at += 1
            code += 1
        code <<= 1
    return table, offset


def _read_symbol(reader: _BitReader, table: dict[tuple[int, int], int]) -> int:
    code = 0
    for length in range(1, 17):
        code = (code << 1) | reader.bit()
        sym = table.get((code, length))
        if sym is not None:
            return sym
    raise ValueError("bad huffman code")


def _block_tokens(row: np.ndarray, prev: int) -> tuple[int, list[tuple[int, int]], int]:
    delta = int(row[0]) - prev
    tokens: list[tuple[int, int]] = []
    index = 1
    while index < 64:
        run = 0
        while index < 64 and row[index] == 0:
            run += 1
            index += 1
        if index == 64:
            tokens.append((0, 0))
            break
        tokens.append((run, int(row[index])))
        index += 1
    return delta, tokens, int(row[0])


def _huffman_bytes(rows: np.ndarray) -> bytes | None:
    if len(rows) == 0:
        return None
    dc_freq: dict[int, int] = {}
    ac_freq: dict[int, int] = {}
    prev = 0
    stored = []
    for row in rows:
        delta, tokens, prev = _block_tokens(row, prev)
        size = _mag_bits(delta)
        if size > 15:
            return None
        dc_freq[size] = dc_freq.get(size, 0) + 1
        stored.append((delta, tokens))
        for run, amp in tokens:
            if run == 0 and amp == 0:
                ac_freq[0] = ac_freq.get(0, 0) + 1
            else:
                sym = run * 16 + _mag_bits(amp)
                ac_freq[sym] = ac_freq.get(sym, 0) + 1
    dc_lengths = _huffman_lengths(dc_freq)
    ac_lengths = _huffman_lengths(ac_freq)
    if dc_lengths is None or ac_lengths is None:
        return None
    payload = bytearray()
    _write_table(payload, dc_lengths, False)
    _write_table(payload, ac_lengths, True)
    _dc_symbols, dc_codes = _canonical(dc_lengths)
    _ac_symbols, ac_codes = _canonical(ac_lengths)
    bits = _BitWriter()
    for delta, tokens in stored:
        size = _mag_bits(delta)
        code, length = dc_codes[size]
        bits.put(code, length)
        if size:
            bits.put(_extra_bits(delta, size), size)
        for run, amp in tokens:
            if run == 0 and amp == 0:
                code, length = ac_codes[0]
                bits.put(code, length)
            else:
                sym = run * 16 + _mag_bits(amp)
                code, length = ac_codes[sym]
                bits.put(code, length)
                bits.put(_extra_bits(amp, _mag_bits(amp)), _mag_bits(amp))
    payload += bits.flush()
    return bytes(payload)


def _huffman_read_rows(data: bytes, offset: int, nblocks: int) -> tuple[np.ndarray, int]:
    dc_table, offset = _read_table(data, offset, False)
    ac_table, offset = _read_table(data, offset, True)
    reader = _BitReader(data, offset)
    rows = np.zeros((nblocks, 64), dtype=np.int16)
    prev = 0
    for block in range(nblocks):
        size = _read_symbol(reader, dc_table)
        delta = _value_from_extra(reader.bits(size) if size else 0, size)
        prev += delta
        rows[block, 0] = prev
        index = 1
        while index < 64:
            sym = _read_symbol(reader, ac_table)
            if sym == 0:
                break
            run, amp_size = divmod(sym, 16)
            index += run
            if index >= 64 or amp_size == 0:
                raise ValueError("bad huffman run")
            rows[block, index] = _value_from_extra(reader.bits(amp_size), amp_size)
            index += 1
    return rows, reader.pos


def _pack_intra(
    planes: list[np.ndarray],
    height: int,
    width: int,
    quality: int,
    sampling: int = _SAMPLING_DEFAULT,
) -> bytes:
    # One path: Huffman intra when possible, else raw RLE. No dual bake-off.
    coded = _huffman_bytes(np.concatenate(planes, axis=0))
    if coded is not None:
        payload = bytearray(_HEADER.pack(_MAGIC, 3, sampling, quality, width, height))
        payload += coded
        return bytes(payload)
    raw = bytearray(_HEADER.pack(_MAGIC, _VERSION, sampling, quality, width, height))
    for plane in planes:
        raw += _rle_encode(plane)
    return bytes(raw)


def _pack_inter(
    planes: list[np.ndarray],
    ref: list[np.ndarray],
    height: int,
    width: int,
    quality: int,
    sampling: int = _SAMPLING_DEFAULT,
) -> tuple[bytes, list[np.ndarray]]:
    """Pack an inter frame. Returns (payload, synced_planes).

    Near-equal blocks are skipped and forced to the reference coeffs so the
    encoder reference matches what the decoder keeps. Busy frames use Huffman
    only; sparse frames use raw RLE — never both.
    """
    masks: list[np.ndarray] = []
    changed_rows: list[np.ndarray] = []
    synced: list[np.ndarray] = []
    total_changed = 0
    for cur, prev in zip(planes, ref):
        changed = _blocks_changed(cur, prev)
        plane = cur.copy()
        plane[~changed] = prev[~changed]
        synced.append(plane)
        masks.append(changed)
        n_changed = int(changed.sum())
        total_changed += n_changed
        if n_changed:
            changed_rows.append(cur[changed])

    if total_changed >= _HUFFMAN_BUSY_BLOCKS and changed_rows:
        coded = _huffman_bytes(np.concatenate(changed_rows, axis=0))
        if coded is not None:
            payload = bytearray(_HEADER.pack(_MAGIC, 4, sampling, quality, width, height))
            for changed in masks:
                payload += np.packbits(changed, bitorder="little").tobytes()
            payload += coded
            return bytes(payload), synced

    raw = bytearray(_HEADER.pack(_MAGIC, 2, sampling, quality, width, height))
    for cur, changed in zip(planes, masks):
        raw += np.packbits(changed, bitorder="little").tobytes()
        if np.any(changed):
            raw += _rle_encode(cur[changed])
    return bytes(raw), synced


def _read_planes(data: bytes, ref: list[np.ndarray] | None) -> tuple[list[np.ndarray], int, int, int, int]:
    if len(data) < _HEADER.size or data[:4] != _MAGIC:
        raise ValueError("not an intra1 frame")
    magic, version, sampling, quality, width, height = _HEADER.unpack_from(data)
    if magic != _MAGIC or sampling not in (_SAMPLING_444, _SAMPLING_420) or version not in (1, 2, 3, 4):
        raise ValueError("unsupported intra frame")
    if not (1 <= width <= _MAX_DIM and 1 <= height <= _MAX_DIM and 1 <= quality <= 95):
        raise ValueError("bad intra frame header")
    luma, chroma = _block_counts(height, width, sampling)
    counts = (luma, chroma, chroma)
    offset = _HEADER.size
    buf = memoryview(data)
    if version in (1, 3):
        if version == 1:
            planes = []
            for count in counts:
                plane, offset = _rle_decode(buf, offset, count)
                planes.append(plane)
        else:
            rows, offset = _huffman_read_rows(data, offset, luma + 2 * chroma)
            planes = [rows[:luma], rows[luma:luma + chroma], rows[luma + chroma:]]
    else:
        if ref is None:
            raise ValueError("inter frame without a reference")
        planes = [plane.copy() for plane in ref]
        if version == 4:
            # Huffman inter: all plane masks, then one coefficient payload.
            selected = []
            totals = []
            for index, count in enumerate(counts):
                nbytes = (count + 7) // 8
                mask = np.unpackbits(
                    np.frombuffer(data[offset:offset + nbytes], dtype=np.uint8),
                    bitorder="little",
                    count=count,
                )
                offset += nbytes
                changed = mask.astype(bool)
                selected.append(changed)
                totals.append(int(changed.sum()))
            rows, offset = (
                _huffman_read_rows(data, offset, sum(totals))
                if sum(totals)
                else (np.zeros((0, 64), np.int16), offset)
            )
            at = 0
            for index, changed in enumerate(selected):
                n_changed = int(changed.sum())
                if n_changed:
                    planes[index][changed] = rows[at:at + n_changed]
                    at += n_changed
        else:
            # Raw RLE inter (v2): mask + RLE per plane, matching native append_changed.
            for index, count in enumerate(counts):
                nbytes = (count + 7) // 8
                mask = np.unpackbits(
                    np.frombuffer(data[offset:offset + nbytes], dtype=np.uint8),
                    bitorder="little",
                    count=count,
                )
                offset += nbytes
                changed = mask.astype(bool)
                n_changed = int(changed.sum())
                if n_changed:
                    coeffs, offset = _rle_decode(buf, offset, n_changed)
                    planes[index][changed] = coeffs
    if offset != len(data):
        raise ValueError("trailing bytes in intra frame")
    return planes, height, width, quality, sampling


class _PythonStream:
    def __init__(self, *, keyframe_interval: int = _KEYFRAME_INTERVAL) -> None:
        self._enc_ref: list[np.ndarray] | None = None
        self._enc_key: tuple[int, int, int, int] | None = None
        self._dec_ref: list[np.ndarray] | None = None
        self._dec_key: tuple[int, int, int, int] | None = None
        self._frame = 0
        self._keyframe_interval = max(0, int(keyframe_interval))

    def encode(self, rgb: np.ndarray, quality: int = 95) -> bytes:
        # Prefer inter after the first frame; periodic intras stop block "swim".
        planes, height, width, quality, sampling = _quantize_planes(rgb, quality)
        key = (height, width, quality, sampling)
        self._frame += 1
        if self._keyframe_interval <= 0:
            force_intra = False
        elif self._keyframe_interval == 1:
            force_intra = True
        else:
            force_intra = self._frame % self._keyframe_interval == 0
        if self._enc_ref is not None and self._enc_key == key and not force_intra:
            data, planes = _pack_inter(planes, self._enc_ref, height, width, quality, sampling)
        else:
            data = _pack_intra(planes, height, width, quality, sampling)
        self._enc_ref = planes
        self._enc_key = key
        return data

    def decode(self, data: bytes) -> np.ndarray:
        version = data[4] if len(data) > 4 else 0
        ref = self._dec_ref if version in (2, 4) else None
        planes, height, width, quality, sampling = _read_planes(data, ref)
        if version in (2, 4) and self._dec_key != (height, width, quality, sampling):
            raise ValueError("inter frame does not match the reference")
        self._dec_ref = planes
        self._dec_key = (height, width, quality, sampling)
        return _render_planes(planes, quality, height, width, sampling)


class StreamCodec:
    """Native C++ stream codec (encode + decode). One instance per direction.

    Pass `native=False` only in unit tests that exercise the pure-Python
    reference. Live server/client paths require libintra and never fall back.
    """

    def __init__(self, *, native: bool | None = None, keyframe_interval: int = _KEYFRAME_INTERVAL) -> None:
        self._handle = None
        self._py: _PythonStream | None = None
        keyframe_interval = max(0, int(keyframe_interval))
        # Default: C++ only. Explicit native=False keeps the Python reference for tests.
        if native is False:
            self._py = _PythonStream(keyframe_interval=keyframe_interval)
            return
        if _NATIVE is None:
            raise RuntimeError(
                "native intra codec is required (build native/libintra.so|.dylib|.dll); "
                "pass native=False only for the Python reference tests"
            )
        self._handle = _NATIVE.intra_stream_create(int(keyframe_interval))
        if not self._handle:
            raise RuntimeError("could not create a native intra stream")

    def encode(self, rgb: np.ndarray, quality: int = 95) -> bytes:
        frame = _as_rgb(rgb)
        if self._py is not None:
            return self._py.encode(frame, quality)
        height, width, _ = frame.shape
        out = np.empty(_native_out_cap(height, width), dtype=np.uint8)
        size = _NATIVE.intra_stream_encode(
            self._handle,
            frame.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            width, height, int(quality),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(out.shape[0]),
        )
        if size < 0:
            raise ValueError("native stream encode failed")
        return out[:size].tobytes()

    def decode(self, data: bytes) -> np.ndarray:
        if len(data) > 4 and data[4] == 5:
            return _decode_pixel_exact(data)
        if self._py is not None:
            return self._py.decode(data)
        if len(data) < _HEADER.size:
            raise ValueError("not an intra1 frame")
        width = ctypes.c_int(int.from_bytes(data[7:9], "big"))
        height = ctypes.c_int(int.from_bytes(data[9:11], "big"))
        if not (1 <= width.value <= _MAX_DIM and 1 <= height.value <= _MAX_DIM):
            raise ValueError("bad intra frame header")
        rgb = np.empty(height.value * width.value * 3, dtype=np.uint8)
        size = _NATIVE.intra_stream_decode(
            self._handle,
            np.frombuffer(data, dtype=np.uint8).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            len(data),
            rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(rgb.shape[0]),
            ctypes.byref(width), ctypes.byref(height),
        )
        if size < 0:
            raise ValueError("native stream decode failed")
        return rgb.reshape(height.value, width.value, 3)

    def close(self) -> None:
        if self._handle:
            _NATIVE.intra_stream_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()
