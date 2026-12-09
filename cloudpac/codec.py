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

import ctypes
import sys
from functools import cache, partial
from pathlib import Path

import numpy as np

CODEC_ID = "intra1"
_KEYFRAME_INTERVAL = 15
_HEADER_SIZE = 11
_BLOCK = 8
_PAD = 16
_MAX_DIM = 4096


@cache
def _native_library() -> ctypes.CDLL:
    if sys.platform == "win32":
        filename = "intra.dll"
    elif sys.platform == "darwin":
        filename = "libintra.dylib"
    else:
        filename = "libintra.so"
    path = Path(__file__).resolve().parent.parent / "native" / filename
    try:
        lib = ctypes.CDLL(str(path))
        encode_pixel_exact = lib.intra_encode_pixel_exact
    except (OSError, AttributeError) as exc:
        raise RuntimeError(f"native intra codec is required at {path}. Run make codec.") from exc
    lib.intra_encode.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
    ]
    lib.intra_encode.restype = ctypes.c_int
    encode_pixel_exact.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
    ]
    encode_pixel_exact.restype = ctypes.c_int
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
    lib.intra_stream_set_palette.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.intra_stream_set_palette.restype = None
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


def _native_out_cap(height: int, width: int) -> int:
    """Room for a raw intra frame: header plus a DC and 63 tokens on every 8x8 block.

    4:4:4 has three full-resolution planes, so a fine quantizer can be larger
    than the RGB frame. Huffman and block-skip are only used when smaller.
    """
    padded_h = height + (-height % _PAD)
    padded_w = width + (-width % _PAD)
    blocks = 3 * (padded_h // _BLOCK) * (padded_w // _BLOCK)
    return _HEADER_SIZE + blocks * (2 + 63 * 3)


def _decode(data: bytes, decode) -> np.ndarray:
    encoded = np.frombuffer(data, dtype=np.uint8)
    width = ctypes.c_int()
    height = ctypes.c_int()
    # Header width/height are big-endian at bytes 7 and 9. Allocate from those
    # so a truncated buffer cannot ask for an unbounded image.
    if len(data) < _HEADER_SIZE:
        raise ValueError("not an intra1 frame")
    width.value = int.from_bytes(data[7:9], "big")
    height.value = int.from_bytes(data[9:11], "big")
    if not (1 <= width.value <= _MAX_DIM and 1 <= height.value <= _MAX_DIM):
        raise ValueError("bad intra frame header")
    rgb = np.empty(height.value * width.value * 3, dtype=np.uint8)
    size = decode(
        encoded.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        len(data),
        rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(rgb.shape[0]),
        ctypes.byref(width), ctypes.byref(height),
    )
    if size < 0:
        raise ValueError("native intra decode failed")
    return rgb.reshape(height.value, width.value, 3)


def _as_rgb(rgb: np.ndarray) -> np.ndarray:
    frame = np.asarray(rgb)
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError(f"expected uint8 HxWx3, got {frame.dtype} {frame.shape}")
    height, width, _ = frame.shape
    if height < 1 or width < 1 or height > _MAX_DIM or width > _MAX_DIM:
        raise ValueError(f"frame size {width}x{height} is out of range")
    return frame


def _encode(rgb: np.ndarray, encode, *options: int) -> bytes:
    frame = np.ascontiguousarray(_as_rgb(rgb))
    height, width, _ = frame.shape
    out = np.empty(_native_out_cap(height, width), dtype=np.uint8)
    size = encode(
        frame.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        width, height, *options,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        out.size,
    )
    if size < 0:
        raise ValueError("native intra encode failed")
    return out[:size].tobytes()


def encode_frame(rgb: np.ndarray, quality: int = 95) -> bytes:
    """Encode a standalone intra frame."""
    return _encode(rgb, _native_library().intra_encode, max(1, min(95, int(quality))))


def encode_pixel_exact(rgb: np.ndarray) -> bytes:
    """Encode emulator RGB pixels losslessly."""
    return _encode(rgb, _native_library().intra_encode_pixel_exact)


def decode_frame(data: bytes) -> np.ndarray:
    """Decode a standalone intra or pixel-exact frame."""
    return _decode(data, _native_library().intra_decode)


class StreamCodec:
    """Native C++ stream codec. Use one instance per direction."""

    def __init__(self, *, keyframe_interval: int = _KEYFRAME_INTERVAL, palette: bool | None = None) -> None:
        self._handle = None
        self._lib = _native_library()
        self._handle = self._lib.intra_stream_create(max(0, int(keyframe_interval)))
        if not self._handle:
            raise RuntimeError("could not create a native intra stream")
        if palette is not None:
            self._lib.intra_stream_set_palette(self._handle, 1 if palette else 0)

    def encode(self, rgb: np.ndarray, quality: int = 95) -> bytes:
        return _encode(rgb, partial(self._lib.intra_stream_encode, self._handle), int(quality))

    def decode(self, data: bytes) -> np.ndarray:
        return _decode(data, partial(self._lib.intra_stream_decode, self._handle))

    def close(self) -> None:
        if self._handle:
            self._lib.intra_stream_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()
