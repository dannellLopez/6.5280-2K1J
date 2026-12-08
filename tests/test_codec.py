import numpy as np
import pytest

from cloudpac.codec import CODEC_ID, _dct8, _idct8, decode_frame, encode_frame
from cloudpac.sources.stub_pacman import StubPacman


def _psnr(original: np.ndarray, decoded: np.ndarray) -> float:
    mse = np.mean((original.astype(np.float64) - decoded.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return float(10 * np.log10(255.0 ** 2 / mse))


def test_codec_id():
    assert CODEC_ID == "intra1"


def test_dct_inverts():
    rng = np.random.default_rng(0)
    block = rng.normal(size=(4, 8, 8))
    restored = _idct8(_dct8(block))
    assert np.allclose(restored, block, atol=1e-9)


def test_flat_frame_is_dc_plus_end_of_block():
    frame = np.full((16, 16, 3), 200, dtype=np.uint8)
    data = encode_frame(frame, 80)
    assert data.startswith(b"CPAC")
    # 4 luma blocks + 1 Cb + 1 Cr, each a DC delta and an end-of-block.
    assert len(data) == 11 + 6 * 5
    out = decode_frame(data)
    assert out.shape == frame.shape
    assert out.dtype == np.uint8
    assert np.max(np.abs(out.astype(int) - frame.astype(int))) <= 1


def test_solid_quadrants_survive_subsampling():
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    frame[:16, :16] = (255, 0, 0)
    frame[:16, 16:] = (0, 255, 0)
    frame[16:, :16] = (0, 0, 255)
    frame[16:, 16:] = (255, 255, 0)
    out = decode_frame(encode_frame(frame, 80))
    assert np.max(np.abs(out.astype(int) - frame.astype(int))) <= 2


def test_single_pixel_stripes_are_not_preserved():
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    frame[:, 0::2] = (255, 0, 0)
    frame[:, 1::2] = (0, 0, 255)
    out = decode_frame(encode_frame(frame, 95))
    assert np.mean(np.abs(out.astype(int) - frame.astype(int))) > 20


def test_stub_frame_roundtrip_and_rate():
    frame = StubPacman().render()
    hi = encode_frame(frame, 90)
    lo = encode_frame(frame, 25)
    out = decode_frame(hi)
    assert out.shape == frame.shape
    assert _psnr(frame, out) > 20
    assert len(lo) < len(hi) < frame.nbytes


def test_quality_byte_selects_the_quantizer():
    rng = np.random.default_rng(1)
    frame = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    data = bytearray(encode_frame(frame, 80))
    honest = decode_frame(bytes(data))
    data[6] = 20
    lied = decode_frame(bytes(data))
    assert not np.array_equal(honest, lied)


def test_frames_decode_independently():
    a = np.full((16, 16, 3), 10, dtype=np.uint8)
    b = np.full((16, 16, 3), 240, dtype=np.uint8)
    encode_frame(a, 80)
    out = decode_frame(encode_frame(b, 80))
    assert np.max(np.abs(out.astype(int) - b.astype(int))) <= 1


def test_rejects_garbage_and_truncation():
    with pytest.raises(ValueError):
        decode_frame(b"not-a-frame")
    with pytest.raises(ValueError):
        decode_frame(b"CPAC" + b"\x01" * 7)
    data = encode_frame(np.zeros((16, 16, 3), dtype=np.uint8), 80)
    with pytest.raises(ValueError):
        decode_frame(data[:-3])
    with pytest.raises(ValueError):
        decode_frame(data + b"\x00")
