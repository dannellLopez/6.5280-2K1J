import numpy as np
import pytest

from cloudpac.codec import CODEC_ID, StreamCodec, _dct8, _idct8, decode_frame, encode_frame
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
    # Flat frame: Huffman or tiny raw. Default 4:2:0.
    assert data[4] in (1, 3)
    assert data[5] == 1  # 4:2:0
    out = decode_frame(data)
    assert out.shape == frame.shape
    assert out.dtype == np.uint8
    assert np.max(np.abs(out.astype(int) - frame.astype(int))) <= 2


def test_solid_quadrants_survive_subsampling():
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    frame[:16, :16] = (255, 0, 0)
    frame[:16, 16:] = (0, 255, 0)
    frame[16:, :16] = (0, 0, 255)
    frame[16:, 16:] = (255, 255, 0)
    out = decode_frame(encode_frame(frame, 80))
    assert np.max(np.abs(out.astype(int) - frame.astype(int))) <= 2


def test_two_pixel_stripes_stay_readable_at_quality_95():
    # 2px-wide stripes survive 4:2:0; 1px alternating chroma does not.
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    frame[:, 0::4] = (255, 0, 0)
    frame[:, 1::4] = (255, 0, 0)
    frame[:, 2::4] = (0, 0, 255)
    frame[:, 3::4] = (0, 0, 255)
    out = decode_frame(encode_frame(frame, 95))
    assert np.mean(np.abs(out.astype(int) - frame.astype(int))) < 2


def test_stub_frame_roundtrip_and_rate():
    frame = StubPacman().render()
    hi = encode_frame(frame, 90)
    lo = encode_frame(frame, 25)
    out = decode_frame(hi)
    assert out.shape == frame.shape
    # Stub maze has fine chroma; 4:2:0 softens it vs 4:4:4.
    assert _psnr(frame, out) > 18
    assert len(lo) < len(hi)
    assert len(lo) < frame.nbytes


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


def _assert_stream_diffs(native):
    enc, dec = StreamCodec(native=native), StreamCodec(native=native)
    src = StubPacman()
    first_img = src.render().copy()
    for _ in range(8):
        src.step(frozenset({3}))
    second_img = src.render().copy()
    first = enc.encode(first_img, 80)
    second = enc.encode(second_img, 80)
    assert first[4] in (1, 3)
    assert second[4] in (2, 4)
    assert len(second) < len(first) / 5
    got_first = dec.decode(first)
    got_second = dec.decode(second)
    assert np.any(got_second != got_first)
    assert got_second.shape == second_img.shape
    # Deadzone + inter vs fresh intra will not match pixel-exact; require
    # the stream path stays near the source quality of a standalone encode.
    alone = decode_frame(encode_frame(second_img, 80))
    assert _psnr(second_img, got_second) + 0.5 >= _psnr(second_img, alone) - 1.0
    enc.close()
    dec.close()


def test_stream_sends_only_changed_blocks():
    _assert_stream_diffs(native=False)
    _assert_stream_diffs(native=True)


def test_stream_rejects_an_inter_frame_with_no_reference():
    enc = StreamCodec(native=False)
    frame = np.full((16, 16, 3), 90, np.uint8)
    enc.encode(frame, 80)
    second = enc.encode(frame, 80)
    assert second[4] in (2, 4)
    with pytest.raises(ValueError):
        StreamCodec(native=False).decode(second)
    enc.close()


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
