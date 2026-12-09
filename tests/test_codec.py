import zlib

import numpy as np
import pytest

from cloudpac.codec import CODEC_ID, StreamCodec, decode_frame, encode_frame, encode_pixel_exact
from cloudpac.sources.stub_pacman import StubPacman


def _psnr(original: np.ndarray, decoded: np.ndarray) -> float:
    mse = np.mean((original.astype(np.float64) - decoded.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return float(10 * np.log10(255.0 ** 2 / mse))


def test_codec_id():
    assert CODEC_ID == "intra1"


def test_flat_frame_is_dc_plus_end_of_block():
    frame = np.full((16, 16, 3), 200, dtype=np.uint8)
    data = encode_frame(frame, 80)
    assert data.startswith(b"CPAC")
    # Flat frame: Huffman or tiny raw. Default 4:4:4.
    assert data[4] in (1, 3)
    assert data[5] == 0  # 4:4:4
    out = decode_frame(data)
    assert out.shape == frame.shape
    assert out.dtype == np.uint8
    assert np.max(np.abs(out.astype(int) - frame.astype(int))) <= 2


def test_solid_quadrants_survive_roundtrip():
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    frame[:16, :16] = (255, 0, 0)
    frame[:16, 16:] = (0, 255, 0)
    frame[16:, :16] = (0, 0, 255)
    frame[16:, 16:] = (255, 255, 0)
    out = decode_frame(encode_frame(frame, 80))
    assert np.max(np.abs(out.astype(int) - frame.astype(int))) <= 2


def test_single_pixel_stripes_stay_readable_at_quality_95():
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    frame[:, 0::2] = (255, 0, 0)
    frame[:, 1::2] = (0, 0, 255)
    out = decode_frame(encode_frame(frame, 95))
    assert np.mean(np.abs(out.astype(int) - frame.astype(int))) < 2


def test_stub_frame_roundtrip_and_rate():
    frame = StubPacman().render()
    hi = encode_frame(frame, 90)
    lo = encode_frame(frame, 25)
    out = decode_frame(hi)
    assert out.shape == frame.shape
    assert _psnr(frame, out) > 30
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


def _assert_stream_diffs(*, keyframe_interval: int):
    enc = StreamCodec(keyframe_interval=keyframe_interval)
    dec = StreamCodec(keyframe_interval=keyframe_interval)
    src = StubPacman()
    first_img = src.render().copy()
    for _ in range(8):
        src.step(frozenset({3}))
    second_img = src.render().copy()
    first = enc.encode(first_img, 80)
    second = enc.encode(second_img, 80)
    assert first[4] in (1, 3)
    got_first = dec.decode(first)
    got_second = dec.decode(second)
    assert np.any(got_second != got_first)
    assert got_second.shape == second_img.shape
    alone = decode_frame(encode_frame(second_img, 80))
    assert _psnr(second_img, got_second) + 0.5 >= _psnr(second_img, alone) - 1.0
    if keyframe_interval == 0:
        assert second[4] in (2, 4)
        assert len(second) < len(first) / 5
    else:
        assert second[4] in (1, 3)
    enc.close()
    dec.close()


def test_stream_sends_only_changed_blocks():
    # Continuous inter (no periodic I) for the size/diff assertions.
    _assert_stream_diffs(keyframe_interval=0)


def test_stream_default_uses_p_frames_between_keyframes():
    # Default interval (15): second frame is inter; still reconstructs.
    enc = StreamCodec()
    dec = StreamCodec()
    src = StubPacman()
    first = enc.encode(src.render().copy(), 80)
    for _ in range(8):
        src.step(frozenset({3}))
    second = enc.encode(src.render().copy(), 80)
    assert first[4] in (1, 3)
    assert second[4] in (2, 4)
    assert len(second) < len(first)
    dec.decode(first)
    got = dec.decode(second)
    assert got.shape == (src.height, src.width, 3)
    enc.close()
    dec.close()


def test_stream_intra_only_option_is_stable():
    _assert_stream_diffs(keyframe_interval=1)


def test_stream_rejects_an_inter_frame_with_no_reference():
    enc = StreamCodec(keyframe_interval=0)
    frame = np.full((16, 16, 3), 90, np.uint8)
    enc.encode(frame, 80)
    second = enc.encode(frame, 80)
    assert second[4] in (2, 4)
    with pytest.raises(ValueError):
        StreamCodec(keyframe_interval=0).decode(second)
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


def test_pixel_exact_stream_codec_roundtrip():
    rng = np.random.default_rng(8)
    frame = rng.integers(0, 256, size=(160, 240, 3), dtype=np.uint8)
    encoded = encode_pixel_exact(frame)
    assert encoded[:11] == b"CPAC\x05\x00\x5f\x00\xf0\x00\xa0"
    assert zlib.decompress(encoded[11:]) == frame.tobytes()
    np.testing.assert_array_equal(decode_frame(encoded), frame)
    np.testing.assert_array_equal(StreamCodec().decode(encoded), frame)

    legacy_frame = encoded[:11] + zlib.compress(frame.tobytes(), level=1)
    np.testing.assert_array_equal(StreamCodec().decode(legacy_frame), frame)
    with pytest.raises(ValueError):
        decode_frame(legacy_frame[:-3])


def test_palette_stream_roundtrip_and_dct_fallback():
    enc = StreamCodec(keyframe_interval=0, palette=True)
    dec = StreamCodec(keyframe_interval=0)
    src = StubPacman()
    f1 = src.render().copy()
    for _ in range(8):
        src.step(frozenset({3}))
    f2 = src.render().copy()

    b1 = enc.encode(f1, 95)
    b2 = enc.encode(f2, 95)
    assert b1[4] == 6  # palette intra
    assert b2[4] == 7  # palette inter XOR-delta
    assert len(b2) < len(b1)

    np.testing.assert_array_equal(decode_frame(b1), f1)
    np.testing.assert_array_equal(dec.decode(b1), f1)
    np.testing.assert_array_equal(dec.decode(b2), f2)

    # Inter palette frame without a reference must fail.
    with pytest.raises(ValueError):
        StreamCodec().decode(b2)

    # >256 unique colors automatically falls back to DCT, then back to palette.
    rng = np.random.default_rng(42)
    noisy = rng.integers(0, 256, size=f1.shape, dtype=np.uint8)
    b_dct = enc.encode(noisy, 80)
    assert b_dct[4] in (1, 3)
    got_noisy = dec.decode(b_dct)
    assert got_noisy.shape == noisy.shape

    b_pal_again = enc.encode(f1, 95)
    assert b_pal_again[4] == 6
    np.testing.assert_array_equal(dec.decode(b_pal_again), f1)

    enc.close()
    dec.close()

