import time
from unittest.mock import Mock

import numpy as np
import pytest

from cloudpac.codec import encode_frame
from cloudpac.evaluation import summarize
from cloudpac.preview import apply_patch, changed_blocks, encode_patch
from cloudpac.protocol import FrameHeader, unpack_frame
from cloudpac.sources.stub_pacman import StubPacman
from cloudpac.spectree import PredictionTree
from test_speculation import emit_previews

MARKER = b"\xff\xff"


def gradient(height=160, width=240):
    y, x = np.mgrid[0:height, 0:width]
    return np.stack([x % 256, y % 256, (x + y) % 256], axis=-1).astype(np.uint8)


def with_squares(base, *squares, value=255):
    """Copy of `base` with an 8x8 square painted at each (y, x)."""
    image = base.copy()
    for y, x in squares:
        image[y:y + 8, x:x + 8] = value
    return image


def test_blocks_send_less_than_bounding_box_for_distant_changes():
    base = gradient()
    future = with_squares(base, (0, 0), (152, 232))  # opposite corners
    box = encode_patch(base, future, 90)
    blocks = encode_patch(base, future, 90, blocks=True)
    assert blocks.startswith(MARKER) and not box.startswith(MARKER)
    assert len(blocks) < len(box) / 4
    assert list(changed_blocks(base, future)) == [0, 20 * 30 - 1]


def test_block_patch_changes_only_the_listed_blocks():
    base = gradient()
    future = with_squares(base, (16, 24), (80, 200))
    shown = apply_patch(base, encode_patch(base, future, 95, blocks=True))
    touched = np.zeros(base.shape[:2], dtype=bool)
    touched[16:24, 24:32] = touched[80:88, 200:208] = True
    np.testing.assert_array_equal(shown[~touched], base[~touched])
    # The coded blocks are lossy but close to the target.
    assert np.abs(shown[touched].astype(int) - future[touched]).mean() < 8
    assert (shown[touched] != base[touched]).any()


def test_block_patch_matches_bounding_box_decode_in_changed_blocks():
    base = gradient()
    future = with_squares(base, (8, 8), (24, 40))
    by_box = apply_patch(base, encode_patch(base, future, 95))
    by_blocks = apply_patch(base, encode_patch(base, future, 95, blocks=True))
    for y, x in ((8, 8), (24, 40)):
        assert np.abs(by_box[y:y + 8, x:x + 8].astype(int) - by_blocks[y:y + 8, x:x + 8]).max() <= 12


def test_dense_change_falls_back_to_bounding_box():
    base = gradient()
    future = with_squares(base, (0, 0), (0, 8), (8, 0), (8, 8))  # fills its 16x16 box
    assert encode_patch(base, future, 90, blocks=True) == encode_patch(base, future, 90)


def test_identical_images_are_an_empty_patch():
    base = gradient()
    assert encode_patch(base, base, 90, blocks=True) == b""
    assert apply_patch(base, b"") is base


@pytest.mark.parametrize("shape", [(61, 75), (8, 8), (17, 33)])
def test_frames_that_are_not_whole_blocks(shape):
    base = gradient(*shape)
    future = base.copy()
    future[:3, :3] = 250
    future[-2:, -2:] = 5
    shown = apply_patch(base, encode_patch(base, future, 95, blocks=True))
    assert shown.shape == base.shape
    assert np.abs(shown.astype(int) - future).mean() < 12


def test_parent_child_chain_applies_against_each_parent():
    base = gradient()
    child = with_squares(base, (0, 0), (152, 232))
    grandchild = with_squares(child, (152, 232), (72, 120), value=7)
    first = apply_patch(base, encode_patch(base, child, 95, blocks=True))
    second = apply_patch(first, encode_patch(child, grandchild, 95, blocks=True))
    # Blocks neither patch listed keep the confirmed pixels.
    untouched = np.ones(base.shape[:2], dtype=bool)
    for y, x in ((0, 0), (152, 232), (72, 120)):
        untouched[y:y + 8, x:x + 8] = False
    np.testing.assert_array_equal(second[untouched], base[untouched])
    assert np.abs(second[72:80, 120:128].astype(int) - 7).max() < 12
    assert np.abs(second[152:160, 232:240].astype(int) - 7).max() < 12


def test_malformed_block_patches_are_rejected():
    base = gradient()
    good = encode_patch(base, with_squares(base, (0, 0), (152, 232)), 90, blocks=True)
    for bad in (good[:2], MARKER + b"\x09\x01", MARKER + b"\x01" + b"\x01\xff\xff\x7f", good[:6]):
        with pytest.raises(ValueError):
            apply_patch(base, bad)
    with pytest.raises(ValueError):
        apply_patch(base, MARKER + b"\x01\x00\x00" + encode_frame(base[:8, :16], 90))


def preview_sizes(delta, seed_ticks=30, **kwargs):
    game = StubPacman()
    for _ in range(seed_ticks):
        game.step([])
    base = FrameHeader(game.tick, game.tick, 0, time.time(), 100)
    writer = Mock()
    writer.transport.get_write_buffer_size.return_value = 0
    sizes = []
    tree = PredictionTree(branches=[(64,), (128,), (32,), (16,), ()], max_depth=1)
    emit_previews(tree, game, writer, base, 80, delta=delta, sizes=sizes, **kwargs)
    return writer, sizes, game


def test_server_preview_sizes_are_logged_and_block_mode_is_smaller():
    _, plain, _ = preview_sizes(False)
    writer, delta, game = preview_sizes(True)
    assert len(plain) == len(delta) == 5 and all(plain)
    assert sum(delta) <= sum(plain)
    for call, size in zip(writer.write.call_args_list, delta):
        assert len(call.args[0]) == size
        assert unpack_frame(call.args[0][5:])[0].speculative
    assert game.tick == 30  # speculation never moves the real game


def test_server_delta_previews_decode_to_the_child_frame_blocks():
    game = StubPacman()
    for _ in range(30):
        game.step([])
    base_rgb = game.render()
    base = FrameHeader(game.tick, game.tick, 0, time.time(), 100)
    writer = Mock()
    writer.transport.get_write_buffer_size.return_value = 0
    tree = PredictionTree(branches=[(16,)], max_depth=1)
    emit_previews(tree, game, writer, base, 95, delta=True, base_rgb=base_rgb)
    (message,) = [call.args[0] for call in writer.write.call_args_list]
    header, patch = unpack_frame(message[5:])
    snapshot = game.snapshot()
    game.step([16])
    expected = game.render()
    game.restore(snapshot)
    shown = apply_patch(base_rgb, patch)
    blocks = changed_blocks(base_rgb, expected)
    height, width, _ = base_rgb.shape
    mask = np.zeros((height, width), dtype=bool)
    for index in blocks:
        y, x = divmod(int(index), width // 8)
        mask[y * 8:y * 8 + 8, x * 8:x * 8 + 8] = True
    if patch.startswith(MARKER):
        # Only the changed blocks are rewritten; everything else is the parent.
        np.testing.assert_array_equal(shown[~mask], base_rgb[~mask])
    assert np.abs(shown.astype(int) - expected).mean() < 4


def event(kind, t, **fields):
    return {"event": kind, "t": t, **fields}


def test_bytes_per_correct_frame_counts_only_exact_previews():
    session = event("session", 0, metadata={"mode": "gui"})
    events = [
        session,
        event("input", 0.0, seq=1, buttons=[]),
        event("received", 0.1, tick=2, base_tick=1, input_seq=1, bytes=100, speculative=True),
        event("received", 0.1, tick=2, base_tick=1, input_seq=1, bytes=300, speculative=True),
        event("received", 0.2, tick=1, base_tick=1, input_seq=1, bytes=1000, speculative=False),
        event("received", 0.3, tick=2, base_tick=2, input_seq=1, bytes=1000, speculative=False),
        event("decoded", 0.3, tick=2, input_seq=1, decode_ms=1),
        event("presented", 0.1, tick=2, input_seq=1, speculative=True, base_tick=1),   # confirmed later
        event("presented", 0.2, tick=3, input_seq=2, speculative=True, base_tick=1),   # never confirmed
        event("presented", 0.3, tick=4, input_seq=1, speculative=False, base_tick=2),
        event("end", 1.0),
    ]
    summary = summarize(events)
    assert summary["wire_bytes_total"] == 2400
    assert summary["wire_bytes_preview"] == 400 and summary["wire_bytes_confirmed"] == 2000
    assert summary["preview_frames_received"] == 2 and summary["preview_bytes_mean"] == 200
    assert summary["correct_frame_basis"] == "presented"
    assert summary["correct_frames_displayed"] == 2
    assert summary["bytes_per_correct_frame_displayed"] == 1200


def test_bytes_per_correct_frame_headless_uses_decoded_frames():
    events = [
        event("session", 0, metadata={"mode": "headless"}),
        event("received", 0.1, tick=1, base_tick=1, input_seq=1, bytes=500, speculative=False),
        event("decoded", 0.1, tick=1, input_seq=1, decode_ms=1),
        event("received", 0.2, tick=2, base_tick=2, input_seq=1, bytes=700, speculative=False),
        event("decoded", 0.2, tick=2, input_seq=1, decode_ms=1),
        event("end", 1.0),
    ]
    summary = summarize(events)
    assert summary["correct_frame_basis"] == "decoded"
    assert summary["bytes_per_correct_frame_displayed"] == 600


def run_session(*, server_delta, client_advertises, monkeypatch):
    import asyncio

    import cloudpac.client as client_module
    from cloudpac.client import StreamClient
    from cloudpac.server import StreamServer

    original = client_module.pack_hello
    if not client_advertises:
        monkeypatch.setattr(client_module, "pack_hello", lambda **kw: original(
            **{k: v for k, v in kw.items() if k != "preview_delta_v1"}))

    async def scenario():
        server = StreamServer(StubPacman, host="127.0.0.1", port=0, fps=30,
                              speculative_branches=5, preview_delta=server_delta)
        await server.start()
        client = StreamClient("127.0.0.1", server.port)
        params = await client.connect()
        task = asyncio.create_task(client.run())
        await asyncio.sleep(0.4)
        client.send_buttons([2])
        await asyncio.sleep(0.8)
        previews, sizes = client.stats.previews_received, client.stats.bytes
        await client.close()
        task.cancel()
        await server.stop()
        return params, previews, sizes

    return asyncio.run(scenario())


@pytest.mark.parametrize("server_delta, client_advertises, negotiated", [
    (True, True, True), (True, False, False), (False, True, False),
])
def test_block_patches_are_negotiated(server_delta, client_advertises, negotiated, monkeypatch):
    params, previews, _ = run_session(server_delta=server_delta, client_advertises=client_advertises,
                                      monkeypatch=monkeypatch)
    assert params["preview_delta_v1"] is negotiated
    assert previews > 0  # previews flow either way; only their encoding differs
