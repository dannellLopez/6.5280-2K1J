import asyncio
import json
import threading
import time
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from cloudpac.client import StreamClient
from cloudpac.codec import StreamCodec, encode_frame
from cloudpac.netmon import NetworkMonitor
from cloudpac.playout import PlayoutBuffer
from cloudpac.preview import apply_patch, encode_patch
from cloudpac.protocol import FLAG_SPECULATIVE, FrameHeader, unpack_frame
from cloudpac.server import StreamServer
from cloudpac.sources.stub_pacman import StubPacman


def test_branches_share_one_root_and_restore_on_failure(monkeypatch):
    game = StubPacman()
    for _ in range(50):
        game.step([1])
    root = game.snapshot()
    rgb = game.render().copy()
    base = FrameHeader(game.tick, game.tick, 1, time.time(), 100)
    writer = Mock()
    writer.transport.get_write_buffer_size.return_value = 0
    server = StreamServer(StubPacman)
    branches = [(1,), (2,), ()]

    def generate():
        asyncio.run(server._send_previews(game, writer, NetworkMonitor(65536), branches,
                                          base, 70, time.monotonic() + 10, rgb))

    generate()
    assert game.snapshot() == root
    assert writer.write.call_count == len(branches)
    seen = set()
    for call in writer.write.call_args_list:
        header, image = unpack_frame(call.args[0][5:])
        seen.add(header.branch_id)
        assert header == replace(base, tick=base.tick + 1, flags=FLAG_SPECULATIVE, branch_id=header.branch_id)
        game.step(branches[header.branch_id - 1])
        assert image == encode_patch(rgb, game.render(), 70)
        game.restore(root)
    assert seen == {1, 2, 3}
    monkeypatch.setattr('cloudpac.server.encode_patch', Mock(side_effect=RuntimeError))
    with pytest.raises(RuntimeError):
        generate()
    assert game.snapshot() == root


def test_probability_order_sends_likely_branch_first():
    game = StubPacman()
    rgb = game.render().copy()
    base = FrameHeader(game.tick, game.tick, 0, time.time(), 100)
    writer = Mock()
    writer.transport.get_write_buffer_size.return_value = 0
    server = StreamServer(StubPacman, preview_order="probability")
    branches = [(1,), (2,), (3,), ()]
    # Prefer catalog index 2 -> button 3.
    asyncio.run(server._send_previews(
        game, writer, NetworkMonitor(65536), branches, base, 70,
        time.monotonic() + 10, rgb, order=[2, 0, 1, 3],
    ))
    first, _ = unpack_frame(writer.write.call_args_list[0].args[0][5:])
    assert first.branch_id == 3
    assert [unpack_frame(c.args[0][5:])[0].branch_id for c in writer.write.call_args_list] == [3, 1, 2, 4]


def test_one_step_preview_meets_deadline_and_confirmation_does_not_rewind():
    client = StreamClient('unused', playout_lead=1)
    client.params.update(frame_stride=1, fps=60)
    client._writer = Mock()
    client._branches = ((7,),)
    codec = StreamCodec()
    base = FrameHeader(20, 20, 0, time.time(), 1000)
    rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    client._on_frame(base, codec.encode(rgb), 50)
    prediction = replace(base, tick=21, flags=FLAG_SPECULATIVE, branch_id=1)
    image = encode_patch(rgb, 255 - rgb, 95)
    client._on_frame(prediction, image, 50)
    assert client._playout.next_frame()[0] == base
    client.send_buttons([7], stamp=time.monotonic() - 0.1)
    shown = client._playout.next_frame()
    assert shown[0] == replace(prediction, input_seq=1)
    np.testing.assert_array_equal(shown[1], apply_patch(rgb, image))
    assert client.stats.latencies_ms == []
    actual = replace(base, tick=21, base_tick=21, input_seq=1)
    client._on_frame(actual, codec.encode(rgb), 50)
    assert client._confirmed[0] == actual and client._confirmed[1].max() == 0
    assert len(client.stats.latencies_ms) == 1
    client._on_frame(prediction, image, 50)
    client.send_buttons([7], stamp=time.monotonic() - 0.1)
    assert client._playout.next_frame()[0] == shown[0]


@pytest.mark.parametrize('buttons,age,prior_inputs', [([8], 0, 0), ([7], 1, 0), ([7], 1, 1)])
def test_cache_miss_uses_confirmed_frame(buttons, age, prior_inputs):
    client = StreamClient('unused', playout_lead=1)
    client.params.update(frame_stride=1, fps=60)
    client._writer = Mock()
    client._branches = ((7,),)
    base = FrameHeader(1, 1, 0, time.time(), 100)
    client._on_frame(base, encode_frame(np.zeros((8, 8, 3), dtype=np.uint8)), 50)
    prediction = replace(base, tick=2, flags=FLAG_SPECULATIVE, branch_id=1)
    client._base_arrival -= age
    client._on_frame(prediction, b'unused', 6)
    for _ in range(prior_inputs):
        client.send_buttons([])
    client.send_buttons(buttons)
    assert client._confirmed[0] == base
    assert not client._timed_ready


def test_partial_patch_and_late_arrival():
    base = np.zeros((31, 37, 3), dtype=np.uint8)
    future = base.copy()
    future[19:22, 28:30] = 240
    payload = encode_patch(base, future, 80)
    assert payload[:4] == b'\x00\x18\x00\x10'
    original = StreamCodec().decode(encode_frame(base, 80))
    expected = StreamCodec().decode(encode_frame(future, 80))
    np.testing.assert_array_equal(apply_patch(original, payload), expected)
    assert encode_patch(base, base, 80) == b''
    client = StreamClient('unused', playout_lead=1)
    client.params.update(frame_stride=1, fps=60)
    client._writer = Mock()
    client._branches = ((4,),)
    header = FrameHeader(1, 1, 0, time.time(), 1000)
    client._on_frame(header, encode_frame(base, 80), 50)
    client.send_buttons([4], stamp=time.monotonic() - 0.1)
    client._on_frame(replace(header, flags=FLAG_SPECULATIVE, branch_id=1, tick=2), payload, 50)
    shown = client._playout.next_frame()
    assert shown[0].speculative and shown[0].input_seq == 1
    np.testing.assert_array_equal(shown[1], expected)


def test_shared_patch_and_budget_admission():
    # Two different buttons produce the same nonempty image.
    game = Mock()
    game.snapshot.return_value = 2
    base_rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    game.render.return_value = 255 - base_rgb
    base = FrameHeader(2, 2, 0, time.time(), 1000)
    writer = Mock()
    writer.transport.get_write_buffer_size.return_value = 0
    branches = ((7,), (8,))
    args = (game, writer, NetworkMonitor(65536), branches, base, 80,
            time.monotonic() + 10, base_rgb)
    asyncio.run(StreamServer._send_previews(*args, share=True))
    original, alias = [call.args[0] for call in writer.write.call_args_list]
    assert len(alias) < len(original)
    client = StreamClient('unused', playout_lead=1)
    client.params.update(frame_stride=1, fps=60)
    client.params['preview_alias_v1'] = True
    client._branches = branches
    client._writer = Mock()
    client._on_frame(base, encode_frame(base_rgb, 80), 50)
    for msg in (original, alias):
        client._on_frame(*unpack_frame(msg[5:]), nbytes=len(msg) - 5)
    client.send_buttons([8], stamp=time.monotonic() - 0.1)
    shown = client._playout.next_frame()
    assert shown[0].branch_id == 2 and shown[1].min() > 250
    writer.reset_mock()
    asyncio.run(StreamServer._send_previews(*args, share=True, remaining=len(original) - 1))
    writer.write.assert_not_called()


def test_preview_path_follows_input_history_through_confirmation():
    import numpy as np

    from cloudpac.protocol import FLAG_PREVIEW_PATH, pack_preview_path

    client = StreamClient('unused', playout_lead=1)
    client.params.update(frame_stride=1, fps=60)
    client._writer = Mock()
    client.params.update(preview_path_depth=3, frame_stride=2, fps=60)
    client._playout = PlayoutBuffer(2)
    client._branches = ((7,), (8,))
    base = FrameHeader(10, 10, 0, time.time(), 1000)
    rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    codec = StreamCodec()
    client._on_frame(base, codec.encode(rgb), 50)
    first = replace(base, tick=12, flags=FLAG_SPECULATIVE, branch_id=1)
    second = replace(first, tick=14, flags=FLAG_SPECULATIVE | FLAG_PREVIEW_PATH)
    third = replace(second, tick=16)
    white = 255 - rgb
    client._on_frame(first, encode_patch(rgb, white, 95), 50)
    client._on_frame(second, pack_preview_path((1, 2), encode_patch(white, rgb, 95)), 50)
    client._on_frame(third, pack_preview_path((1, 2, 2), encode_patch(rgb, white, 95)), 50)
    client.send_buttons([7], stamp=time.monotonic() - 0.1)
    shown = client._playout.next_frame()
    assert shown[0].tick == 12 and shown[1].min() > 250
    confirmed = replace(base, tick=12, base_tick=12, input_seq=1)
    client._on_frame(confirmed, codec.encode(white), 50)
    client.send_buttons([8], stamp=time.monotonic() - 0.1)
    shown = client._playout.next_frame()
    assert shown[0].tick == 14 and shown[1].max() < 5
    client.send_buttons([8], stamp=time.monotonic() - 0.1)
    shown = client._playout.next_frame()
    assert shown[0].tick == 16 and shown[1].min() > 250
    # Tick 14 skipped seq 2. Its history cannot confirm this preview.
    bad = replace(confirmed, tick=14, base_tick=14, input_seq=3)
    client._on_frame(bad, codec.encode(rgb), 50)
    assert client._confirmed[0] == bad and not client._preview_windows


def test_server_sends_two_step_patches_in_path_order():
    from cloudpac.protocol import FLAG_PREVIEW_PATH, unpack_preview_path
    from cloudpac.spectree import PredictionTree

    game = StubPacman()
    for _ in range(5):
        game.step([])
    base = FrameHeader(game.tick, game.tick, 0, time.time(), 100)
    writer = Mock()
    writer.transport.get_write_buffer_size.return_value = 0
    tree = PredictionTree(branches=[(1,), (2,)], max_depth=2, stride=2)
    asyncio.run(StreamServer._expand_tree_and_send(
        tree, game, writer, NetworkMonitor(65536), base, 95, time.monotonic() + 5,
        game.render(), max_new=4, path_depth=2,
    ))
    frames = [unpack_frame(call.args[0][5:]) for call in writer.write.call_args_list]
    assert len(frames) >= 3
    assert frames[0][0].tick == base.tick + 2
    assert frames[1][0].tick == base.tick + 2
    assert frames[2][0].flags & FLAG_PREVIEW_PATH
    assert frames[2][0].tick == base.tick + 4
    assert unpack_preview_path(frames[2][1])[0] == (1, 1)
    assert game.tick == base.tick


def test_promoted_previews_reuse_cached_patches_without_resending():
    from cloudpac.protocol import FLAG_PREVIEW_REBASE, unpack_preview_path
    from cloudpac.spectree import PredictionTree

    game = StubPacman()
    tree = PredictionTree(branches=[(1,), (2,)], max_depth=2)
    client = StreamClient('unused', playout_lead=1)
    client.params.update(preview_path_depth=2, preview_rebase_v1=True, frame_stride=1, fps=60)
    client._branches = ((1,), (2,))
    client._writer = Mock()
    writer = Mock()
    writer.transport.get_write_buffer_size.return_value = 0
    netmon = NetworkMonitor(65536)
    codec = StreamCodec()
    rgb = game.render()
    base = FrameHeader(game.tick, game.tick, 0, time.time(), 1000)
    client._on_frame(base, codec.encode(rgb), 0)

    def expand_and_deliver(base):
        writer.reset_mock()
        asyncio.run(StreamServer._expand_tree_and_send(
            tree, game, writer, netmon, base, 95, time.monotonic() + 2, game.render(), path_depth=2,
        ))
        frames = [unpack_frame(call.args[0][5:]) for call in writer.write.call_args_list]
        for header, payload in frames:
            client._on_frame(header, payload, len(payload))
        return frames

    assert len(expand_and_deliver(base)) == 6
    rgb, hit = tree.advance(game, [1], keep_sent=True)
    assert hit
    promoted = replace(base, tick=game.tick, base_tick=game.tick, input_seq=1,
                       flags=FLAG_PREVIEW_REBASE, branch_id=1)
    client._on_frame(promoted, codec.encode(rgb), 0)
    window = client._preview_windows[promoted.tick]
    assert set(window.patches) == {(1,), (2,)}
    client._seq = 1
    client.send_buttons([2], stamp=time.monotonic() - .1)
    shown = client._playout.next_frame()
    assert shown[0].speculative and shown[0].input_seq == 2
    assert shown[0].tick == promoted.tick + 1
    np.testing.assert_array_equal(shown[1], apply_patch(window.rgb, window.patches[(2,)][1]))

    frames = expand_and_deliver(promoted)
    assert len(frames) == 4
    assert all(header.tick == promoted.tick + 2 for header, _ in frames)
    assert {unpack_preview_path(payload)[0] for _, payload in frames} == {
        (1, 1), (1, 2), (2, 1), (2, 2),
    }
    assert len(window.patches) == 6

    # A fresh confirmation (e.g. after a skipped frame) invalidates the cache.
    fresh = replace(promoted, tick=promoted.tick + 2, base_tick=promoted.tick + 2, flags=0, branch_id=0)
    client._on_frame(fresh, codec.encode(rgb), 0)
    assert not client._preview_windows


def test_server_receives_input_during_speculative_expansion(monkeypatch):
    from cloudpac.protocol import MSG_INPUT_STATUS, PROTO_VERSION, pack_hello, pack_input, read_message
    from cloudpac.spectree import PredictionTree

    release = threading.Event()
    expand = PredictionTree.expand

    async def run():
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        finished = asyncio.Event()

        def blocked_expand(self, *args, **kwargs):
            loop.call_soon_threadsafe(started.set)
            release.wait(timeout=3)
            return expand(self, *args, **kwargs)

        class Server(StreamServer):
            async def _handle(self, reader, writer):
                try:
                    await super()._handle(reader, writer)
                finally:
                    finished.set()

        monkeypatch.setattr(PredictionTree, 'expand', blocked_expand)
        server = Server(StubPacman, host='127.0.0.1', port=0, speculative_branches=2)
        await server.start()
        reader, writer = await asyncio.open_connection('127.0.0.1', server.port)
        try:
            writer.write(pack_hello(proto=PROTO_VERSION, preview_v1=True))
            await asyncio.wait_for(started.wait(), 1)
            writer.write(pack_input(1, [1], time.time(), target_tick=0))

            async def read_status():
                while True:
                    kind, payload = await read_message(reader)
                    if kind == MSG_INPUT_STATUS:
                        return json.loads(payload)

            status = await asyncio.wait_for(read_status(), 1)
            assert status['status'] == 'retimed' and status['seq'] == 1
        finally:
            release.set()
            writer.close()
            await writer.wait_closed()
            await asyncio.wait_for(finished.wait(), 2)
            await server.stop()

    asyncio.run(run())


def test_timed_path_matches_ticks_even_when_input_sequence_is_reused():
    from cloudpac.protocol import FLAG_PREVIEW_PATH, pack_preview_path

    client = StreamClient("unused", playout_lead=2)
    client._writer = Mock()
    client.params.update(preview_path_depth=2, frame_stride=3, fps=60)
    client._branches = ((7,), ())
    base = FrameHeader(9, 9, 0, time.time(), 1000)
    rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    codec = StreamCodec()
    client._on_frame(base, codec.encode(rgb), 50)
    first = replace(base, tick=12, flags=FLAG_SPECULATIVE, branch_id=2)
    second = replace(first, tick=15, flags=FLAG_SPECULATIVE | FLAG_PREVIEW_PATH)
    client._on_frame(first, b"", 50)
    client._on_frame(second, pack_preview_path((2, 1), encode_patch(rgb, 255 - rgb, 95)), 50)

    client.send_buttons([7], stamp=time.monotonic() - 0.1)
    assert client._input_targets[1] == 15
    # The server kept seq 0 for the intervening boundary. Path (neutral, 7) is valid.
    confirmed = replace(base, tick=12, base_tick=12)
    client._on_frame(confirmed, codec.encode(rgb), 50)
    shown = client._playout.next_frame()[0]
    assert shown.speculative and shown.tick == 15 and shown.input_seq == 1
