from pathlib import Path

import numpy as np
import pytest

from cloudpac.sources import make_source
from emulayer import Buttons

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(not (ROOT / 'build/emulayer-worker').exists(),
                                reason='Build the mGBA worker first')


def test_snapshot_rollback_and_controls():
    source = make_source('mgba', rom=ROOT / 'tests/fixtures/test.gba')
    try:
        for _ in range(12):
            source.step([])
        base = source.snapshot()
        original = source.render()
        assert source.controls().mode == 'hold_many'
        assert len(source.controls().buttons) == 10
        source.step([int(Buttons.A), int(Buttons.UP)])
        source.step([int(Buttons.A), int(Buttons.UP)])
        preview = source.render()
        source.restore(base)
        assert source.tick == base.frame_index
        assert np.array_equal(source.render(), original)
        source.step([int(Buttons.A), int(Buttons.UP)])
        source.step([int(Buttons.A), int(Buttons.UP)])
        assert np.array_equal(source.render(), preview)
        # Render returns caller-owned pixels, with no snapshot mutation.
        source.render()[:] = 0
        assert np.array_equal(source.render(), preview)
        source.reset()
        assert source.tick == 0
    finally:
        source.close()


def test_reject_foreign_snapshot():
    a = make_source('mgba', rom=ROOT / 'tests/fixtures/test.gba')
    b = make_source('mgba', rom=ROOT / 'tests/fixtures/test.gba')
    try:
        with pytest.raises(ValueError):
            a.restore(b.snapshot())
    finally:
        a.close()
        b.close()


def test_mgba_streaming_processes():
    from cloudpac.play import run_pair
    result = run_pair(
        ['--headless', '--duration', '1', '--random-inputs'],
        ['--source', 'mgba', '--rom', str(ROOT / 'tests/fixtures/test.gba'), '--fps', '60'],
        quiet=True,
    )
    output = (result.stdout or '') + (result.stderr or '')
    assert result.returncode == 0, output
    assert "'frames': 0" not in output
    assert "'inputs_measured': 0" not in output
    assert 'frames' in output


def test_display_stride_samples_on_final_native_tick(tmp_path):
    from cloudpac.evaluation import read_events
    from cloudpac.play import run_pair

    path = tmp_path / 'skipping.jsonl'
    result = run_pair(
        ['--headless', '--duration', '1', '--random-inputs', '--display-fps', '20',
         '--evaluation', str(path)],
        ['--source', 'mgba', '--rom', str(ROOT / 'tests/fixtures/test.gba'),
         '--fps', '30', '--scheduler', 'off', '--speculative-branches', '4'],
        quiet=True,
    )
    assert result.returncode == 0, result.stderr
    events = read_events(path)
    server = events[0]['metadata']['server']
    assert server['fps'] == pytest.approx(59.7275, abs=.001)
    assert server['display_fps'] == pytest.approx(server['fps'] / 3)
    ticks = [e['tick'] for e in events if e['event'] == 'input_tick']
    samples = [e for e in events if e['event'] == 'input']
    frames = [e['tick'] for e in events if e['event'] == 'received']
    assert len(ticks) >= 45 and 15 <= len(samples) <= 24
    assert server['input_fps'] == server['display_fps']
    assert all(t % 3 == 0 for t in frames)
    frames = [e['tick'] for e in events if e['event'] == 'decoded']
    last_seq = 0
    for event in events:
        if event['event'] != 'input_tick':
            continue
        if event['tick'] % 3:
            assert event['seq'] == last_seq
            assert not event['pressed'] and not event['released']
        last_seq = event['seq']
    assert last_seq > 0
    assert ticks == list(range(1, ticks[-1] + 1))
    assert frames == list(range(3, frames[-1] + 1, 3))
    assert ticks[-1] - frames[-1] <= 3


def test_preview_uses_previous_hold_until_final_tick():
    import time
    from cloudpac.spectree import PredictionTree

    game = make_source('mgba', rom=ROOT / 'tests/fixtures/test.gba', tree_workers=1)
    try:
        for _ in range(12):
            game.step([])
        right, left = (int(Buttons.RIGHT),), (int(Buttons.LEFT),)
        tree = PredictionTree(branches=[left], stride=3)
        tree.reset(game.snapshot(), game.render(), game.tick)
        tree.root_held = right
        tree.expand(game, budget_ms=1000, cutoff=time.monotonic() + 1)
        assert game.tick == 12
        for buttons in (right, right, left):
            game.step(buttons)
        predicted = tree.root.children[left]
        assert predicted.tick == game.tick == 15
        np.testing.assert_array_equal(predicted.rgb, game.render())
    finally:
        game.close()
