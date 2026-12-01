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
