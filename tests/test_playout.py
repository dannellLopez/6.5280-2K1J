import time

import numpy as np

from cloudpac.playout import PlayoutBuffer
from cloudpac.protocol import FLAG_SPECULATIVE, FrameHeader


def frame(tick, seq, *, base=None):
    flags = FLAG_SPECULATIVE if base is not None else 0
    header = FrameHeader(tick, tick if base is None else base, seq, 0.0, 100, flags)
    return header, np.empty((0, 0, 3), dtype=np.uint8)


def test_later_preview_cannot_displace_queued_confirmed_input():
    playout = PlayoutBuffer(stride=3)
    playout.confirm(frame(672, 22), lambda _: True)
    assert playout.next_frame()[0].tick == 672
    playout.schedule(675, time.monotonic() - 1, changed_seq=23)
    playout.confirm(frame(675, 23), lambda _: True)
    playout.preview(frame(681, 25, base=675), time.monotonic() + 1, (3, 3))
    assert playout.next_frame()[0].input_seq == 23
    # Tick 678 is still missing. The next speculative frame cannot skip it.
    assert playout.next_frame()[0].tick == 675
    playout.schedule(678, time.monotonic() - 1)
    playout.confirm(frame(678, 24), lambda p: p.path == (3, 3))
    assert playout.next_frame()[0].input_seq == 24
    playout.schedule(681, time.monotonic() - 1)
    result = playout.next_frame()[0]
    assert result.tick == 681 and result.speculative


def test_confirmed_frame_wins_and_late_confirmation_cannot_rewind():
    playout = PlayoutBuffer(stride=3)
    playout.confirm(frame(9, 1), lambda _: True)
    assert playout.next_frame()[0].tick == 9
    playout.preview(frame(12, 2, base=9), time.monotonic() + 1, (1,))
    playout.schedule(12, time.monotonic() - 1)
    assert playout.next_frame()[0].speculative
    playout.confirm(frame(12, 2), lambda _: True)
    playout.preview(frame(15, 3, base=12), time.monotonic() + 1, (2,))
    playout.confirm(frame(15, 3), lambda _: True)
    playout.schedule(15, time.monotonic() - 1)
    result = playout.next_frame()[0]
    assert result.tick == 15 and not result.speculative


def test_invalid_or_expired_preview_yields_to_confirmation():
    playout = PlayoutBuffer(stride=3)
    playout.confirm(frame(9, 1), lambda _: True)
    assert playout.next_frame()[0].tick == 9
    playout.preview(frame(12, 2, base=9), time.monotonic() - 1, (1,))
    playout.preview(frame(18, 4, base=9), time.monotonic() + 1, (1, 1, 1))
    playout.schedule(12, time.monotonic() - 1)
    assert playout.next_frame()[0].tick == 9
    playout.confirm(frame(15, 3), lambda _: False)
    playout.schedule(18, time.monotonic() - 1)
    assert playout.next_frame()[0].tick == 15
    assert playout.next_frame()[0].tick == 15


def test_deadline_selects_the_target_preview_without_drifting_after_a_miss():
    playout = PlayoutBuffer(stride=3)
    playout.confirm(frame(9, 1), lambda _: True)
    assert playout.next_frame()[0].tick == 9

    past = time.monotonic() - 1
    future = time.monotonic() + 1
    playout.schedule(15, past)
    playout.confirm(frame(12, 2), lambda _: True)
    playout.preview(frame(15, 3, base=12), future, (2,))
    assert playout.next_frame()[0].speculative
    assert playout.next_frame()[0].tick == 15
    playout.schedule(18, past)
    playout.confirm(frame(15, 3), lambda p: p.path == (2,))
    # Tick 18 missed its deadline. Playback keeps tick 15 as fallback.
    assert playout.next_frame()[0].tick == 15
    playout.schedule(21, past)
    playout.confirm(frame(18, 4), lambda _: True)
    playout.preview(frame(21, 5, base=18), future, (1,))
    shown = playout.next_frame()[0]
    assert shown.tick == 21 and shown.input_seq == 5 and shown.speculative


def test_missed_change_gets_a_flip_before_a_later_preview():
    playout = PlayoutBuffer(stride=3)
    playout.confirm(frame(9, 1), lambda _: True)
    assert playout.next_frame()[0].tick == 9
    past = time.monotonic() - 1
    future = time.monotonic() + 1
    playout.schedule(12, past, changed_seq=2)
    assert playout.next_frame()[0].tick == 9
    playout.confirm(frame(12, 2), lambda _: True)
    playout.confirm(frame(15, 3), lambda _: True)
    playout.preview(frame(18, 4, base=15), future, (1,))
    playout.schedule(18, past)
    shown = playout.next_frame()[0]
    assert (shown.tick, shown.input_seq) == (12, 2)
    assert not shown.speculative
    playout.schedule(21, past)
    playout.preview(frame(21, 5, base=15), future, (1, 1))
    assert playout.next_frame()[0].tick == 21
