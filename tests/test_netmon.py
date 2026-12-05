import time

from cloudpac.netmon import NetworkMonitor
from cloudpac.protocol import Feedback, pack_feedback, unpack_feedback


def test_feedback_echo_roundtrip_and_legacy():
    legacy = pack_feedback(Feedback(3, 10, 1000, 1000))
    got = unpack_feedback(legacy[5:])
    assert got.echo_server_ts == 0.0
    assert (got.last_tick, got.frames_received, got.bytes_received, got.interval_ms) == (3, 10, 1000, 1000)

    stamped = pack_feedback(Feedback(4, 12, 2000, 1000, echo_server_ts=123.5))
    got2 = unpack_feedback(stamped[5:])
    assert abs(got2.echo_server_ts - 123.5) < 1e-9
    # Trailing junk after a full echo is ignored by leaving echo parse exact-size;
    # unknown longer payloads still parse the known prefix.
    assert unpack_feedback(stamped[5:] + b"\x00\x01").echo_server_ts == got2.echo_server_ts


def test_network_monitor_rtt_bw_loss_queue():
    mon = NetworkMonitor(backlog_limit=1000)
    mon.note_queue(250)
    assert mon.queue_occupancy == 0.25

    for _ in range(10):
        mon.note_frame_sent(1000)
    mon.note_frame_dropped()

    now = 1000.0
    sample = mon.on_feedback(
        Feedback(1, frames_received=8, bytes_received=8000, interval_ms=1000, echo_server_ts=now - 0.04),
        now=now,
    )
    assert sample.rtt_ms is not None and abs(sample.rtt_ms - 40.0) < 0.1
    assert sample.bw_down_kbps is not None and abs(sample.bw_down_kbps - 64.0) < 0.1  # 8000*8/1000
    assert sample.loss_pct is not None and abs(sample.loss_pct - 20.0) < 0.1  # 2/10
    assert sample.frames_dropped_queue == 1
    assert sample.summary()["queue_occupancy"] == 0.25


def test_loss_zero_when_all_frames_acked():
    mon = NetworkMonitor(1000)
    mon.note_frame_sent(500)
    mon.note_frame_sent(500)
    sample = mon.on_feedback(Feedback(1, 2, 1000, 1000), now=time.time())
    assert sample.loss_pct == 0.0
