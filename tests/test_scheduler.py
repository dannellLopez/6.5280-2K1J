from cloudpac.netmon import NetworkMonitor
from cloudpac.scheduler import FrameScheduler


def _mon(*, queue: int = 0, limit: int = 1000, rtt=None, loss=None) -> NetworkMonitor:
    mon = NetworkMonitor(limit)
    mon.note_queue(queue)
    mon.rtt_ms = rtt
    mon.loss_pct = loss
    return mon


def test_baseline_only_drops_on_full_queue():
    sch = FrameScheduler(base_quality=80, base_deadline_ms=100, enabled=False)
    ok = sch.decide(_mon(queue=100))
    assert ok.send and ok.quality == 80 and ok.deadline_ms == 100 and ok.reason == "baseline"
    full = sch.decide(_mon(queue=1000))
    assert not full.send and full.reason == "queue_full"


def test_minimal_lowers_quality_and_raises_deadline():
    sch = FrameScheduler(base_quality=80, base_deadline_ms=100, enabled=True)
    mild = sch.decide(_mon(queue=600, rtt=40.0, loss=6.0))
    assert mild.send and mild.quality == 60 and mild.deadline_ms == 100

    hot = sch.decide(_mon(queue=800, rtt=100.0, loss=20.0))
    assert hot.send and hot.quality == 40
    assert hot.deadline_ms == int(100 * 1.5 + 20)  # 170

    pressure = sch.decide(_mon(queue=900, rtt=50.0, loss=0.0))
    assert not pressure.send and pressure.reason == "queue_pressure"


def test_minimal_lowers_quality_when_last_frame_was_large():
    sch = FrameScheduler(base_quality=80, base_deadline_ms=100, enabled=True)
    calm = sch.decide(_mon(queue=0, rtt=40.0, loss=0.0), last_bytes=400)
    assert calm.send and calm.quality == 80
    busy = sch.decide(_mon(queue=0, rtt=40.0, loss=0.0), last_bytes=20_000)
    assert busy.send and busy.quality == 55  # base - 25
    mid = sch.decide(_mon(queue=0, rtt=40.0, loss=0.0), last_bytes=13_000)
    assert mid.send and mid.quality == 65  # base - 15


def test_loss_backoff_when_queue_also_elevated():
    sch = FrameScheduler(enabled=True)
    decision = sch.decide(_mon(queue=500, loss=30.0, rtt=30.0))
    assert not decision.send and decision.reason == "loss_backoff"
