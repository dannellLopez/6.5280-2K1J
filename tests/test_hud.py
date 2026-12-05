import time

from cloudpac.hud import MODE_GRAPHS, MODE_OFF, MetricSeries, Telemetry


def test_metric_units_and_missing_latency():
    fps = MetricSeries("fps", "FPS", "fps")
    net = MetricSeries("net", "NET", "kbps")
    lat = MetricSeries("lat", "LAT", "ms")
    assert lat.format_value() == "--"
    fps.push(60)
    net.push(880)
    lat.push(42)
    assert fps.format_value() == "60"
    assert net.format_value() == "880 kb/s"
    net.push(2500)
    assert net.format_value() == "2.50 Mb/s"
    assert lat.format_value() == "42 ms"


def test_telemetry_samples_and_skips_empty_latency():
    tel = Telemetry()
    t0 = time.monotonic()
    for i in range(5):
        tel.note_frame(t0 + i * 0.05)
    snap = tel.maybe_sample(
        frames=30, nbytes=150_000, latencies_ms=[], display_fps=60.0, force=True
    )
    assert snap is not None
    assert snap.bitrate_kbps > 0
    assert snap.latency_ms is None
    assert tel.latency.latest is None
    snap2 = tel.maybe_sample(
        frames=60, nbytes=300_000, latencies_ms=[45.0], display_fps=59.0, force=True
    )
    assert snap2 is not None and snap2.latency_ms == 45.0
    assert tel.latency.latest == 45.0


def test_mode_cycle_and_per_metric_toggle():
    tel = Telemetry()
    assert tel.mode == MODE_GRAPHS and tel.visible
    assert tel.cycle_mode() == MODE_OFF
    assert not tel.visible
    assert tel.cycle_mode() == MODE_GRAPHS
    tel.toggle_metric(0)
    assert tel.stream_fps.enabled is False
    assert tel.stream_fps not in tel.active_series()
    tel.toggle_metric(0)
    assert tel.stream_fps.enabled is True
