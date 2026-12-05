"""Client performance HUD — compact Overwatch-style netgraph overlay.

Drawn on the client (not baked into JPEG). Modes cycle with backtick (`):
off → compact → graphs → off. Keys 1–6 toggle individual metrics while visible.
"""

from __future__ import annotations

import math
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Sequence

try:
    import psutil
except ImportError:  # pragma: no cover - optional client dep
    psutil = None  # type: ignore[assignment]

HISTORY = 90  # ~22 s at 4 Hz
SAMPLE_HZ = 4.0

# Visible HUD always includes live sparklines; backtick toggles on/off.
MODE_OFF = "off"
MODE_COMPACT = "compact"  # kept for older callers; treated as graphs
MODE_GRAPHS = "graphs"
MODES = (MODE_OFF, MODE_GRAPHS)


@dataclass
class MetricSeries:
    """One telemetry channel. `unit` is a semantic tag; display text comes from `format()`."""

    key: str
    name: str
    unit: str
    color: tuple[int, int, int] = (200, 200, 210)
    values: Deque[float] = field(default_factory=lambda: deque(maxlen=HISTORY))
    enabled: bool = True
    _have: bool = False

    def push(self, value: float | None) -> None:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            # Keep graph continuity without claiming a reading.
            if self.values:
                self.values.append(self.values[-1])
            return
        self._have = True
        self.values.append(float(value))

    @property
    def latest(self) -> float | None:
        if not self._have or not self.values:
            return None
        return self.values[-1]

    def format_value(self) -> str:
        v = self.latest
        if v is None:
            return "--"
        if self.unit == "fps":
            return f"{v:.0f}"
        if self.unit == "kbps":
            if v >= 1000.0:
                return f"{v / 1000.0:.2f} Mb/s"
            return f"{v:.0f} kb/s"
        if self.unit == "ms":
            return f"{v:.0f} ms"
        if self.unit == "%":
            return f"{v:.0f}%"
        if self.unit == "MB":
            return f"{v:.0f} MB"
        return f"{v:.1f}"

    def format_line(self) -> str:
        return f"{self.name}  {self.format_value()}"


@dataclass
class HudSnapshot:
    stream_fps: float
    display_fps: float
    bitrate_kbps: float
    latency_ms: float | None
    jitter_ms: float
    cpu_pct: float
    mem_mb: float
    mem_pct: float


class Telemetry:
    """Samples client-side performance every `1/SAMPLE_HZ` seconds."""

    def __init__(self) -> None:
        self.stream_fps = MetricSeries("fps", "FPS", "fps", color=(120, 230, 150))
        self.bitrate = MetricSeries("net", "NET", "kbps", color=(110, 180, 255))
        self.latency = MetricSeries("lat", "LAT", "ms", color=(255, 210, 90))
        self.jitter = MetricSeries("jit", "JIT", "ms", color=(255, 150, 100))
        self.cpu = MetricSeries("cpu", "CPU", "%", color=(210, 140, 255))
        self.mem = MetricSeries("mem", "MEM", "MB", color=(200, 200, 210))
        self.series: tuple[MetricSeries, ...] = (
            self.stream_fps,
            self.bitrate,
            self.latency,
            self.jitter,
            self.cpu,
            self.mem,
        )
        self.mode = MODE_GRAPHS
        self._last_sample = 0.0
        self._prev_frames = 0
        self._prev_bytes = 0
        self._prev_t = time.monotonic()
        self._frame_intervals: Deque[float] = deque(maxlen=60)
        self._last_frame_t: float | None = None
        self._proc = None
        if psutil is not None:
            try:
                self._proc = psutil.Process(os.getpid())
                self._proc.cpu_percent(None)
            except Exception:  # pragma: no cover - sandbox / permission limits
                self._proc = None
        self._prev_cpu_t = time.process_time()
        self._prev_wall = time.monotonic()

    @property
    def visible(self) -> bool:
        return self.mode != MODE_OFF

    def cycle_mode(self) -> str:
        # Any non-off mode counts as "on" with graphs.
        self.mode = MODE_OFF if self.mode != MODE_OFF else MODE_GRAPHS
        return self.mode

    def toggle_metric(self, index: int) -> None:
        if 0 <= index < len(self.series):
            self.series[index].enabled = not self.series[index].enabled

    def note_frame(self, now: float | None = None) -> None:
        t = time.monotonic() if now is None else now
        if self._last_frame_t is not None:
            self._frame_intervals.append((t - self._last_frame_t) * 1000.0)
        self._last_frame_t = t

    def maybe_sample(
        self,
        *,
        frames: int,
        nbytes: int,
        latencies_ms: Sequence[float],
        display_fps: float,
        force: bool = False,
    ) -> HudSnapshot | None:
        now = time.monotonic()
        if not force and now - self._last_sample < 1.0 / SAMPLE_HZ:
            return None
        dt = max(now - self._prev_t, 1e-6)
        d_frames = max(0, frames - self._prev_frames)
        d_bytes = max(0, nbytes - self._prev_bytes)
        stream_fps = d_frames / dt
        bitrate_kbps = (d_bytes * 8) / 1000.0 / dt
        latency = latencies_ms[-1] if latencies_ms else None
        if len(self._frame_intervals) >= 2:
            mean = sum(self._frame_intervals) / len(self._frame_intervals)
            var = sum((x - mean) ** 2 for x in self._frame_intervals) / len(self._frame_intervals)
            jitter = var ** 0.5
        else:
            jitter = 0.0
        cpu = self._sample_cpu(now)
        mem_mb, mem_pct = self._sample_mem()

        snap = HudSnapshot(
            stream_fps=stream_fps,
            display_fps=display_fps,
            bitrate_kbps=bitrate_kbps,
            latency_ms=latency,
            jitter_ms=jitter,
            cpu_pct=cpu,
            mem_mb=mem_mb,
            mem_pct=mem_pct,
        )
        self.stream_fps.push(stream_fps)
        self.bitrate.push(bitrate_kbps)
        self.latency.push(latency)
        self.jitter.push(jitter)
        self.cpu.push(cpu)
        self.mem.push(mem_mb)

        self._prev_frames = frames
        self._prev_bytes = nbytes
        self._prev_t = now
        self._last_sample = now
        return snap

    def _sample_cpu(self, now: float) -> float:
        if self._proc is not None:
            try:
                return float(self._proc.cpu_percent(None))
            except Exception:
                self._proc = None
        cpu_t = time.process_time()
        dt = max(now - self._prev_wall, 1e-6)
        pct = max(0.0, min(100.0 * (cpu_t - self._prev_cpu_t) / dt, 100.0 * (os.cpu_count() or 1)))
        self._prev_cpu_t = cpu_t
        self._prev_wall = now
        return pct

    def _sample_mem(self) -> tuple[float, float]:
        if self._proc is not None:
            try:
                info = self._proc.memory_info()
                return info.rss / (1024 * 1024), float(self._proc.memory_percent())
            except Exception:
                self._proc = None
        try:
            import resource

            usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            rss = usage / (1024 * 1024) if usage > 10_000_000 else usage / 1024
            return float(rss), 0.0
        except Exception:  # pragma: no cover
            return 0.0, 0.0

    def active_series(self) -> list[MetricSeries]:
        return [s for s in self.series if s.enabled]


def _sparkline(pygame, surface, values: Sequence[float], rect, color, *, ymax: float | None = None) -> None:
    x, y, w, h = rect
    if len(values) < 2 or w < 4 or h < 4:
        return
    finite = [v for v in values if not math.isnan(v)]
    if not finite:
        return
    peak = ymax if ymax and ymax > 0 else max(finite) or 1.0
    peak = max(peak, 1e-6)
    n = len(values)
    pts = []
    for i, v in enumerate(values):
        px = x + int(i * (w - 1) / (n - 1))
        py = y + h - 1 - int(max(0.0, min(v / peak, 1.0)) * (h - 1))
        pts.append((px, py))
    pygame.draw.aalines(surface, color, False, pts)


def _series_ymax(series: MetricSeries, values: Sequence[float]) -> float:
    if series.unit == "%":
        return 100.0
    if series.unit == "fps":
        return max(60.0, max(values) if values else 60.0)
    if series.unit == "ms":
        return max(40.0, max(values) if values else 40.0)
    if series.unit == "kbps":
        return max(500.0, max(values) if values else 500.0)
    return max(values) if values else 1.0


def draw_hud(pygame, screen, telemetry: Telemetry, *, view_rect: tuple[int, int, int, int], font) -> None:
    """Draw a compact netgraph in the top-right of the game view.

    Layout is measured from the font so labels and values never collide.
    """
    if telemetry.mode == MODE_OFF:
        return

    active = telemetry.active_series()
    if not active:
        return

    vx, vy, vw, vh = view_rect
    pad_x, pad_y = 12, 10
    col_gap = 16
    graph_gap = 12
    graph_w = 96
    line_h = font.get_height()
    row_h = line_h + 12

    rows = []
    name_w = 0
    value_w = 0
    for series in active:
        name_surf = font.render(series.name, True, series.color)
        value_surf = font.render(series.format_value(), True, (236, 238, 242))
        name_w = max(name_w, name_surf.get_width())
        value_w = max(value_w, value_surf.get_width())
        rows.append((series, name_surf, value_surf, value_surf.get_width()))

    panel_w = pad_x * 2 + name_w + col_gap + value_w + graph_gap + graph_w
    panel_h = pad_y * 2 + row_h * len(rows)

    panel = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
    pygame.draw.rect(panel, (10, 12, 16, 150), panel.get_rect(), border_radius=6)

    value_right = pad_x + name_w + col_gap + value_w
    y = pad_y
    for series, name_surf, value_surf, vw_i in rows:
        panel.blit(name_surf, (pad_x, y))
        panel.blit(value_surf, (value_right - vw_i, y))
        values = list(series.values)
        gx = value_right + graph_gap
        gy = y + max(0, (line_h - 12) // 2)
        # Subtle track behind the sparkline so the graph reads clearly.
        pygame.draw.rect(panel, (255, 255, 255, 18), (gx, gy, graph_w, 12), border_radius=2)
        _sparkline(
            pygame,
            panel,
            values,
            (gx, gy, graph_w, 12),
            series.color,
            ymax=_series_ymax(series, values),
        )
        y += row_h

    ox = vx + max(4, vw - panel_w - 10)
    oy = vy + 10
    screen.blit(panel, (ox, oy))
