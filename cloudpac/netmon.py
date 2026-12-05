"""Server-side network monitor: RTT, bandwidth, loss, queue occupancy.

Fed by outbound FRAME accounting plus client FEEDBACK (bytes/frames received
and an echoed server_ts for RTT). Intended as the input for later adaptive
pacing / bitrate control.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from .protocol import Feedback


@dataclass
class NetSample:
    rtt_ms: float | None
    bw_down_kbps: float | None  # client goodput over last feedback interval
    bw_up_kbps: float | None  # bytes the server pushed in that interval
    loss_pct: float | None  # max(0, sent - recv) / sent over the interval
    queue_bytes: int
    queue_occupancy: float  # queue_bytes / backlog_limit in [0, ∞)
    frames_sent_total: int
    frames_dropped_queue: int

    def summary(self) -> dict:
        return {
            "rtt_ms": None if self.rtt_ms is None else round(self.rtt_ms, 1),
            "bw_down_kbps": None if self.bw_down_kbps is None else round(self.bw_down_kbps, 1),
            "bw_up_kbps": None if self.bw_up_kbps is None else round(self.bw_up_kbps, 1),
            "loss_pct": None if self.loss_pct is None else round(self.loss_pct, 2),
            "queue_bytes": self.queue_bytes,
            "queue_occupancy": round(self.queue_occupancy, 3),
            "frames_sent_total": self.frames_sent_total,
            "frames_dropped_queue": self.frames_dropped_queue,
        }


class NetworkMonitor:
    """Per-session server network path metrics."""

    def __init__(self, backlog_limit: int) -> None:
        if backlog_limit <= 0:
            raise ValueError("backlog_limit must be positive")
        self.backlog_limit = backlog_limit
        self.frames_sent_total = 0
        self.bytes_sent_total = 0
        self.frames_dropped_queue = 0
        self._sent_since_fb = 0
        self._bytes_since_fb = 0
        self.rtt_ms: float | None = None
        self.bw_down_kbps: float | None = None
        self.bw_up_kbps: float | None = None
        self.loss_pct: float | None = None
        self.queue_bytes = 0
        self.queue_occupancy = 0.0
        self._last_feedback_at = 0.0

    def note_queue(self, buffered_bytes: int) -> None:
        self.queue_bytes = max(0, int(buffered_bytes))
        self.queue_occupancy = self.queue_bytes / self.backlog_limit

    def note_frame_sent(self, nbytes: int) -> None:
        n = max(0, int(nbytes))
        self.frames_sent_total += 1
        self.bytes_sent_total += n
        self._sent_since_fb += 1
        self._bytes_since_fb += n

    def note_frame_dropped(self) -> None:
        self.frames_dropped_queue += 1

    def on_feedback(self, fb: Feedback, *, now: float | None = None) -> NetSample:
        t = time.time() if now is None else now
        dt = max((fb.interval_ms or 0) / 1000.0, 1e-6)
        self.bw_down_kbps = (fb.bytes_received * 8) / 1000.0 / dt
        self.bw_up_kbps = (self._bytes_since_fb * 8) / 1000.0 / dt
        sent = self._sent_since_fb
        if sent > 0:
            missing = max(0, sent - fb.frames_received)
            self.loss_pct = 100.0 * missing / sent
        else:
            self.loss_pct = 0.0
        if fb.echo_server_ts > 0.0:
            self.rtt_ms = max(0.0, (t - fb.echo_server_ts) * 1000.0)
        self._sent_since_fb = 0
        self._bytes_since_fb = 0
        self._last_feedback_at = t
        return self.sample()

    def sample(self) -> NetSample:
        return NetSample(
            rtt_ms=self.rtt_ms,
            bw_down_kbps=self.bw_down_kbps,
            bw_up_kbps=self.bw_up_kbps,
            loss_pct=self.loss_pct,
            queue_bytes=self.queue_bytes,
            queue_occupancy=self.queue_occupancy,
            frames_sent_total=self.frames_sent_total,
            frames_dropped_queue=self.frames_dropped_queue,
        )
