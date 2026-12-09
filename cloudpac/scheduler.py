"""Minimal deadline / network-aware frame scheduler.

Uses NetworkMonitor samples (and optional last-frame size) to choose intra-frame
quality, a display deadline, and whether to send or skip the current
authoritative tick. The server budgets preview work separately.
"""

from __future__ import annotations

from dataclasses import dataclass

from .netmon import NetworkMonitor, NetSample


@dataclass(frozen=True)
class ScheduleDecision:
    send: bool
    quality: int
    deadline_ms: int
    reason: str
    speculative_branches: int = 0
    preview_depth: int = 1


class FrameScheduler:
    """Per-session policy. `enabled=False` keeps fixed quality/deadline (baseline)."""

    def __init__(
        self,
        *,
        base_quality: int = 80,
        base_deadline_ms: int = 100,
        min_quality: int = 25,
        max_branches: int = 0,
        max_depth: int = 1,
        enabled: bool = True,
    ) -> None:
        self.base_quality = max(1, min(95, int(base_quality)))
        self.base_deadline_ms = max(1, int(base_deadline_ms))
        self.min_quality = max(1, min(self.base_quality, int(min_quality)))
        self.max_branches = max(0, int(max_branches))
        self.max_depth = max(1, int(max_depth))
        self.enabled = enabled
        self.decisions = 0
        self.sent = 0
        self.skipped = 0

    def decide(
        self,
        netmon: NetworkMonitor,
        *,
        last_bytes: int | None = None,
    ) -> ScheduleDecision:
        self.decisions += 1
        sample = netmon.sample()
        if not self.enabled:
            decision = ScheduleDecision(
                send=sample.queue_occupancy < 1.0,
                quality=self.base_quality,
                deadline_ms=self.base_deadline_ms,
                reason="baseline" if sample.queue_occupancy < 1.0 else "queue_full",
                speculative_branches=self.max_branches,
                preview_depth=self.max_depth,
            )
            self._count(decision)
            return decision

        quality = self._quality_for(sample, last_bytes)
        deadline_ms = self._deadline_for(sample)
        branches, depth = self._speculation_for(sample)

        if sample.queue_occupancy >= 1.0:
            decision = ScheduleDecision(False, quality, deadline_ms, "queue_full", 0, 0)
        elif sample.queue_occupancy >= 0.85:
            # Outbound path already congested — skip rather than grow latency.
            decision = ScheduleDecision(False, quality, deadline_ms, "queue_pressure", 0, 0)
        elif sample.loss_pct is not None and sample.loss_pct >= 25.0 and sample.queue_occupancy >= 0.5:
            decision = ScheduleDecision(False, quality, deadline_ms, "loss_backoff", 0, 0)
        else:
            decision = ScheduleDecision(True, quality, deadline_ms, "send", branches, depth)
        self._count(decision)
        return decision

    def _speculation_for(self, sample: NetSample) -> tuple[int, int]:
        if self.max_branches == 0:
            return 0, 0
        loss = sample.loss_pct or 0.0
        occ = sample.queue_occupancy
        if occ >= 0.75 or loss >= 15.0:
            return 0, 0
        if occ >= 0.50 or loss >= 5.0:
            return min(self.max_branches, 2), min(self.max_depth, 1)
        if sample.rtt_ms is not None and sample.rtt_ms < 20.0:
            return self.max_branches, min(self.max_depth, 2)
        return self.max_branches, self.max_depth

    def _quality_for(self, sample: NetSample, last_bytes: int | None) -> int:
        q = self.base_quality
        loss = sample.loss_pct or 0.0
        occ = sample.queue_occupancy
        if occ >= 0.75 or loss >= 15.0:
            q = min(q, max(self.min_quality, self.base_quality - 40))
        elif occ >= 0.5 or loss >= 5.0:
            q = min(q, max(self.min_quality, self.base_quality - 20))
        if sample.rtt_ms is not None and sample.rtt_ms >= 120.0:
            q = min(q, max(self.min_quality, q - 10))
        # Content / encode-size pressure from the previous sent frame.
        if last_bytes is not None:
            if last_bytes >= 18_000:
                q = min(q, max(self.min_quality, self.base_quality - 25))
            elif last_bytes >= 12_000:
                q = min(q, max(self.min_quality, self.base_quality - 15))
            elif last_bytes >= 8_000:
                q = min(q, max(self.min_quality, self.base_quality - 10))
        return int(q)

    def _deadline_for(self, sample: NetSample) -> int:
        if sample.rtt_ms is None:
            return self.base_deadline_ms
        # Allow a little slack over measured RTT for jitter / encode.
        return int(max(self.base_deadline_ms, min(500, sample.rtt_ms * 1.5 + 20)))

    def _count(self, decision: ScheduleDecision) -> None:
        if decision.send:
            self.sent += 1
        else:
            self.skipped += 1

    def summary(self) -> dict:
        return {
            "enabled": self.enabled,
            "decisions": self.decisions,
            "sent": self.sent,
            "skipped": self.skipped,
            "base_quality": self.base_quality,
            "base_deadline_ms": self.base_deadline_ms,
        }
