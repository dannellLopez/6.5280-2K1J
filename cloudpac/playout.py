"""Bounded, ordered frame selection shared by the network and display threads."""
from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock

import numpy as np

from .protocol import FrameHeader

Frame = tuple[FrameHeader, np.ndarray]


@dataclass(frozen=True)
class Preview:
    frame: Frame
    path: tuple[int, ...] | None
    expires: float


class PlayoutBuffer:
    def __init__(self, stride: int, capacity: int = 4):
        self._stride = stride
        self._capacity = capacity
        self._confirmed: deque[Frame] = deque(maxlen=capacity)
        self._previews: dict[int, Preview] = {}
        self._deadlines: deque[tuple[float, int, int | None]] = deque(maxlen=capacity)
        self._pending_changes: deque[int] = deque(maxlen=capacity)
        self._clock_started = False
        self._current: Frame | None = None
        self._lock = Lock()

    def confirm(self, frame: Frame, still_valid: Callable[[Preview], bool]) -> None:
        with self._lock:
            tick = frame[0].tick
            self._previews = {
                future: preview for future, preview in self._previews.items()
                if future > tick and still_valid(preview)
            }
            if self._current is None or tick > self._current[0].tick:
                self._confirmed.append(frame)

    def preview(self, frame: Frame, expires: float, path: tuple[int, ...] | None = None) -> None:
        with self._lock:
            tick = frame[0].tick
            if self._current is not None and tick <= self._current[0].tick:
                return
            if self._confirmed and tick <= self._confirmed[-1][0].tick:
                return
            self._previews[tick] = Preview(frame, path, expires)
            if len(self._previews) > self._capacity:
                del self._previews[max(self._previews)]

    def next_frame(self) -> Frame | None:
        """Select a frame for the current input deadline."""
        with self._lock:
            if not self._deadlines and not self._clock_started and self._confirmed:
                # Provide an initial image while waiting for the first input.
                self._current = self._confirmed[-1]
                self._confirmed.clear()
            return self._next_scheduled(time.monotonic())

    def schedule(self, tick: int, deadline: float, changed_seq: int | None = None) -> None:
        """Reserve a display slot on the input clock."""
        with self._lock:
            self._deadlines.append((deadline, tick, changed_seq))

    def invalidate_from(self, tick: int) -> None:
        with self._lock:
            self._previews = {future: p for future, p in self._previews.items() if future < tick}

    def _next_scheduled(self, now: float) -> Frame | None:
        target = None
        boundary_seq = None
        while self._deadlines and self._deadlines[0][0] <= now:
            _, target, changed_seq = self._deadlines.popleft()
            if changed_seq is not None:
                boundary_seq = changed_seq
                self._pending_changes.append(changed_seq)
        if target is None:
            return self._current

        self._clock_started = True
        waiting = self._pending_changes[0] if self._pending_changes else None
        confirmed = None
        while self._confirmed and self._confirmed[0][0].tick <= target:
            confirmed = self._confirmed.popleft()
            if waiting is not None and confirmed[0].input_seq >= waiting:
                # Show the first confirmation covering a missed input change
                # before advancing past it, even if more frames are ready.
                break
        preview = self._previews.get(target)
        if preview is not None and now < preview.expires:
            if waiting is None:
                use_preview = confirmed is None or confirmed[0].tick != target
            else:
                use_preview = (waiting == boundary_seq == preview.frame[0].input_seq
                               and (confirmed is None or confirmed[0].input_seq < waiting))
            if use_preview:
                confirmed = preview.frame
        if confirmed is not None and (
                self._current is None or confirmed[0].tick > self._current[0].tick):
            self._current = confirmed
            while self._pending_changes and self._pending_changes[0] <= confirmed[0].input_seq:
                self._pending_changes.popleft()
        # Misses do not move the clock. Older guesses cannot fill a later slot.
        self._previews = {tick: p for tick, p in self._previews.items() if tick > target}
        return self._current
