"""The one interface the server needs from "something that runs a game".

Anything that can produce frames from inputs (a fake game, MAME, a libretro
core) implements `FrameSource`. The speculative-rendering work in the spec
needs `snapshot()` / `restore()`: fork the game state, apply a *guessed* input
sequence, render, then roll back.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Collection
from typing import Any

import numpy as np

from ..controls import Controls


class FrameSource(ABC):
    #: frame size in pixels; must be constant for a given source
    width: int
    height: int
    #: number of `step()` calls since `reset()`; the "game tick"
    tick: int

    @abstractmethod
    def controls(self) -> Controls:
        """The N buttons this game accepts. Stable for the life of the source."""

    @abstractmethod
    def reset(self) -> None:
        """Start a fresh game."""

    @abstractmethod
    def step(self, held: Collection[int]) -> None:
        """Advance one tick. `held` is the set of button ids currently active."""

    @abstractmethod
    def render(self) -> np.ndarray:
        """Return the current frame as an (height, width, 3) uint8 RGB array."""

    @abstractmethod
    def snapshot(self) -> Any:
        """Return an opaque, self-contained copy of the full game state."""

    @abstractmethod
    def restore(self, state: Any) -> None:
        """Restore a state previously returned by `snapshot()`."""

    def close(self) -> None:
        """Release external resources (emulator process, etc.)."""

    def legal_buttons(self) -> frozenset[int] | None:
        """Button ids that would currently move the player's avatar, or None.

        Optional. A source that can cheaply see its maze or collision state
        returns the ids whose direction is not blocked; the Pac-Man-aware input
        predictor uses it to drop wall moves. None means "unknown".
        """
        return None

    def fork_for_speculation(self) -> FrameSource | None:
        """Optionally create an independent emulator that accepts our snapshots."""
        return None

    def expand_edges_parallel(
        self,
        parent_snapshot: Any,
        edges: list[tuple[int, ...]],
    ) -> list[tuple[tuple[int, ...], Any, np.ndarray, int]] | None:
        """Optional parallel one-step expand from `parent_snapshot`.

        Returns None if this source cannot parallelize (caller should fall back
        to serial restore/step/render). Otherwise one record per edge:
        ``(edge, child_snapshot, rgb, tick)``.
        """
        return None
