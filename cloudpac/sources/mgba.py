"""Adapt immutable mGBA states to cloudpac's snapshot/restore interface."""
from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

import numpy as np

from emulayer import Buttons, Emulator, State
from ..controls import Button, Controls, HOLD_MANY
from .base import FrameSource


class MgbaFrameSource(FrameSource):
    width, height = 240, 160

    def __init__(self, rom: str | Path | None = None, *,
                 worker: str | Path | None = None, **_: object):
        if rom is None:
            raise ValueError("--source mgba requires --rom /path/to/game.gba")
        self._rom = rom
        self._worker = worker
        self._game = Emulator(rom, worker=worker)
        self._state = self._game.head
        self._initial = self._state

    @property
    def tick(self) -> int:
        return self._state.frame_index

    def controls(self) -> Controls:
        # Arrows + WASD for the d-pad. Z/X = A/B (mGBA defaults). Q/E = L/R.
        # Enter/return = Start; Space or Backspace = Select. key_index keeps the
        # first claim on a key, so movement owns A/S before shoulders could.
        return Controls(HOLD_MANY, (
            Button(int(Buttons.UP), "Up", ("up", "w")),
            Button(int(Buttons.DOWN), "Down", ("down", "s")),
            Button(int(Buttons.LEFT), "Left", ("left", "a")),
            Button(int(Buttons.RIGHT), "Right", ("right", "d")),
            Button(int(Buttons.A), "A", ("z",)),
            Button(int(Buttons.B), "B", ("x",)),
            Button(int(Buttons.L), "L", ("q",)),
            Button(int(Buttons.R), "R", ("e",)),
            Button(int(Buttons.START), "Start", ("return", "enter")),
            Button(int(Buttons.SELECT), "Select", ("space", "backspace")),
        ))

    def reset(self) -> None:
        self._state = self._initial

    def step(self, held: Collection[int]) -> None:
        mask = 0
        valid = {int(button) for button in Buttons}
        for button in held:
            if button not in valid:
                raise ValueError(f"Unknown GBA button id: {button!r}")
            mask |= button
        self._state = self._state.branch(mask)

    def render(self) -> np.ndarray:
        return np.frombuffer(self._state.frame().pixels, dtype=np.uint8).reshape(
            self.height, self.width, 3).copy()

    def snapshot(self) -> State:
        return self._state

    def restore(self, state: State) -> None:
        if not isinstance(state, State) or state._game is not self._game:
            raise ValueError("Snapshot belongs to another frame source")
        self._state = state

    def close(self) -> None:
        self._game.close()
