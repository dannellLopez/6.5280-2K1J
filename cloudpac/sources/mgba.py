"""Adapt immutable mGBA states to cloudpac's snapshot/restore interface."""
from __future__ import annotations

import os
from collections.abc import Collection
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from emulayer import Buttons, Emulator, State
from ..controls import Button, Controls, HOLD_MANY
from .base import FrameSource


def _button_mask(held: Collection[int]) -> int:
    mask = 0
    valid = {int(button) for button in Buttons}
    for button in held:
        if button not in valid:
            raise ValueError(f"Unknown GBA button id: {button!r}")
        mask |= int(button)
    return mask


class MgbaFrameSource(FrameSource):
    width, height = 240, 160
    # GBA ARM7TDMI cycles per second / cycles per video frame.
    native_fps = 16_777_216 / 280_896
    # True: zlib RGB (cheap, steady cadence on small VMs). False: DCT I/P.
    # Live play prefers stable frame timing over DCT compression gains.
    _pixel_exact_video = True

    def __init__(
        self,
        rom: str | Path | None = None,
        *,
        worker: str | Path | None = None,
        tree_workers: int | None = None,
        **_: object,
    ):
        if rom is None:
            raise ValueError("--source mgba requires --rom /path/to/game.gba")
        self._rom = rom
        self._worker = worker
        self._game = Emulator(rom, worker=worker)
        self._state = self._game.head
        self._initial = self._state
        if tree_workers is None:
            tree_workers = int(os.environ.get("CLOUDPAC_TREE_WORKERS", "4"))
        self._tree_workers = max(1, int(tree_workers))
        self._pool: list[Emulator] = []
        self._snapshot_emulators = {self._game}
        self._speculative = False

    @property
    def tick(self) -> int:
        return self._state.frame_index

    def controls(self) -> Controls:
        # Intentionally match upstream mGBA defaults: X/Z = A/B, A/S = L/R.
        # Do not add WASD aliases: A/S must remain available for the shoulders.
        # https://github.com/mgba-emu/mgba#controls
        return Controls(HOLD_MANY, (
            Button(int(Buttons.UP), "Up", ("up",)),
            Button(int(Buttons.DOWN), "Down", ("down",)),
            Button(int(Buttons.LEFT), "Left", ("left",)),
            Button(int(Buttons.RIGHT), "Right", ("right",)),
            Button(int(Buttons.A), "A", ("x",)),
            Button(int(Buttons.B), "B", ("z",)),
            Button(int(Buttons.L), "L", ("a",)),
            Button(int(Buttons.R), "R", ("s",)),
            Button(int(Buttons.START), "Start", ("return", "enter")),
            Button(int(Buttons.SELECT), "Select", ("backspace",)),
        ))
    def reset(self) -> None:
        self._state = self._initial

    def step(self, held: Collection[int]) -> None:
        mask = _button_mask(held)
        if self._speculative:
            self._state = self._game.branch_from_snapshot(self._state._snapshot, self.tick, mask)
        else:
            self._state = self._state.branch(mask)

    def render(self) -> np.ndarray:
        return np.frombuffer(self._state.frame().pixels, dtype=np.uint8).reshape(
            self.height, self.width, 3).copy()

    def snapshot(self) -> State:
        return self._state

    def restore(self, state: State) -> None:
        if not isinstance(state, State):
            raise ValueError("Snapshot belongs to another frame source")
        if state._game is self._game:
            self._state = state
            return
        if state._game not in self._snapshot_emulators:
            raise ValueError("Snapshot belongs to another frame source")
        # Parallel tree workers produce States on pool emulators. Re-wrap the
        # snapshot/frame onto the primary emulator without an extra worker step.
        self._state = self._game._state(
            None, state.input_mask, state.frame_index, state._snapshot, state._frame,
        )

    def fork_for_speculation(self) -> MgbaFrameSource:
        fork = MgbaFrameSource(self._rom, worker=self._worker, tree_workers=self._tree_workers)
        fork._snapshot_emulators = self._snapshot_emulators
        self._snapshot_emulators.add(fork._game)
        fork._speculative = True
        return fork

    def _ensure_pool(self) -> list[Emulator]:
        # Primary emulator is index 0; extras handle concurrent speculative branches.
        if not self._pool:
            self._pool = [self._game]
        while len(self._pool) < self._tree_workers:
            emulator = Emulator(self._rom, worker=self._worker)
            self._pool.append(emulator)
            self._snapshot_emulators.add(emulator)
        return self._pool

    def expand_edges_parallel(
        self,
        parent_snapshot: State,
        edges: list[tuple[int, ...]],
    ) -> list[tuple[tuple[int, ...], State, np.ndarray, int]] | None:
        if not isinstance(parent_snapshot, State) or not edges:
            return None
        pool = self._ensure_pool()
        snap = parent_snapshot._snapshot
        parent_tick = parent_snapshot.frame_index

        def one(item: tuple[int, tuple[int, ...]]):
            index, edge = item
            emu = pool[index % len(pool)]
            child = emu.branch_from_snapshot(snap, parent_tick, _button_mask(edge))
            rgb = np.frombuffer(child.frame().pixels, dtype=np.uint8).reshape(
                self.height, self.width, 3).copy()
            return edge, child, rgb, child.frame_index

        workers = min(len(pool), len(edges))
        if workers <= 1:
            return [one((0, edges[0]))] if len(edges) == 1 else [one((i, e)) for i, e in enumerate(edges)]
        with ThreadPoolExecutor(max_workers=workers) as pool_ex:
            return list(pool_ex.map(one, list(enumerate(edges))))

    def close(self) -> None:
        seen = {id(self._game)}
        self._game.close()
        for emu in self._pool:
            if id(emu) in seen:
                continue
            seen.add(id(emu))
            emu.close()
        self._pool.clear()
