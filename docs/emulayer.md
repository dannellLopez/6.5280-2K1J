# emulayer

A small Python interface to a headless mGBA subprocess. Each immutable `State`
owns an emulator snapshot and a 240×160 RGB888 image. Branching restores that
snapshot, applies a GBA button bitmask, and runs exactly one native emulated
frame. There is no window, audio output, FPS setting, encoding, or network code.

Build instructions are in the project README.

## Python interface

Run from this repository, or install the Python package with `pip install -e .`.
The worker defaults to `build/emulayer-worker` in this checkout; override it with
`Emulator(..., worker="/path/to/emulayer-worker")` or `EMULAYER_WORKER`.
A wheel installs the Python package only; build and supply the worker separately.

```python
from emulayer import Buttons, Emulator

with Emulator("tests/fixtures/test.gba") as game:
    base = game.head
    up = base.branch(Buttons.UP)
    up_a = up.branch(Buttons.A)
    alternative = base.branch(Buttons.LEFT | Buttons.B)

    # Images belong to states: retrieving one does not run the emulator.
    image = up_a.frame()
    rgb_bytes = image.pixels
    print(image.width, image.height, image.pixel_format)
    image.save_png("preview.png")

    # Promote an existing prediction, without another emulator step.
    game.commit(up)
    # Reuses up_a while that object is still alive.
    assert game.advance(Buttons.A) is up_a

    game.head.save_checkpoint("checkpoint.zip")
    restored = game.load_checkpoint("checkpoint.zip")
```

- `game.head`: current canonical `State` (read-only property).
- `state.branch(mask)`: independent child after one frame; changes no existing
  state and does not move the canonical head.
- `game.advance(mask)`: branches from the head and makes the result canonical.
- `game.commit(state)`: promotes the head itself or any of its descendants;
  rejects stale sibling paths and states from other emulator instances.
- `state.frame()`: immutable `Frame` with tightly packed, row-major RGB888 bytes.
- `state.id`, `parent`, `input_mask`, `frame_index`: identity and ancestry. The
  initial root has index 0 and no input. Index 0 is reset, before the first
  emulated frame, and its image is black; advance to obtain gameplay pixels.
- `state.save_checkpoint(path)` / `game.load_checkpoint(path)`: save and restore
  a trusted local checkpoint. Loading makes a new canonical root, preserving its
  frame index and pixels but discarding prior ancestry. Checkpoints require the
  same ROM and worker binary, and a compatible installed mGBA library; rebuilds
  or changes to the library may invalidate them. They can be reused in another
  process on the same installation.
- `game.close()`: idempotently closes the subprocess; prefer the context manager.
  Stored images/checkpoint export remain usable after close; stepping does not.

Input masks use native GBA bits: A=1, B=2, Select=4, Start=8, Right=16,
Left=32, Up=64, Down=128, R=256, L=512. `0` means no buttons held. Each input
replaces the entire held-button set for that frame. Opposite directions pass
through unchanged; values outside the ten GBA bits are rejected.

## Ownership, determinism, and scope

There is no explicit state-release method. Snapshots and images are Python bytes;
a weak child cache permits reuse without retaining discarded predictions. Child
states hold their parents strongly, so retaining a deep path (including the
canonical head) retains that path's ancestry. Long sessions may need a future
ancestry-pruning policy; Python collection cannot free referenced ancestors.

One worker serves each emulator. Requests and canonical changes are serialized
by a lock. Speculative branches include cartridge save data and emulator RTC
state. The RTC is fixed at 2000-01-01 UTC, avoiding wall-clock-dependent branching;
this intentionally freezes time-based game mechanics. No user save file is
loaded or persisted. Sensor peripherals, link cables, cheats, and external BIOS
configuration are outside this initial implementation.

Frame indices count emulator steps, not elapsed real time. The caller controls
playback rate, timestamps, prediction probabilities, encoding, scheduling, pacing,
and deadlines. Branch requests copy a full snapshot and raw image through local
pipes; this prioritizes simplicity over throughput and is not yet a performance
claim about cloud-gaming latency.

The integration tests use the actual mGBA worker and homebrew ROM to check
branch isolation, replay after discarded predictions, input combinations,
canonical promotion, checkpoint replay across processes, pixel colors, and
collection of unused branches.
