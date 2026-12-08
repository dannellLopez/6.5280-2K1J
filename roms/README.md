# ROMs
The default `stub` frame source does not need any ROM.

Any Game Boy Advance `.gba` works with `--source mgba`. Drop ROMs here (gitignored)
and point `--rom` at them to try different games through the same scheduler path.

```bash
# stub (no ROM)
python -m cloudpac.play --scheduler minimal --headless --duration 5 --random-inputs

# fixture homebrew ROM
python -m cloudpac.play --source mgba --rom tests/fixtures/test.gba --fps 30 \
  --scheduler minimal --headless --duration 5 --random-inputs

# your own game ROM
python -m cloudpac.play --source mgba --rom roms/your-game.gba --fps 30 \
  --scheduler minimal --windowed
```

Compare `--scheduler off` vs `--scheduler minimal` on the same ROM/trace.

## Team TODO

Obtain gameplay ROMs for demos (e.g. Pac-Man GBA). Keep them out of git.
