from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntFlag
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import threading
from uuid import uuid4
import weakref
import zipfile
import zlib


class Buttons(IntFlag):
    A = 1
    B = 2
    SELECT = 4
    START = 8
    RIGHT = 16
    LEFT = 32
    UP = 64
    DOWN = 128
    R = 256
    L = 512


@dataclass(frozen=True)
class Frame:
    pixels: bytes
    width: int = 240
    height: int = 160
    pixel_format: str = "RGB888"

    def save_png(self, path: str | Path) -> None:
        """Write a lossless image without requiring Pillow."""
        def chunk(kind: bytes, data: bytes) -> bytes:
            return (struct.pack(">I", len(data)) + kind + data
                    + struct.pack(">I", zlib.crc32(kind + data)))
        stride = self.width * 3
        rows = b"".join(b"\0" + self.pixels[i:i + stride]
                        for i in range(0, len(self.pixels), stride))
        Path(path).write_bytes(
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", self.width, self.height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


@dataclass(frozen=True, eq=False)
class State:
    id: str
    parent: State | None
    input_mask: int | None
    frame_index: int
    _game: Emulator = field(repr=False)
    _snapshot: bytes = field(repr=False)
    _frame: Frame = field(repr=False)

    def frame(self) -> Frame:
        return self._frame

    def branch(self, mask: int) -> State:
        return self._game._branch(self, mask)

    def save_checkpoint(self, path: str | Path) -> None:
        self._game._save_checkpoint(self, path)


class Emulator:
    """One subprocess per ROM; requests are serialized, with no real-time pacing.

    State snapshots own their bytes. The weak cache never keeps children alive.
    A retained descendant keeps its parent chain alive for ancestry checks.
    """

    def __init__(self, rom: str | Path, *, worker: str | Path | None = None):
        rom = Path(rom).resolve(strict=True)
        worker = Path(worker or os.environ.get("EMULAYER_WORKER") or
                      Path(__file__).resolve().parent.parent / "build/emulayer-worker")
        worker = worker.resolve(strict=True)
        self._rom_hash = hashlib.sha256(rom.read_bytes()).hexdigest()
        self._worker_hash = hashlib.sha256(worker.read_bytes()).hexdigest()
        self._lock = threading.RLock()
        self._children: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
        self._closed = False
        self._process = subprocess.Popen([str(worker), str(rom)], stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, bufsize=0)
        try:
            snapshot, frame = self._receive()
            self._head = self._state(None, None, 0, snapshot, frame)
        except BaseException:
            self.close()
            raise

    @property
    def head(self) -> State:
        return self._head

    def _check_open(self):
        if self._closed:
            raise RuntimeError("Emulator is closed")

    def _read(self, n: int) -> bytes:
        data = bytearray()
        while len(data) < n:
            part = self._process.stdout.read(n - len(data))
            if not part:
                raise RuntimeError("mGBA worker stopped unexpectedly; see stderr")
            data.extend(part)
        return bytes(data)

    def _receive(self):
        n, = struct.unpack("=I", self._read(4))
        if not 0 < n <= 16 * 1024 * 1024:
            raise RuntimeError("Invalid worker snapshot length")
        return self._read(n), Frame(self._read(240 * 160 * 3))

    def _state(self, parent, mask, index, snapshot, frame):
        return State(uuid4().hex, parent, mask, index, self, snapshot, frame)

    def _branch(self, parent: State, mask: int) -> State:
        if not isinstance(mask, int) or not 0 <= mask <= 1023:
            raise ValueError("Input must be a 10-bit GBA button mask (0..1023)")
        with self._lock:
            self._check_open()
            key = (parent.id, int(mask))
            cached = self._children.get(key)
            if cached is not None:
                return cached
            state = self._branch_snapshot_locked(
                parent._snapshot, parent.frame_index, int(mask), parent=parent,
            )
            self._children[key] = state
            return state

    def branch_from_snapshot(self, snapshot: bytes, frame_index: int, mask: int) -> State:
        """Load `snapshot`, apply `mask` for one frame. Safe across worker threads
        (each Emulator still serializes its own pipe). Used to expand speculative
        trees on a pool of emulators in parallel.
        """
        if not isinstance(mask, int) or not 0 <= mask <= 1023:
            raise ValueError("Input must be a 10-bit GBA button mask (0..1023)")
        if not isinstance(snapshot, (bytes, bytearray)) or not snapshot:
            raise ValueError("snapshot must be non-empty bytes")
        with self._lock:
            self._check_open()
            return self._branch_snapshot_locked(bytes(snapshot), int(frame_index), int(mask))

    def _branch_snapshot_locked(
        self, snapshot: bytes, frame_index: int, mask: int, *, parent: State | None = None,
    ) -> State:
        request = b"B" + struct.pack("=II", len(snapshot), mask) + snapshot
        try:
            # Raw pipe writes can be short for requests larger than PIPE_BUF.
            view = memoryview(request)
            while view:
                written = self._process.stdin.write(view)
                if not written:
                    raise BrokenPipeError("worker pipe closed")
                view = view[written:]
            next_snapshot, frame = self._receive()
        except (OSError, RuntimeError):
            self.close()
            raise
        return self._state(parent, int(mask), int(frame_index) + 1, next_snapshot, frame)

    def advance(self, mask: int) -> State:
        with self._lock:
            state = self._branch(self.head, mask)
            self._head = state
            return state

    def commit(self, state: State) -> State:
        with self._lock:
            self._check_open()
            if state._game is not self:
                raise ValueError("State belongs to another emulator")
            ancestor = state
            while ancestor is not None and ancestor is not self.head:
                ancestor = ancestor.parent
            if ancestor is None:
                raise ValueError("Only descendants of the current head can be committed")
            self._head = state
            return state

    def _save_checkpoint(self, state: State, path: str | Path):
        metadata = {"version": 1, "rom": self._rom_hash, "worker": self._worker_hash,
                    "frame_index": state.frame_index, "input_mask": state.input_mask}
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("metadata.json", json.dumps(metadata))
            archive.writestr("snapshot", state._snapshot)
            archive.writestr("rgb", state.frame().pixels)

    def load_checkpoint(self, path: str | Path) -> State:
        """Restore as a new canonical root, without restoring prior ancestry.

        Checkpoints are local trusted artifacts and require the same ROM and worker.
        """
        with self._lock:
            self._check_open()
            with zipfile.ZipFile(path) as archive:
                metadata = json.loads(archive.read("metadata.json"))
                if (metadata.get("version"), metadata.get("rom"), metadata.get("worker")) != (
                        1, self._rom_hash, self._worker_hash):
                    raise ValueError("Checkpoint version, ROM, or worker does not match")
                snapshot, pixels = archive.read("snapshot"), archive.read("rgb")
            index, mask = metadata["frame_index"], metadata["input_mask"]
            if (type(index) is not int or index < 0 or
                    (mask is not None and (type(mask) is not int or not 0 <= mask <= 1023)) or
                    not 0 < len(snapshot) <= 16 * 1024 * 1024 or len(pixels) != 240 * 160 * 3):
                raise ValueError("Invalid checkpoint data")
            self._head = self._state(None, mask, index, snapshot, Frame(pixels))
            return self.head

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._process.stdin.close()
            try:
                self._process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
            self._process.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
