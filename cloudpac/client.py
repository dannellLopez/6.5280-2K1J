"""Thin client: connects to a (possibly remote) server, displays the streamed
frames, and sends button presses back.

    python -m cloudpac.client --host SERVER_IP --port 5280
    python -m cloudpac.client --host SERVER_IP --headless --duration 10 --random-inputs

The window is the game GUI. It draws whatever buttons the server advertised
in HELLO (Pac-Man advertises four) and sends the active set of button ids.
Esc quits.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import json
import random
import socket
import statistics
import threading
import time
from dataclasses import dataclass, field, replace

import numpy as np

from . import DEFAULT_PORT
from .codec import CODEC_ID, StreamCodec
from .evaluation import Evaluation
from .controls import Controls
from .preview import apply_patch
from .protocol import (
    FLAG_PREVIEW_ALIAS,
    FLAG_PREVIEW_PATH,
    MSG_BYE,
    MSG_FRAME,
    MSG_INPUT_STATUS,
    MSG_HELLO,
    PROTO_VERSION,
    MSG_INPUT_TICK,
    Feedback,
    FrameHeader,
    pack_feedback,
    pack_hello,
    pack_input,
    pack_message,
    read_message,
    unpack_frame,
    unpack_hello,
    unpack_preview_path,
)
from .hud import Telemetry, draw_hud
from .replay import load_trace, save_trace
from .ui import ControlState, key_index, layout_window, with_wasd_aliases

_BG = (14, 14, 18)
_SCREEN = (0, 0, 0)
_BEZEL = (42, 44, 58)
_CHROME = (22, 22, 28)
_BUTTON = (48, 50, 64)
_BUTTON_ON = (255, 204, 64)
_TEXT = (240, 240, 245)
_TEXT_ON = (28, 28, 32)
_HINT = (150, 152, 168)
_HINT_ON = (90, 68, 16)
_STATUS = (176, 176, 188)
_RULE = (58, 60, 74)


@dataclass
class Stats:
    frames: int = 0
    bytes: int = 0
    previews_received: int = 0
    preview_latencies_ms: list[float] = field(default_factory=list)
    started: float = field(default_factory=time.monotonic)
    latencies_ms: list = field(default_factory=list)

    def summary(self) -> dict:
        elapsed = max(time.monotonic() - self.started, 1e-9)
        out = {
            "frames": self.frames,
            "seconds": round(elapsed, 2),
            "preview_frames_received": self.previews_received,
            "inputs_previewed": len(self.preview_latencies_ms),
            "input_to_preview_ready_ms_p50": (round(statistics.median(self.preview_latencies_ms), 2)
                                              if self.preview_latencies_ms else None),
            "fps": round((self.frames - self.previews_received) / elapsed, 1),
            "kbit_per_s": round(self.bytes * 8 / 1000 / elapsed, 1),
            "inputs_measured": len(self.latencies_ms),
        }
        if self.latencies_ms:
            lat = sorted(self.latencies_ms)
            out["input_to_frame_ms"] = {
                "p50": round(statistics.median(lat), 1),
                "p95": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 1),
                "max": round(lat[-1], 1),
            }
        return out


@dataclass
class PreviewWindow:
    header: FrameHeader
    rgb: np.ndarray
    arrival: float
    patches: dict[tuple[int, ...], tuple[FrameHeader, bytes]] = field(default_factory=dict)


class StreamClient:
    """Network side of the client. All coroutines run on one asyncio loop;
    `send_buttons_threadsafe` may be called from any thread (e.g. a GUI thread)."""

    def __init__(self, host: str, port: int = DEFAULT_PORT, *, display_fps=None, evaluation=None, run_label="unspecified", mode="headless", workload=None) -> None:
        self.host, self.port = host, port
        self.display_fps = display_fps
        self.evaluation = None
        self._evaluation_path = evaluation
        self._evaluation_metadata = {"label": run_label, "mode": mode, "host": host,
                                     "port": port, "workload": workload}
        self.params: dict = {}
        self.controls = Controls("select_one", ())
        self.latest: tuple[FrameHeader, np.ndarray] | None = None
        self._confirmed: tuple[FrameHeader, np.ndarray] | None = None
        self._base_arrival = 0.0
        self._last_path_confirmation = 0
        self._branches: tuple[tuple[int, ...], ...] = ()
        self._previews: dict[tuple[int, ...], tuple[FrameHeader, bytes]] = {}
        self._preview_windows: dict[int, PreviewWindow] = {}
        self._input_history: dict[int, tuple[int, ...] | None] = {}
        self.stats = Stats()
        self.telemetry = Telemetry()
        self.recorded_inputs: list[tuple[float, tuple[int, ...]]] = []
        self._loop: asyncio.AbstractEventLoop | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._reader: asyncio.StreamReader | None = None
        self._seq = 0
        self._held = ()
        self._previewed_seq = 0
        self._pending: dict[int, float] = {}
        self._preview_inputs: dict[int, dict] = {}
        self._lock = threading.Lock()
        self._t0 = time.monotonic()
        self.closed: asyncio.Event | None = None  # created in connect()
        self._video = StreamCodec()

    async def connect(self, timeout: float = 10.0) -> dict:
        self._loop = asyncio.get_running_loop()
        self.closed = asyncio.Event()
        try:
            self._reader, self._writer = await asyncio.wait_for(
                asyncio.open_connection(self.host, self.port), timeout
            )
        except (OSError, asyncio.TimeoutError) as exc:
            why = str(exc) or type(exc).__name__
            raise ConnectionError(
                f"could not connect to {self.host}:{self.port} ({why}). "
                "Is the server running, and is the port open in its firewall / security group?"
            ) from exc
        sock = self._writer.get_extra_info("socket")
        if sock is not None:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._writer.write(pack_hello(client="cloudpac-client", display_fps=self.display_fps, preview_v1=True, preview_alias_v1=True, preview_path_v1=True, evaluation=bool(self._evaluation_path)))
        try:
            await self._writer.drain()
            msg_type, payload = await asyncio.wait_for(read_message(self._reader), timeout)
        except (OSError, asyncio.TimeoutError) as exc:
            why = str(exc) or type(exc).__name__
            raise ConnectionError(
                f"connected to {self.host}:{self.port} but got no HELLO ({why}). "
                "The server may be hung — restart cloudpac on the VM."
            ) from exc
        if msg_type != MSG_HELLO:
            raise ConnectionError("server did not send HELLO")
        self.params = unpack_hello(payload)
        if "error" in self.params:
            raise ConnectionError(self.params["error"])
        if self.display_fps is not None and "frame_stride" not in self.params:
            raise ConnectionError("server does not support --display-fps")
        if self.params.get("proto") != PROTO_VERSION:
            raise ConnectionError(f"protocol mismatch: server={self.params.get('proto')} client={PROTO_VERSION}")
        if self.params.get("codec") != CODEC_ID:
            raise ConnectionError(f"unsupported codec {self.params.get('codec')!r}")
        try:
            self.controls = Controls.from_json(self.params["controls"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ConnectionError(f"server HELLO has no usable controls catalog ({exc})") from exc
        self._branches = tuple(tuple(ids) for ids in self.params.get("preview_buttons", []))
        self._confirmed = self.latest = None
        self._previews.clear()
        self._preview_windows.clear()
        self._input_history.clear()
        self._last_path_confirmation = 0
        self.stats = Stats()
        self.telemetry = Telemetry()
        self._t0 = time.monotonic()
        if self._evaluation_path:
            self.evaluation = Evaluation(self._evaluation_path, {
                **self._evaluation_metadata, "server": self.params})
        return self.params

    async def run(self) -> None:
        """Receive frames until the connection closes."""
        assert self._reader is not None and self._writer is not None
        fb_task = asyncio.create_task(self._feedback_loop())
        try:
            while True:
                msg_type, payload = await read_message(self._reader)
                if msg_type == MSG_FRAME:
                    self._on_frame(*unpack_frame(payload), nbytes=len(payload))
                elif msg_type == MSG_INPUT_STATUS and self.evaluation:
                    event = json.loads(payload)
                    self.evaluation.emit('input_status', **event)
                elif msg_type == MSG_INPUT_TICK and self.evaluation:
                    event = json.loads(payload)
                    self.evaluation.emit('input_tick', stamp=time.monotonic(), **event)
                elif msg_type == MSG_BYE:
                    break
                # Unknown types are ignored so a newer server can add messages.
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            fb_task.cancel()
            assert self.closed is not None
            self.closed.set()

    def _on_frame(self, header: FrameHeader, image: bytes, nbytes: int) -> None:
        now = time.monotonic()
        self.stats.frames += 1
        self.stats.bytes += nbytes
        if self.evaluation:
            self.evaluation.emit('received', stamp=now, tick=header.tick,
                                 input_seq=header.input_seq, bytes=nbytes + 5,
                                 speculative=header.speculative, alias=bool(header.flags & FLAG_PREVIEW_ALIAS))
        if header.speculative:
            self.stats.previews_received += 1
            if header.flags & FLAG_PREVIEW_PATH:
                try:
                    path, patch = unpack_preview_path(image)
                except ValueError:
                    return
                self._receive_path(header, path, patch)
                return
            valid_branch = 1 <= header.branch_id <= len(self._branches)
            matches_base = bool(self._confirmed and header.base_tick == self._confirmed[0].tick
                                and header.tick == header.base_tick + self.params.get("frame_stride", 1)
                                and header.input_seq == self._confirmed[0].input_seq)
            if not valid_branch or not matches_base:
                if self.evaluation:
                    self.evaluation.emit(
                        'preview_rejected', stamp=now, tick=header.tick, base_tick=header.base_tick,
                        input_seq=header.input_seq,
                        reason='unknown_branch' if not valid_branch else 'base_mismatch',
                        confirmed_tick=self._confirmed[0].tick if self._confirmed else None,
                    )
            else:
                buttons = self._branches[header.branch_id - 1]
                attempt = self._preview_inputs.get(self._seq)
                if attempt is not None and attempt['buttons'] == buttons:
                    attempt['candidate_seen'] = True
                    attempt['candidate_tick'] = header.tick
                    attempt['candidate_age_ms'] = (now - self._base_arrival) * 1000
                if self.evaluation:
                    self.evaluation.emit(
                        'preview_candidate', stamp=now, tick=header.tick, base_tick=header.base_tick,
                        input_seq=self._seq, branch_id=header.branch_id, buttons=buttons,
                        matches_current_input=(buttons == self._held),
                        age_ms=round((now - self._base_arrival) * 1000, 3),
                    )
                if header.flags & FLAG_PREVIEW_ALIAS:
                    if not self.params.get('preview_alias_v1') or len(image) != 1 or not 1 <= image[0] <= len(self._branches):
                        if self.evaluation:
                            self.evaluation.emit('preview_rejected', stamp=now, tick=header.tick,
                                                 base_tick=header.base_tick, input_seq=self._seq,
                                                 reason='invalid_alias')
                        return
                    target = self._previews.get(self._branches[image[0] - 1])
                    if target is None or target[0].flags & FLAG_PREVIEW_ALIAS:
                        if self.evaluation:
                            self.evaluation.emit('preview_rejected', stamp=now, tick=header.tick,
                                                 base_tick=header.base_tick, input_seq=self._seq,
                                                 reason='alias_target_missing')
                        return
                    image = target[1]
                self._previews[buttons] = (header, image)
                if self.params.get("preview_path_depth", 1) > 1:
                    self._receive_path(header, (header.branch_id,), image)
                    return
                if buttons == self._held and self._seq in self._pending:
                    self._try_preview(buttons, self._seq, self._pending[self._seq])
            return
        old_base_tick = self._confirmed[0].tick if self._confirmed else None
        for seq, attempt in list(self._preview_inputs.items()):
            if attempt['base_tick'] == old_base_tick:
                if attempt.get('outcome') != 'ready' and self.evaluation:
                    reason = ('branch_unavailable' if not attempt['branch_available'] else
                              'candidate_not_received' if not attempt['candidate_seen'] else
                              attempt.get('last_reason', 'candidate_not_used'))
                    self.evaluation.emit(
                        'preview_window_closed', stamp=now, input_seq=seq,
                        buttons=attempt['buttons'], base_tick=old_base_tick,
                        candidate_seen=attempt['candidate_seen'],
                        candidate_tick=attempt.get('candidate_tick'),
                        candidate_age_ms=attempt.get('candidate_age_ms'), reason=reason,
                    )
                self._preview_inputs.pop(seq, None)
        self._previews.clear()
        self._base_arrival = now
        rgb = self._video.decode(image)
        decoded_at = time.monotonic()
        if self.evaluation:
            self.evaluation.emit('decoded', stamp=decoded_at, tick=header.tick,
                                 input_seq=header.input_seq, decode_ms=(decoded_at - now) * 1000)
        current = self.latest
        self._confirmed = (header, rgb)
        self._reconcile_paths(header)
        if not (current is not None and current[0].speculative
                and current[0].tick > header.tick
                and current[0].base_tick in self._preview_windows):
            self.latest = self._confirmed
        self.telemetry.note_frame(now)
        with self._lock:
            # Only the exact sequence is known to have produced this frame.
            # Older pending inputs may have been superseded before simulation.
            stamp = self._pending.get(header.input_seq)
            if stamp is not None:
                self.stats.latencies_ms.append((decoded_at - stamp) * 1000)
            for seq in [s for s in self._pending if s <= header.input_seq]:
                self._pending.pop(seq)

    def _history_path(self, start: int, end: int) -> tuple[int, ...] | None:
        path = []
        for seq in range(start + 1, end + 1):
            buttons = self._input_history.get(seq)
            if buttons not in self._branches:
                return None
            path.append(self._branches.index(buttons) + 1)
        return tuple(path)

    def _receive_path(self, header, path, patch):
        depth = self.params.get("preview_path_depth", 1)
        stride = self.params.get("frame_stride", 1)
        if (depth <= 1 or not self._confirmed or not 1 <= len(path) <= depth
                or path[0] != header.branch_id or any(not 1 <= i <= len(self._branches) for i in path)
                or header.base_tick != self._confirmed[0].tick
                or header.input_seq != self._confirmed[0].input_seq
                or header.tick != header.base_tick + len(path) * stride):
            return
        window = self._preview_windows.get(header.base_tick)
        if window is None:
            window = PreviewWindow(*self._confirmed, self._base_arrival)
            self._preview_windows[header.base_tick] = window
        if len(path) > 1 and path[:-1] not in window.patches:
            return
        window.patches[path] = (header, patch)
        if self.evaluation:
            self.evaluation.emit("preview_path_received", base_tick=header.base_tick, tick=header.tick,
                                 path=path, depth=len(path))
        stamp = self._pending.get(self._seq)
        if stamp is not None:
            self._try_path(self._held, self._seq, stamp)

    def _reconcile_paths(self, confirmed):
        stride = self.params.get("frame_stride", 1)
        for base, window in list(self._preview_windows.items()):
            depth, remainder = divmod(confirmed.tick - base, stride)
            prefix = None
            if not remainder and 0 < depth < self.params.get("preview_path_depth", 1):
                if confirmed.input_seq == window.header.input_seq + depth:
                    prefix = self._history_path(window.header.input_seq, confirmed.input_seq)
            # Accept only paths that extend a confirmed prefix, with one matching
            # input per display boundary. A jump may hide a superseded input.
            if (prefix not in window.patches
                    or confirmed.tick != self._last_path_confirmation + stride):
                del self._preview_windows[base]
                continue
            window.patches = {path: payload for path, payload in window.patches.items()
                              if path[:min(depth, len(path))] == prefix[:len(path)]}
        self._last_path_confirmation = confirmed.tick

    def _try_path(self, ids, seq, stamp):
        if self._previewed_seq == seq or not self._confirmed:
            return
        stride = self.params.get("frame_stride", 1)
        interval = stride / self.params.get("fps", 60)
        depth = self.params.get("preview_path_depth", 1)
        for base, window in reversed(self._preview_windows.items()):
            steps = seq - window.header.input_seq
            if not 1 <= steps <= depth:
                continue
            path = self._history_path(window.header.input_seq, seq)
            candidate = window.patches.get(path)
            if not candidate:
                continue
            header, _ = candidate
            if header.tick <= self._confirmed[0].tick:
                continue
            expires = window.arrival + header.deadline_ms / 1000 + (steps - 1) * interval
            if time.monotonic() >= expires:
                continue
            rgb = window.rgb
            for i in range(1, steps + 1):
                rgb = apply_patch(rgb, window.patches[path[:i]][1])
            ready = time.monotonic()
            if ready >= expires:
                continue
            self.latest = replace(header, input_seq=seq), rgb
            self._previewed_seq = seq
            attempt = self._preview_inputs.get(seq)
            if attempt is not None:
                attempt.update(outcome="ready", candidate_seen=True, candidate_tick=header.tick)
            self.stats.preview_latencies_ms.append((ready - stamp) * 1000)
            if self.evaluation:
                self.evaluation.emit("preview_ready", stamp=ready, tick=header.tick, input_seq=seq,
                                     buttons=ids, base_tick=base, depth=steps, path=path,
                                     input_to_ready_ms=(ready - stamp) * 1000,
                                     preview_age_ms=(ready - window.arrival) * 1000)
            return

    async def _feedback_loop(self, interval: float = 1.0) -> None:
        last_frames, last_bytes, last_t = 0, 0, time.monotonic()
        while True:
            await asyncio.sleep(interval)
            now = time.monotonic()
            tick = self._confirmed[0].tick if self._confirmed else 0
            echo_ts = self._confirmed[0].server_ts if self._confirmed else 0.0
            fb = Feedback(
                tick,
                self.stats.frames - last_frames,
                self.stats.bytes - last_bytes,
                int((now - last_t) * 1000),
                echo_server_ts=echo_ts,
            )
            last_frames, last_bytes, last_t = self.stats.frames, self.stats.bytes, now
            assert self._writer is not None
            self._writer.write(pack_feedback(fb))

    def send_buttons(self, buttons, stamp: float | None = None, *, pressed=(), released=()) -> None:
        """Send the full set of active button ids. Must run on the client's event loop."""
        assert self._writer is not None
        ids = tuple(sorted({int(b) for b in buttons}))
        pressed_ids = tuple(sorted({int(b) for b in pressed}))
        released_ids = tuple(sorted({int(b) for b in released}))
        changed = ids != self._held
        with self._lock:
            self._seq += 1
            seq = self._seq
            t = stamp if stamp is not None else time.monotonic()
            self._pending[seq] = t
        if self.evaluation:
            self.evaluation.emit('input', stamp=t, seq=seq, buttons=ids,
                                 pressed=pressed_ids, released=released_ids)
        self._preview_inputs[seq] = {
            'buttons': ids,
            'base_tick': self._confirmed[0].tick if self._confirmed else None,
            'branch_available': ids in self._branches,
            'candidate_seen': ids in self._previews,
        }
        self.recorded_inputs.append((t - self._t0, ids))
        self._writer.write(pack_input(seq, ids, time.time(), pressed=pressed_ids,
                                       released=released_ids))
        self._held = ids
        depth = self.params.get("preview_path_depth", 1)
        if depth > 1:
            self._input_history[seq] = ids if set(pressed_ids).issubset(ids) else None
            self._input_history.pop(seq - 2 * depth, None)
        if changed or pressed_ids or released_ids:
            self.latest = self._confirmed
            self._previewed_seq = 0
        if depth > 1:
            self._try_path(ids, seq, t)
        else:
            self._try_preview(ids, seq, t)

    def _try_preview(self, ids, seq, t):
        attempt = self._preview_inputs.get(seq)

        def note(reason, **fields):
            if attempt is not None:
                attempt['last_reason'] = reason
            if self.evaluation:
                self.evaluation.emit('preview_attempt', seq=seq, buttons=ids,
                                     reason=reason, **fields)

        if self._previewed_seq == seq:
            note('already_previewed')
            return
        if self._confirmed is None:
            note('no_confirmed_base')
            return
        if ids not in self._branches:
            note('branch_unavailable')
            return
        preview = self._previews.get(ids)
        if preview is None:
            note('candidate_not_received')
            return
        header, image = preview
        if attempt is not None:
            attempt['candidate_seen'] = True
            attempt['candidate_tick'] = header.tick
            attempt['candidate_age_ms'] = (time.monotonic() - self._base_arrival) * 1000
        expires = self._base_arrival + header.deadline_ms / 1000
        if header.input_seq > seq:
            note('input_sequence_mismatch', candidate_tick=header.tick)
            return
        if header.base_tick != self._confirmed[0].tick:
            note('base_tick_mismatch', candidate_tick=header.tick)
            return
        if time.monotonic() >= expires:
            note('expired', candidate_tick=header.tick,
                 age_ms=round((time.monotonic() - self._base_arrival) * 1000, 3))
            return
        current = self.latest[0] if self.latest is not None else None
        if (current is not None and current.speculative
                and current.base_tick == header.base_tick
                and current.branch_id == header.branch_id):
            self._previewed_seq = seq
            return
        rgb = apply_patch(self._confirmed[1], image)
        ready = time.monotonic()
        if ready >= expires:
            note('expired_during_patch', candidate_tick=header.tick)
            return
        self.latest = (replace(header, input_seq=seq), rgb)
        self._previewed_seq = seq
        if attempt is not None:
            attempt['outcome'] = 'ready'
        self.stats.preview_latencies_ms.append((ready - t) * 1000)
        if self.evaluation:
            self.evaluation.emit('preview_ready', stamp=ready, tick=header.tick, input_seq=seq,
                                 buttons=ids, base_tick=header.base_tick,
                                 input_to_ready_ms=round((ready - t) * 1000, 3),
                                 preview_age_ms=round((ready - self._base_arrival) * 1000, 3))
        note('ready', candidate_tick=header.tick,
             age_ms=round((ready - self._base_arrival) * 1000, 3))

    def send_buttons_threadsafe(self, buttons, *, pressed=(), released=()) -> None:
        assert self._loop is not None
        ids = tuple(buttons)
        stamp = time.monotonic()
        press_edges, release_edges = tuple(pressed), tuple(released)
        self._loop.call_soon_threadsafe(
            lambda: self.send_buttons(ids, stamp, pressed=press_edges, released=release_edges)
        )

    async def close(self, reason="closed") -> None:
        self._video.close()
        if self.evaluation:
            self.evaluation.close(reason)
        if self._writer is None:
            return
        with contextlib.suppress(Exception):
            self._writer.write(pack_message(MSG_BYE))
            await self._writer.drain()
        self._writer.close()
        with contextlib.suppress(Exception):
            await self._writer.wait_closed()


async def _drive_inputs(client: StreamClient, args: argparse.Namespace) -> None:
    start = time.monotonic()
    fps = max(1, float(client.params.get("input_fps", client.params.get("fps", 60))))
    dt = 1.0 / fps
    trace = load_trace(args.replay) if args.replay else []
    trace_index = 0
    button_ids = [button.id for button in client.controls.buttons]
    rng = random.Random(args.seed)
    buttons: frozenset[int] = frozenset()
    pressed_edges: set[int] = set()
    released_edges: set[int] = set()
    next_sample = start
    next_random_change = start

    while True:
        now = time.monotonic()
        if args.replay:
            while trace_index < len(trace) and start + trace[trace_index][0] <= now:
                new_buttons = frozenset(trace[trace_index][1])
                pressed_edges.update(new_buttons - buttons)
                released_edges.update(buttons - new_buttons)
                buttons = new_buttons
                trace_index += 1
        elif args.random_inputs and button_ids and now >= next_random_change:
            new_buttons = frozenset((rng.choice(button_ids),))
            pressed_edges.update(new_buttons - buttons)
            released_edges.update(buttons - new_buttons)
            buttons = new_buttons
            next_random_change = now + 0.4

        if now >= next_sample:
            client.send_buttons(buttons, stamp=now, pressed=pressed_edges, released=released_edges)
            pressed_edges.clear()
            released_edges.clear()
            next_sample += dt
            if next_sample < now - dt:
                next_sample = now + dt
        await asyncio.sleep(max(0.0, next_sample - time.monotonic()))


def _make_client(args, mode):
    workload = {"replay": args.replay, "random_inputs": args.random_inputs, "seed": args.seed,
                "requested_duration_s": args.duration}
    if args.replay:
        import hashlib
        from pathlib import Path
        workload["trace_sha256"] = hashlib.sha256(Path(args.replay).read_bytes()).hexdigest()
    return StreamClient(args.host, args.port, display_fps=getattr(args, "display_fps", None),
                        evaluation=getattr(args, 'evaluation', None),
                        run_label=getattr(args, 'run_label', 'unspecified'), mode=mode, workload=workload)


async def run_headless(args: argparse.Namespace) -> dict:
    client = _make_client(args, "headless")
    params = await client.connect()
    print(f"connected: {params}")
    run_task = asyncio.create_task(client.run())
    driver = asyncio.create_task(_drive_inputs(client, args))
    duration = 10.0 if args.duration is None else args.duration
    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(asyncio.shield(run_task), timeout=duration)
    driver.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await driver
    summary = client.stats.summary()
    if args.screenshot and client.latest:
        from PIL import Image

        Image.fromarray(client.latest[1]).save(args.screenshot)
        print(f"saved last frame to {args.screenshot}")
    if args.record:
        save_trace(args.record, client.recorded_inputs)
    await client.close(reason="disconnected" if run_task.done() else "duration")
    run_task.cancel()
    return summary


def _emit(client: StreamClient, buttons: tuple[int, ...] | None,
          pressed=(), released=()) -> None:
    if buttons is not None:
        client.send_buttons_threadsafe(buttons, pressed=pressed, released=released)


def run_gui(args: argparse.Namespace) -> dict:
    try:
        import pygame
    except ImportError:
        raise SystemExit("pygame is required for the window client: pip install pygame (or use --headless)")

    client = _make_client(args, "gui")
    loop = asyncio.new_event_loop()
    ready = threading.Event()
    error: list[BaseException] = []

    def net_thread() -> None:
        asyncio.set_event_loop(loop)

        async def main() -> None:
            driver = None
            try:
                try:
                    await client.connect()
                except BaseException as exc:  # noqa: BLE001
                    error.append(exc)
                    ready.set()
                    return
                ready.set()
                if args.replay or args.random_inputs:
                    driver = asyncio.create_task(_drive_inputs(client, args))
                await client.run()
            finally:
                if driver is not None:
                    driver.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await driver

        loop.run_until_complete(main())

    thread = threading.Thread(target=net_thread, daemon=True)
    thread.start()
    if not ready.wait(timeout=20):
        raise SystemExit(f"timed out connecting to {args.host}:{args.port}")
    if error:
        exc = error[0]
        raise SystemExit(str(exc) or f"{type(exc).__name__}: connection failed")

    src_w, src_h = client.params["width"], client.params["height"]
    pygame.init()
    screen = None
    info = pygame.display.Info()
    desk_w = info.current_w if info.current_w and info.current_w > 1 else 1280
    desk_h = info.current_h if info.current_h and info.current_h > 1 else 800
    if args.windowed:
        # leave room for the menu bar / notch and the dock
        screen = pygame.display.set_mode((int(desk_w * 0.9), int(desk_h * 0.8)))
    else:
        screen = pygame.display.set_mode((desk_w, desk_h), pygame.FULLSCREEN)
    screen_w, screen_h = screen.get_size()
    btn_h = max(56, min(120, screen_h // 8))
    font = pygame.font.SysFont("segoeui", max(18, int(btn_h * 0.36)))
    small = pygame.font.SysFont("segoeui", max(16, int(btn_h * 0.22)))
    hint_font = pygame.font.SysFont("segoeui", max(13, int(btn_h * 0.2)))
    # Fixed monospace HUD font — independent of button chrome sizing.
    hud_font = pygame.font.SysFont("menlo,consolas,courier", 14)
    controls = with_wasd_aliases(client.controls)
    text_widths = [font.size(button.label)[0] for button in controls.buttons]
    layout = layout_window(
        controls.buttons, text_widths, src_w, src_h,
        max_w=screen_w, max_h=screen_h, btn_h=btn_h, status_h=small.get_height() + 10,
    )
    placed = layout.buttons
    pygame.display.set_caption(f"cloudpac — {client.params.get('game', args.host)}")
    clock = pygame.time.Clock()
    state = ControlState(controls)
    keys = key_index(controls)
    grabbed: int | None = None
    drawn_header = None
    frame_surf = None
    sample_inputs = not (args.replay or args.random_inputs)
    input_dt = 1.0 / max(1, float(client.params.get("input_fps", client.params.get("fps", 60))))
    next_input_sample = time.monotonic()
    profile_display = args.profile_display
    profile_last_report = time.monotonic()
    profile_samples = {name: [] for name in (
        "event_poll_ms", "frame_build_ms", "draw_ms", "flip_ms", "evaluation_ms", "tick_ms", "loop_ms",
    )} if profile_display else None
    deadline = None if args.duration is None else time.monotonic() + args.duration
    running = True
    end_reason = "disconnected"
    try:
        while running and client.closed is not None and not client.closed.is_set():
            # Poll once per display interval on an absolute schedule to avoid drift.
            delay = next_input_sample - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            next_input_sample += input_dt
            if next_input_sample < time.monotonic() - input_dt:
                next_input_sample = time.monotonic() + input_dt
            loop_started = time.perf_counter() if profile_display else 0.0
            if deadline is not None and time.monotonic() >= deadline:
                end_reason = "duration"
                break
            event_started = time.perf_counter() if profile_display else 0.0
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    running = False
                    end_reason = "user_quit"
                elif event.type == pygame.KEYDOWN and not getattr(event, "repeat", False):
                    # Backtick cycles HUD. F3 often stolen by macOS Mission Control.
                    if event.key in (pygame.K_BACKQUOTE, pygame.K_F3):
                        client.telemetry.cycle_mode()
                        continue
                    if client.telemetry.visible and pygame.K_1 <= event.key <= pygame.K_6:
                        client.telemetry.toggle_metric(event.key - pygame.K_1)
                        continue
                    button_id = keys.get(pygame.key.name(event.key))
                    if button_id is not None:
                        changed = state.key_down(button_id)
                        if changed is not None and not sample_inputs:
                            _emit(client, tuple(sorted(state.held)), *state.take_edges())
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    for button in placed:
                        if button.contains(*event.pos):
                            grabbed = button.id
                            changed = state.pointer_down(button.id)
                            if changed is not None and not sample_inputs:
                                _emit(client, tuple(sorted(state.held)), *state.take_edges())
                            break
                elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    if grabbed is not None:
                        changed = state.pointer_up(grabbed)
                        if changed is not None and not sample_inputs:
                            _emit(client, tuple(sorted(state.held)), *state.take_edges())
                        grabbed = None
                elif event.type == pygame.KEYUP:
                    button_id = keys.get(pygame.key.name(event.key))
                    if button_id is not None:
                        changed = state.key_up(button_id)
                        if changed is not None and not sample_inputs:
                            _emit(client, tuple(sorted(state.held)), *state.take_edges())

            if sample_inputs:
                _emit(client, tuple(sorted(state.held)), *state.take_edges())

            latest = client.latest
            if profile_display:
                profile_samples["event_poll_ms"].append((time.perf_counter() - event_started) * 1000.0)
            draw_started = time.perf_counter() if profile_display else 0.0
            screen.fill(_BG)
            pygame.draw.rect(
                screen, _BEZEL, (layout.bezel_x, layout.bezel_y, layout.bezel_w, layout.bezel_h), border_radius=8
            )
            pygame.draw.rect(screen, _SCREEN, (layout.view_x, layout.view_y, layout.view_w, layout.view_h))
            if latest and latest[0] is not drawn_header:
                frame_build_started = time.perf_counter() if profile_display else 0.0
                drawn_header = latest[0]
                rgb = np.ascontiguousarray(latest[1])
                raw = rgb.tobytes()
                surf = pygame.image.frombytes(raw, (rgb.shape[1], rgb.shape[0]), "RGB")
                # Integer nearest-neighbor upscale only (see ui._fit_frame).
                frame_surf = pygame.transform.scale(surf, (layout.view_w, layout.view_h))
                if profile_display:
                    profile_samples["frame_build_ms"].append(
                        (time.perf_counter() - frame_build_started) * 1000.0
                    )
            if frame_surf is not None:
                screen.blit(frame_surf, (layout.view_x, layout.view_y))
            else:
                msg = font.render("waiting for frames", True, _STATUS)
                screen.blit(msg, msg.get_rect(center=(layout.view_x + layout.view_w // 2, layout.view_y + layout.view_h // 2)))

            chrome_top = layout.bezel_y + layout.bezel_h
            pygame.draw.rect(screen, _CHROME, (0, chrome_top, layout.width, layout.height - chrome_top))
            pygame.draw.line(screen, _RULE, (0, chrome_top), (layout.width, chrome_top))
            for button in placed:
                active = button.id in state.held
                rect = pygame.Rect(button.x, button.y, button.w, button.h)
                radius = min(8, rect.w // 2, rect.h // 2)
                pygame.draw.rect(screen, _BUTTON_ON if active else _BUTTON, rect, border_radius=radius)
                hint = button.hint()
                label = font.render(button.label, True, _TEXT_ON if active else _TEXT)
                label_rect = label.get_rect(center=rect.center)
                if hint:
                    label_rect.centery -= 6
                screen.blit(label, label_rect)
                if hint:
                    hint_surf = hint_font.render(hint, True, _HINT_ON if active else _HINT)
                    screen.blit(hint_surf, hint_surf.get_rect(bottomright=(rect.right - 8, rect.bottom - 5)))
            display_fps = clock.get_fps()
            client.telemetry.maybe_sample(
                frames=client.stats.frames - client.stats.previews_received,
                nbytes=client.stats.bytes,
                latencies_ms=client.stats.latencies_ms,
                display_fps=display_fps,
            )
            # Keep chrome clean: metrics live only in the overlay. Hint when hidden.
            if not client.telemetry.visible:
                hint = small.render("` netgraph", True, _HINT)
                screen.blit(hint, (20, layout.height - small.get_height() - 14))
            draw_hud(
                pygame,
                screen,
                client.telemetry,
                view_rect=(layout.view_x, layout.view_y, layout.view_w, layout.view_h),
                font=hud_font,
            )
            if profile_display:
                profile_samples["draw_ms"].append((time.perf_counter() - draw_started) * 1000.0)
            flip_started = time.perf_counter() if profile_display else 0.0
            pygame.display.flip()
            if profile_display:
                profile_samples["flip_ms"].append((time.perf_counter() - flip_started) * 1000.0)
            # Timestamp the frame actually blitted, not a newer network frame.
            evaluation_started = time.perf_counter() if profile_display else 0.0
            if latest and frame_surf is not None and client.evaluation:
                client.evaluation.present(latest[0], latest[1])
            if profile_display and client.evaluation:
                profile_samples["evaluation_ms"].append(
                    (time.perf_counter() - evaluation_started) * 1000.0
                )
            tick_started = time.perf_counter() if profile_display else 0.0
            clock.tick()
            if profile_display:
                profile_samples["tick_ms"].append((time.perf_counter() - tick_started) * 1000.0)
                profile_samples["loop_ms"].append((time.perf_counter() - loop_started) * 1000.0)
                now = time.monotonic()
                if now - profile_last_report >= 5.0:
                    def percentiles(values):
                        if not values:
                            return "n=0"
                        values = sorted(values)
                        p50 = values[(len(values) - 1) // 2]
                        p95 = values[min(len(values) - 1, int((len(values) - 1) * 0.95))]
                        return f"n={len(values)} p50={p50:.2f} p95={p95:.2f} max={values[-1]:.2f}"

                    report = " ".join(
                        f"{name}({percentiles(values)})"
                        for name, values in profile_samples.items()
                    )
                    print(f"display-profile {report}", flush=True)
                    for values in profile_samples.values():
                        values.clear()
                    profile_last_report = now
    finally:
        if args.screenshot and screen is not None:
            from PIL import Image

            Image.fromarray(pygame.surfarray.array3d(screen).transpose(1, 0, 2)).save(args.screenshot)
        pygame.quit()
        # The network loop may already have stopped after a disconnect.
        if client.evaluation:
            client.evaluation.close(end_reason)
        fut = asyncio.run_coroutine_threadsafe(client.close(reason=end_reason), loop)
        with contextlib.suppress(Exception):
            fut.result(timeout=2)
    if args.record:
        save_trace(args.record, client.recorded_inputs)
    return client.stats.summary()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1", help="server address (IP or hostname)")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--display-fps", type=float, help="video rate, e.g. 30 or 20 for GBA (default full rate)")
    p.add_argument("--windowed", action="store_true",
                   help="use a normal window instead of fullscreen (avoids the MacBook notch)")
    p.add_argument("--scale", type=int, default=3, help="unused; the window fills the device")
    p.add_argument("--headless", action="store_true", help="no window; print stats (for testing)")
    p.add_argument("--duration", type=float, default=None, help="stop after this many seconds (headless default: 10)")
    p.add_argument("--replay", help="replay button ids from a trace file")
    p.add_argument("--random-inputs", action="store_true", help="press random buttons from the server catalog")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--record", help="write the buttons sent to this trace file")
    p.add_argument("--screenshot", help="save the last frame (headless) or the window (GUI) to this PNG")
    p.add_argument("--evaluation", help="write evaluation JSONL and a .summary.json sidecar (new path)")
    p.add_argument("--profile-display", action="store_true",
                   help="report GUI loop, draw, flip, and frame conversion timings every 5 seconds")
    p.add_argument("--run-label", default="unspecified", help="experiment/network profile label")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    try:
        summary = asyncio.run(run_headless(args)) if args.headless else run_gui(args)
    except ConnectionError as exc:
        raise SystemExit(str(exc))
    print("summary:", summary)


if __name__ == "__main__":
    main()
