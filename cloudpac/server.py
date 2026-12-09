"""Game server: hosts a FrameSource, runs it at a fixed tick rate, encodes each
frame and streams it to the connected client; applies the client's inputs.

Each client connection gets its own independent game session.

    python -m cloudpac.server --host 0.0.0.0 --port 5280 --source stub
    python -m cloudpac.server --source mgba --rom roms/pacman.gba --scheduler minimal
"""

from __future__ import annotations

import argparse
import os
import asyncio
import contextlib
import logging
import math
import json
import socket
import time
from collections import deque
from pathlib import Path
from typing import Callable

from . import DEFAULT_PORT
from .codec import CODEC_ID, StreamCodec, _KEYFRAME_INTERVAL, encode_pixel_exact
from .controls import normalize_held
from .netmon import NetworkMonitor
from .preview import encode_patch
from .protocol import (
    FLAG_PREVIEW_ALIAS,
    FLAG_PREVIEW_PATH,
    FLAG_PREVIEW_REBASE,
    FLAG_SPECULATIVE,
    MSG_BYE,
    MSG_FEEDBACK,
    MSG_HELLO,
    MSG_INPUT,
    MSG_INPUT_STATUS,
    MSG_INPUT_TICK,
    pack_message,
    PROTO_VERSION,
    FrameHeader,
    pack_frame,
    pack_hello,
    pack_preview_path,
    read_message,
    unpack_feedback,
    unpack_hello,
    unpack_input,
)
from .predictor import PREDICTORS, InputPredictor, PredictionStats, make_predictor
from .scheduler import FrameScheduler
from .sources import FrameSource, make_source
from .spectree import PredictionTree

log = logging.getLogger("cloudpac.server")

# If this many bytes are still queued to the client, skip sending the new frame
# rather than letting latency build up.
MAX_BACKLOG_BYTES = 256 * 1024


def display_stride(fps, requested):
    """Accept exact rates or their nominal equivalents (e.g. 30 for half GBA speed)."""
    if requested is None:
        return 1
    if type(requested) in (float, int) and 0 < requested <= round(fps):
        for rate in (round(fps), fps):
            ratio = rate / requested
            if math.isfinite(ratio) and math.isclose(ratio, round(ratio), abs_tol=1e-6):
                return round(ratio)
    raise ValueError(f"display FPS must equal {round(fps)}/k for a positive integer k")


class StreamServer:
    def __init__(
        self,
        source_factory: Callable[[], FrameSource],
        host: str = "0.0.0.0",
        port: int = DEFAULT_PORT,
        fps: int = 30,
        quality: int = 90,
        deadline_ms: int = 100,
        game_name: str = "pacman",
        scheduler: str = "adaptive",
        speculative_branches: int = 0,
        share_previews: bool = False,
        stream_budget_kbps: int = 0,
        preview_order: str = "probability",
        preview_compute_budget_fraction: float = 0.4,
        preview_deadline_margin_ms: float = 1.0,
        keyframe_interval: int = _KEYFRAME_INTERVAL,
        preview_tree_depth: int = 2,
        preview_tree_nodes: int | None = None,
        preview_delta: bool = False,
        predictor: str = "markov",
    ) -> None:
        self.source_factory = source_factory
        self.host, self.port = host, port
        self.fps, self.quality, self.deadline_ms = fps, quality, deadline_ms
        self.game_name = game_name
        if not 0 <= speculative_branches <= 255:
            raise ValueError("speculative_branches must be between 0 and 255")
        if stream_budget_kbps < 0:
            raise ValueError("stream budget must be nonnegative")
        if preview_order not in ("probability", "roundrobin"):
            raise ValueError("preview_order must be 'probability' or 'roundrobin'")
        if not 0.0 <= preview_compute_budget_fraction <= 1.0:
            raise ValueError("preview compute budget fraction must be between 0 and 1")
        if preview_deadline_margin_ms < 0:
            raise ValueError("preview deadline margin must be nonnegative")
        if keyframe_interval < 0:
            raise ValueError("keyframe_interval must be nonnegative")
        if preview_tree_depth < 1:
            raise ValueError("preview_tree_depth must be >= 1")
        if preview_tree_nodes is not None and preview_tree_nodes < 1:
            raise ValueError("preview_tree_nodes must be >= 1")
        if predictor not in PREDICTORS:
            raise ValueError(f"predictor must be one of {PREDICTORS}")
        self.stream_budget_kbps = stream_budget_kbps
        self.preview_compute_budget_fraction = float(preview_compute_budget_fraction)
        self.preview_deadline_margin_ms = float(preview_deadline_margin_ms)
        self.share_previews = share_previews
        self.speculative_branches = speculative_branches
        self.preview_order = preview_order
        self.keyframe_interval = int(keyframe_interval)
        self.preview_tree_depth = int(preview_tree_depth)
        self.preview_tree_nodes = preview_tree_nodes
        self.preview_delta = bool(preview_delta)
        self.predictor_kind = predictor
        self.scheduler_mode = scheduler
        self._server: asyncio.base_events.Server | None = None

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle, self.host, self.port)
        self.port = self._server.sockets[0].getsockname()[1]
        log.info(
            "listening on %s:%d (game=%s, %.2f fps, scheduler=%s)",
            self.host,
            self.port,
            self.game_name,
            self.fps,
            self.scheduler_mode,
        )

    async def serve_forever(self) -> None:
        assert self._server is not None
        async with self._server:
            await self._server.serve_forever()

    async def stop(self) -> None:
        if self._server:
            self._server.close()
            await self._server.wait_closed()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        peer = writer.get_extra_info("peername")
        sock = writer.get_extra_info("socket")
        if sock is not None:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        source = None
        try:
            msg_type, payload = await asyncio.wait_for(read_message(reader), timeout=10)
            hello = unpack_hello(payload) if msg_type == MSG_HELLO else {}
            if hello.get("proto") != PROTO_VERSION:
                log.warning("bad handshake from %s", peer)
                return
            source = self.source_factory()
            fps = getattr(source, "native_fps", self.fps)
            try:
                stride = display_stride(fps, hello.get("display_fps"))
            except ValueError as exc:
                writer.write(pack_hello(error=str(exc)))
                await writer.drain()
                return
            catalog = source.controls()
            branches = []
            if hello.get("preview_v1") is True and self.speculative_branches:
                # Prefer the four cardinal moves (Pac-Man's useful controls),
                # then other buttons, and always place neutral last. With a
                # cap of five this keeps all four directions plus release.
                directions = {'up', 'down', 'left', 'right'}
                preferred = [b for b in catalog.buttons if b.label.casefold() in directions]
                remaining = [b for b in catalog.buttons if b not in preferred]
                choices = ([(b.id,) for b in preferred] + [()]
                           + [(b.id,) for b in remaining])
                branches = choices[:self.speculative_branches]
            path_depth = min(self.preview_tree_depth, 255) if (
                branches and hello.get("preview_path_v1") is True
            ) else 1
            share = self.share_previews and hello.get("preview_alias_v1") is True
            # Block patches are self-describing; negotiate so old clients never see them.
            delta = bool(branches) and self.preview_delta and hello.get("preview_delta_v1") is True
            rebase = path_depth > 1 and hello.get("preview_rebase_v1") is True
            writer.write(
                pack_hello(
                    game=self.game_name, width=source.width, height=source.height,
                    fps=fps, input_fps=fps / stride, display_fps=fps / stride, frame_stride=stride,
                    codec=CODEC_ID, controls=catalog.to_json(),
                    preview_buttons=branches, preview_alias_v1=share,
                    preview_rebase_v1=rebase, preview_delta_v1=delta,
                    predictor=self.predictor_kind,
                    preview_path_depth=path_depth, stream_budget_kbps=self.stream_budget_kbps,
                    input_status=True, input_tick=True, timed_input_v1=True,
                    scheduler=self.scheduler_mode, quality=self.quality,
                    rom_sha256=getattr(getattr(source, '_game', None), '_rom_hash', None),
                    worker_sha256=getattr(getattr(source, '_game', None), '_worker_hash', None),
                )  # fmt: skip
            )
            log.info("client connected: %s (%s, %d buttons)", peer, catalog.mode, len(catalog.buttons))
            await self._session(reader, writer, source, stride=stride, branches=branches, share=share,
                                path_depth=path_depth, rebase=rebase, delta=delta,
                                evaluation=bool(hello.get('evaluation')))
        except (asyncio.IncompleteReadError, ConnectionError, asyncio.TimeoutError):
            pass
        finally:
            log.info("client disconnected: %s", peer)
            if source is not None:
                source.close()
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    async def _session(self, reader, writer, source: FrameSource, *, stride=1, branches=(), share=False,
                       path_depth=1, rebase=False, delta=False, evaluation=False) -> None:
        catalog = source.controls()
        valid = {button.id for button in catalog.buttons}
        def input_status(seq, status, tick):
            if not evaluation and status == "applied":
                return
            writer.write(pack_message(MSG_INPUT_STATUS, json.dumps(
                {"seq": seq, "status": status, "tick": tick}).encode()))
        netmon = NetworkMonitor(MAX_BACKLOG_BYTES)
        scheduler = FrameScheduler(
            base_quality=self.quality,
            base_deadline_ms=self.deadline_ms,
            max_branches=len(branches),
            max_depth=path_depth,
            enabled=self.scheduler_mode in ("adaptive", "minimal"),
        )

        pending_inputs: dict[int, tuple] = {}
        last_received_seq = 0

        async def read_loop() -> None:
            nonlocal last_received_seq
            while True:
                msg_type, payload = await read_message(reader)
                if msg_type == MSG_INPUT:
                    seq, _client_ts, ids, pressed, released, target = unpack_input(
                        payload, with_edges=True, with_target=True)
                    if seq <= last_received_seq:
                        continue
                    last_received_seq = seq

                    next_boundary = (source.tick // stride + 1) * stride
                    if target is not None and (target % stride or target > next_boundary + 32 * stride):
                        input_status(seq, "rejected_target", source.tick)
                        continue
                    actual_target = max(next_boundary, target if target is not None else next_boundary)
                    previous = pending_inputs.get(actual_target)
                    if previous:
                        input_status(previous[0], "superseded", source.tick)
                        pressed = tuple(set(previous[2]) | set(pressed))
                        released = tuple(set(previous[3]) | set(released))
                    pending_inputs[actual_target] = seq, ids, pressed, released
                    if target is not None and actual_target != target:
                        input_status(seq, "retimed", actual_target)
                elif msg_type == MSG_FEEDBACK:
                    fb = unpack_feedback(payload)
                    s = netmon.on_feedback(fb).summary()
                    log.info(
                        "netmon rtt_ms=%s bw_down_kbps=%s bw_up_kbps=%s loss_pct=%s queue=%.0f%%",
                        s["rtt_ms"],
                        s["bw_down_kbps"],
                        s["bw_up_kbps"],
                        s["loss_pct"],
                        100.0 * netmon.queue_occupancy,
                    )
                elif msg_type == MSG_BYE:
                    return

        reader_task = asyncio.create_task(read_loop())
        video = StreamCodec(keyframe_interval=self.keyframe_interval)
        predictor = (make_predictor(self.predictor_kind, catalog, legal=source.legal_buttons)
                     if branches else None)
        prediction = PredictionStats()
        previous_held = frozenset()
        tree = (
            PredictionTree(
                branches=branches,
                stride=stride,
                max_depth=path_depth,
                max_nodes=self.preview_tree_nodes or sum(len(branches) ** d for d in range(path_depth + 1)),
            )
            if branches and self.preview_compute_budget_fraction > 0 else None
        )
        preview_source = None
        preview_task = None
        dt = 1.0 / getattr(source, "native_fps", self.fps)
        display_dt = stride * dt
        next_t = time.monotonic()
        last_report = time.monotonic()
        # Per-interval authoritative and speculative work instrumentation.
        emu_ms: list[float] = []
        render_ms: list[float] = []
        encode_ms: list[float] = []
        base_work_ms: list[float] = []
        tick_work_ms: list[float] = []
        preview_work_ms: list[float] = []
        preview_branch_ms: list[float] = []
        preview_attempted: list[int] = []
        preview_sent: list[int] = []
        preview_bytes: list[int] = []
        preview_stops: dict[str, int] = {}
        tree_hits = 0
        tree_misses = 0
        frame_bytes: list[int] = []
        tick_overruns = 0
        last_bytes: int | None = None
        last_wire_tick = None
        held_buttons = frozenset()
        applied_seq = 0

        def _preview_byte_budget(confirmed_len: int) -> int | None:
            # Confirmed frames always win. Admit previews from stream budget only;
            # measured link headroom is often ~0 right after a large confirmed frame.
            if not self.stream_budget_kbps:
                return None
            return max(0, int(self.stream_budget_kbps * 125 * display_dt) - confirmed_len)

        async def build_previews(working, root, order, base, quality, remaining, cutoff, active_depth):
            nonlocal tree
            working.max_depth = active_depth
            try:
                result = await asyncio.to_thread(
                    working.expand, preview_source, order=order,
                    budget_ms=display_dt * 1000 * self.preview_compute_budget_fraction,
                    cutoff=cutoff,
                )
            except Exception:
                log.exception("speculative expansion failed")
                return

            preview_work_ms.append(result["work_ms"])
            preview_branch_ms.extend(result["branch_ms"])
            preview_attempted.append(result["attempted"])
            if tree.root is not root or reader_task.done():
                stop = "stale_root"
            else:
                tree = working
                working_root = working.root
                if base is not None:
                    sent, stop = await self._send_tree_previews(
                        working, writer, netmon, base, quality, cutoff,
                        share=share, remaining=remaining, order=order, path_depth=active_depth,
                        delta=delta, sizes=preview_bytes,
                        active=lambda: tree is working and tree.root is working_root and not reader_task.done(),
                    )
                    preview_sent.append(sent)
                    if stop == "all_branches":
                        stop = result["stop_reason"]
                else:
                    stop = result["stop_reason"]
            preview_stops[stop] = preview_stops.get(stop, 0) + 1

        def prepare_preview_source():
            fork = source.fork_for_speculation() or self.source_factory()
            if fork is source:
                raise ValueError("speculation requires an independent frame source")
            try:
                ensure_pool = getattr(fork, "_ensure_pool", None)
                if ensure_pool is not None:
                    ensure_pool()
                return fork
            except BaseException:
                fork.close()
                raise

        try:
            if tree is not None:
                preview_source = await asyncio.to_thread(prepare_preview_source)
                next_t = time.monotonic()
            while not reader_task.done():
                tick_started = time.monotonic()
                base_started = time.perf_counter()
                display_tick = (source.tick + 1) % stride == 0
                # Only the transition into a displayed frame consumes pending input.
                pressed_edges = released_edges = frozenset()
                sample_seq = applied_seq
                if display_tick:
                    scheduled = pending_inputs.pop(source.tick + 1, None)
                    if scheduled:
                        seq, ids, pressed, released = scheduled
                        if seq > applied_seq:
                            sample_seq = seq
                            held_buttons = normalize_held(catalog.mode, valid, ids)
                            pressed_edges = frozenset(valid.intersection(pressed))
                            released_edges = frozenset(valid.intersection(released))
                        else:
                            input_status(seq, "superseded", source.tick)
                reused_sample = sample_seq == applied_seq
                if catalog.mode == "select_one":
                    step_buttons = held_buttons or normalize_held(catalog.mode, valid, pressed_edges)
                else:
                    step_buttons = held_buttons | pressed_edges
                t_emu = time.perf_counter()
                tree_hit = False
                promoted_branch = 0
                if tree is not None and display_tick:
                    keep_sent = rebase and last_wire_tick == source.tick + 1 - stride
                    rgb, tree_hit = tree.advance(source, step_buttons, keep_sent=keep_sent)
                    if tree_hit and stride > 1 and held_buttons != step_buttons:
                        # The boundary can consume a tap that is no longer held.
                        # Its descendants assumed the tap would stay held.
                        tree.reset(source.snapshot(), rgb, source.tick)
                    elif tree_hit and keep_sent:
                        promoted_branch = branches.index(tuple(sorted(step_buttons))) + 1
                    tree.root_held = held_buttons
                    tree_hits += int(tree_hit)
                    tree_misses += int(not tree_hit)
                else:
                    source.step(step_buttons)
                    rgb = None
                emu_ms.append((time.perf_counter() - t_emu) * 1000.0)
                if display_tick and predictor is not None:
                    # Where did the predictor put the input that actually arrived?
                    actual = tuple(sorted(held_buttons))
                    order = [index for index, _p in predictor.rank(branches)]
                    prediction.record(order.index(branches.index(actual)) if actual in branches else None,
                                      changed=held_buttons != previous_held)
                    previous_held = held_buttons
                    predictor.observe(held_buttons)
                if sample_seq > applied_seq:
                    applied_seq = sample_seq
                    input_status(applied_seq, "applied", source.tick)
                if evaluation:
                    writer.write(pack_message(MSG_INPUT_TICK, json.dumps({
                        "tick": source.tick,
                        "seq": sample_seq,
                        "held": sorted(held_buttons),
                        "pressed": sorted(pressed_edges),
                        "released": sorted(released_edges),
                        "step_buttons": sorted(step_buttons),
                        "reused": reused_sample,
                        "tree_hit": tree_hit,
                    }).encode()))
                queued = writer.transport.get_write_buffer_size()
                netmon.note_queue(queued)
                decision = scheduler.decide(netmon, last_bytes=last_bytes) if display_tick else None
                header = None
                remaining = None
                if decision is None:
                    # The input and simulation tick still count. Leave the codec reference alone.
                    base_work_ms.append((time.perf_counter() - base_started) * 1000.0)
                elif not decision.send:
                    netmon.note_frame_dropped()
                    base_work_ms.append((time.perf_counter() - base_started) * 1000.0)
                else:
                    t_render = time.perf_counter()
                    if rgb is None:
                        rgb = source.render()
                        render_ms.append((time.perf_counter() - t_render) * 1000.0)
                    else:
                        # Promote/advance already produced pixels.
                        render_ms.append((time.perf_counter() - t_render) * 1000.0)
                    if tree is not None and tree.root is None:
                        tree.reset(source.snapshot(), rgb, source.tick)
                    t_enc = time.perf_counter()
                    use_palette = os.environ.get("INTRA_PALETTE") not in (None, "", "0")
                    image = (encode_pixel_exact(rgb)
                             if (getattr(source, "_pixel_exact_video", False) and not use_palette)
                             else video.encode(rgb, decision.quality))
                    encode_ms.append((time.perf_counter() - t_enc) * 1000.0)
                    frame_bytes.append(len(image))
                    last_bytes = len(image)
                    header = FrameHeader(
                        tick=source.tick,
                        base_tick=source.tick,
                        input_seq=applied_seq,
                        server_ts=time.time(),
                        deadline_ms=decision.deadline_ms,
                        flags=FLAG_PREVIEW_REBASE if promoted_branch else 0,
                        branch_id=promoted_branch,
                    )
                    frame = pack_frame(header, image)
                    writer.write(frame)
                    last_wire_tick = source.tick
                    netmon.note_frame_sent(len(frame))
                    base_work_ms.append((time.perf_counter() - base_started) * 1000.0)
                    remaining = _preview_byte_budget(len(frame))
                if display_tick and tree is not None and (preview_task is None or preview_task.done()):
                    active_branches = decision.speculative_branches if decision is not None else len(branches)
                    active_depth = decision.preview_depth if decision is not None else path_depth
                    cutoff = next_t + display_dt - self.preview_deadline_margin_ms / 1000
                    if active_branches > 0 and active_depth > 0 and time.monotonic() < cutoff:
                        order = self._preview_order(branches, source.tick // stride, predictor)[:active_branches]
                        preview_task = asyncio.create_task(build_previews(
                            tree.fork(), tree.root, order, header,
                            decision.quality if header is not None else self.quality, remaining, cutoff, active_depth,
                        ))
                next_t += dt
                now = time.monotonic()
                tick_work_ms.append((now - tick_started) * 1000.0)
                if now > next_t:
                    tick_overruns += 1
                # If we fell far behind, skip catch-up bursts (they feel like
                # stutter). Drop to a fresh cadence instead of sending a wad.
                if next_t < now - 2 * dt:
                    next_t = now
                await asyncio.sleep(max(0.0, next_t - time.monotonic()))
                now = time.monotonic()
                if now - last_report > 5:
                    s = netmon.sample().summary()
                    sch = scheduler.summary()
                    tree_summary = tree.summary() if tree is not None else {}
                    log.info(
                        "sent=%d skipped=%d tick=%d rtt_ms=%s loss_pct=%s queue=%.0f%% "
                        "scheduler=%s step_ms_p50=%s render_ms_p50=%s encode_ms_p50=%s "
                        "base_work_ms_p50=%s tick_work_ms_p50=%s preview_ms_p50=%s "
                        "preview_branch_ms_p50=%s preview_attempted=%d preview_sent=%d "
                        "tree_hits=%d tree_misses=%d tree_nodes=%s tree_depth1=%s "
                        "tick_overruns=%d preview_stops=%s bytes_p50=%s "
                        "preview_delta=%s preview_bytes_mean=%s preview_bytes_total=%d "
                        "predictor=%s predictor_top1=%s predictor_changes_top1=%s tree_hit_rate=%s",
                        netmon.frames_sent_total,
                        sch["skipped"],
                        source.tick,
                        s["rtt_ms"],
                        s["loss_pct"],
                        100.0 * netmon.queue_occupancy,
                        self.scheduler_mode,
                        _p50(emu_ms),
                        _p50(render_ms),
                        _p50(encode_ms),
                        _p50(base_work_ms),
                        _p50(tick_work_ms),
                        _p50(preview_work_ms),
                        _p50(preview_branch_ms),
                        sum(preview_attempted),
                        sum(preview_sent),
                        tree_hits,
                        tree_misses,
                        tree_summary.get("nodes"),
                        tree_summary.get("depth1"),
                        tick_overruns,
                        preview_stops,
                        _p50(frame_bytes),
                        delta,
                        round(sum(preview_bytes) / len(preview_bytes)) if preview_bytes else None,
                        sum(preview_bytes),
                        self.predictor_kind,
                        prediction.summary()["top1_rate"],
                        prediction.summary()["changes_top1_rate"],
                        round(tree_hits / (tree_hits + tree_misses), 3) if tree_hits + tree_misses else None,
                    )
                    tree_hits = 0
                    tree_misses = 0
                    emu_ms.clear()
                    render_ms.clear()
                    encode_ms.clear()
                    base_work_ms.clear()
                    tick_work_ms.clear()
                    preview_work_ms.clear()
                    preview_branch_ms.clear()
                    preview_attempted.clear()
                    preview_sent.clear()
                    preview_bytes.clear()
                    preview_stops.clear()
                    tick_overruns = 0
                    frame_bytes.clear()
                    last_report = now
        finally:
            reader_task.cancel()
            try:
                if preview_task is not None:
                    await preview_task
            finally:
                if preview_source is not None:
                    await asyncio.to_thread(preview_source.close)
                video.close()
                if predictor is not None:
                    log.info("predictor=%s %s", self.predictor_kind, prediction.summary())
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await reader_task

    def _preview_order(self, branches, tick: int, predictor: InputPredictor | None) -> list[int]:
        """Catalog indices to try this tick. branch_id stays 1-based into HELLO order."""
        n = len(branches)
        if n == 0:
            return []
        if self.preview_order == "roundrobin" or predictor is None:
            return [(tick + offset) % n for offset in range(n)]
        return [index for index, _prob in predictor.rank(branches)]

    @staticmethod
    async def _send_tree_previews(
        tree, writer, netmon, base, quality, cutoff, *, share=False, remaining=None,
        order=None, path_depth=1, active=lambda: True, delta=False, sizes=None,
    ):
        """Send available patches breadth-first and stop when the base changes."""
        stop = "all_branches"
        sent = 0
        header_size = len(pack_frame(base, b""))
        if remaining is not None and remaining < header_size:
            return 0, "byte_budget"

        sent_pixels: dict[bytes, int] = {}
        indices = order if order is not None else range(len(tree.branches))

        def candidates():
            frontier = deque([(tree.root, ())])
            while frontier:
                parent, path = frontier.popleft()
                for index in indices:
                    child = parent.children.get(tree.branches[index])
                    if child is None:
                        continue
                    child_path = (*path, index + 1)
                    yield parent, child, child_path
                    if child.preview_sent and len(child_path) < path_depth:
                        frontier.append((child, child_path))

        for parent, child, path in candidates():
            if not active():
                return sent, "stale_root"
            if child.preview_sent:
                continue
            if writer.transport.get_write_buffer_size():
                stop = "write_queue"
                break
            if time.monotonic() >= cutoff:
                stop = "tick_deadline_margin"
                break
            flags = FLAG_SPECULATIVE
            branch_id = path[0]
            key = child.rgb.tobytes() if share and len(path) == 1 else None
            alias = sent_pixels.get(key) if key is not None else None
            if alias is not None:
                image = bytes([alias])
                flags |= FLAG_PREVIEW_ALIAS
            else:
                image = (encode_patch(parent.rgb, child.rgb, quality, blocks=True) if delta
                         else encode_patch(parent.rgb, child.rgb, quality))
            if len(path) > 1:
                flags |= FLAG_PREVIEW_PATH
                image = pack_preview_path(path, image)
            if time.monotonic() >= cutoff:
                stop = "tick_deadline_margin"
                break
            header = FrameHeader(
                child.tick, base.tick, base.input_seq, base.server_ts,
                base.deadline_ms, flags, branch_id,
            )
            frame = pack_frame(header, image)
            if remaining is not None:
                if len(frame) > remaining:
                    stop = "byte_budget"
                    continue
                remaining -= len(frame)
            writer.write(frame)
            if sizes is not None:
                sizes.append(len(frame))
            child.preview_sent = True
            sent += 1
            if share and alias is None and image and key is not None:
                sent_pixels[key] = branch_id
            netmon.note_frame_sent(len(frame))
            if remaining is not None and remaining < header_size:
                stop = "byte_budget"
                break
            await asyncio.sleep(0)

        return sent, stop


def _p50(values: list[float] | list[int]) -> float | int | None:
    if not values:
        return None
    mid = sorted(values)[len(values) // 2]
    return round(mid, 2) if isinstance(mid, float) else mid


def _game_name(source: str, rom: str | None) -> str:
    if source == "mgba" and rom:
        return f"mgba/{Path(rom).stem}"
    return f"pacman/{source}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="0.0.0.0", help="interface to bind (default: all)")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--source", default="stub", choices=["stub", "mame", "mgba"], help="frame source")
    p.add_argument("--rom", help="GBA ROM path for --source mgba (any .gba works)")
    p.add_argument("--rom-dir", default="roms", help="directory with user-supplied ROMs (emulator sources)")
    p.add_argument("--speculative-branches", type=int, choices=range(256), metavar="0..255", default=0,
                   help="maximum next-display input alternatives per confirmed frame (default 0)")
    p.add_argument("--share-previews", action="store_true", help="reuse identical nonempty sibling patches")
    p.add_argument("--preview-delta", action="store_true",
                   help="send previews as only the 8x8 blocks that differ from the parent frame")
    p.add_argument("--predictor", choices=PREDICTORS, default="markov",
                   help="next-input model that orders speculative branches (default markov)")
    p.add_argument("--stream-budget-kbps", type=int, default=0,
                   help="per-tick stream budget for admitting previews; confirmed frames always go first")
    p.add_argument(
        "--preview-order",
        choices=["probability", "roundrobin"],
        default="probability",
        help="how to spend the preview budget: sticky-Markov rank (default) or round-robin",
    )
    p.add_argument("--preview-compute-budget-fraction", type=float, default=0.25,
                   help="max fraction of a display interval for tree growth (default 0.25)")
    p.add_argument("--preview-tree-depth", type=int, default=2,
                   help="max speculative input depth to precompute (default 2)")
    p.add_argument("--preview-tree-nodes", type=int,
                   help="optional node cap within the configured depth and compute budget")
    p.add_argument("--tree-workers", type=int, default=4,
                   help="parallel mGBA worker processes for speculative tree expansion (default 4)")
    p.add_argument("--preview-deadline-margin-ms", type=float, default=1.0,
                   help="time reserved before the next display frame (default 1 ms)")
    p.add_argument("--fps", type=int, default=30, help="stub tick rate (mGBA always uses native timing)")
    p.add_argument("--quality", type=int, default=90, help="base intra quality 1-95 (scheduler may lower it)")
    p.add_argument(
        "--keyframe-interval",
        type=int,
        default=_KEYFRAME_INTERVAL,
        help="I-frame every N stream frames (1=intra-only, 0=inter after first; default %(default)s)",
    )
    p.add_argument("--deadline-ms", type=int, default=100, help="base display deadline; scheduler may raise it from RTT")
    p.add_argument(
        "--scheduler",
        choices=["off", "adaptive", "minimal"],
        default="adaptive",
        help="frame scheduler: off=fixed quality/deadline+queue drop; adaptive (alias: minimal)=netmon-aware quality/deadline/skip + dynamic speculation depth/branches",
    )
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    if args.tree_workers < 1:
        p.error("--tree-workers must be at least 1")
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(name)s %(message)s")

    def _source():
        return make_source(
            args.source,
            rom_dir=args.rom_dir,
            rom=args.rom,
            tree_workers=args.tree_workers,
        )

    try:
        probe = _source()
        simulation_fps = getattr(probe, "native_fps", args.fps)
        probe.close()
    except (NotImplementedError, ValueError, OSError) as exc:
        raise SystemExit(str(exc))

    server = StreamServer(
        _source,
        host=args.host,
        port=args.port,
        fps=simulation_fps,
        quality=args.quality,
        deadline_ms=args.deadline_ms,
        game_name=_game_name(args.source, args.rom),
        scheduler=args.scheduler,
        speculative_branches=args.speculative_branches,
        share_previews=args.share_previews,
        stream_budget_kbps=args.stream_budget_kbps,
        preview_order=args.preview_order,
        preview_compute_budget_fraction=args.preview_compute_budget_fraction,
        preview_deadline_margin_ms=args.preview_deadline_margin_ms,
        keyframe_interval=args.keyframe_interval,
        preview_tree_depth=args.preview_tree_depth,
        preview_tree_nodes=args.preview_tree_nodes,
        preview_delta=args.preview_delta,
        predictor=args.predictor,
    )

    async def run() -> None:
        await server.start()
        # Local launcher reads this line. It is not part of the wire protocol.
        print(f"CLOUDPAC_READY port={server.port}", flush=True)
        await server.serve_forever()

    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(run())


if __name__ == "__main__":
    main()
