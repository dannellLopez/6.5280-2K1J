"""Game server: hosts a FrameSource, runs it at a fixed tick rate, encodes each
frame and streams it to the connected client; applies the client's inputs.

Each client connection gets its own independent game session.

    python -m cloudpac.server --host 0.0.0.0 --port 5280 --source stub
    python -m cloudpac.server --source mgba --rom roms/pacman.gba --scheduler minimal
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import math
import json
import socket
import time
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
from .predictor import InputPredictor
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
        scheduler: str = "minimal",
        speculative_branches: int = 0,
        share_previews: bool = False,
        stream_budget_kbps: int = 0,
        preview_order: str = "probability",
        preview_compute_budget_fraction: float = 0.4,
        preview_deadline_margin_ms: float = 1.0,
        preview_network_headroom_fraction: float = 0.9,
        keyframe_interval: int = _KEYFRAME_INTERVAL,
        preview_tree_depth: int = 2,
        preview_tree_nodes: int = 32,
        tree_workers: int = 4,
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
        if not 0.0 <= preview_network_headroom_fraction <= 1.0:
            raise ValueError("preview network headroom fraction must be between 0 and 1")
        if keyframe_interval < 0:
            raise ValueError("keyframe_interval must be nonnegative")
        if preview_tree_depth < 1:
            raise ValueError("preview_tree_depth must be >= 1")
        if preview_tree_nodes < 1:
            raise ValueError("preview_tree_nodes must be >= 1")
        if tree_workers < 1:
            raise ValueError("tree_workers must be >= 1")
        self.stream_budget_kbps = stream_budget_kbps
        self.preview_compute_budget_fraction = float(preview_compute_budget_fraction)
        self.preview_deadline_margin_ms = float(preview_deadline_margin_ms)
        self.preview_network_headroom_fraction = float(preview_network_headroom_fraction)
        self.share_previews = share_previews
        self.speculative_branches = speculative_branches
        self.preview_order = preview_order
        self.keyframe_interval = int(keyframe_interval)
        self.preview_tree_depth = int(preview_tree_depth)
        self.preview_tree_nodes = int(preview_tree_nodes)
        self.tree_workers = int(tree_workers)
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
            writer.write(
                pack_hello(
                    game=self.game_name, width=source.width, height=source.height,
                    fps=fps, input_fps=fps / stride, display_fps=fps / stride, frame_stride=stride,
                    codec=CODEC_ID, controls=catalog.to_json(),
                    preview_buttons=branches, preview_alias_v1=share,
                    preview_path_depth=path_depth, stream_budget_kbps=self.stream_budget_kbps,
                    input_status=True, input_tick=True,
                    scheduler=self.scheduler_mode, quality=self.quality,
                    rom_sha256=getattr(getattr(source, '_game', None), '_rom_hash', None),
                    worker_sha256=getattr(getattr(source, '_game', None), '_worker_hash', None),
                )  # fmt: skip
            )
            log.info("client connected: %s (%s, %d buttons)", peer, catalog.mode, len(catalog.buttons))
            await self._session(reader, writer, source, stride=stride, branches=branches, share=share, path_depth=path_depth, evaluation=bool(hello.get('evaluation')))
        except (asyncio.IncompleteReadError, ConnectionError, asyncio.TimeoutError):
            pass
        finally:
            log.info("client disconnected: %s", peer)
            if source is not None:
                source.close()
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    async def _session(self, reader, writer, source: FrameSource, *, stride=1, branches=(), share=False, path_depth=1, evaluation=False) -> None:
        catalog = source.controls()
        valid = {button.id for button in catalog.buttons}
        state = {
            "held": frozenset(), "pressed_edges": set(), "released_edges": set(),
            "seq": 0, "bye": False, "applied_seq": 0,
        }

        def input_status(seq, status, tick):
            if not evaluation:
                return
            writer.write(pack_message(MSG_INPUT_STATUS, json.dumps(
                {"seq": seq, "status": status, "tick": tick}).encode()))
        netmon = NetworkMonitor(MAX_BACKLOG_BYTES)
        scheduler = FrameScheduler(
            base_quality=self.quality,
            base_deadline_ms=self.deadline_ms,
            enabled=self.scheduler_mode == "minimal",
        )

        async def read_loop() -> None:
            while True:
                msg_type, payload = await read_message(reader)
                if msg_type == MSG_INPUT:
                    seq, _client_ts, ids, pressed, released = unpack_input(payload, with_edges=True)
                    if seq > state["seq"]:
                        if state["seq"] > state["applied_seq"]:
                            input_status(state["seq"], "superseded", source.tick)
                        state["seq"] = seq
                        state["held"] = normalize_held(catalog.mode, valid, ids)
                        state["pressed_edges"].update(int(b) for b in pressed if int(b) in valid)
                        state["released_edges"].update(int(b) for b in released if int(b) in valid)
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
                    state["bye"] = True
                    return

        reader_task = asyncio.create_task(read_loop())
        video = StreamCodec(keyframe_interval=self.keyframe_interval)
        predictor = InputPredictor() if branches else None
        tree = (
            PredictionTree(
                branches=branches,
                stride=stride,
                max_depth=self.preview_tree_depth,
                max_nodes=self.preview_tree_nodes,
            )
            if branches else None
        )
        # Pre-spawn speculative workers so the first expand wave is not a
        # multi-hundred-ms process launch that poisons scheduling.
        ensure_pool = getattr(source, "_ensure_pool", None)
        if branches and callable(ensure_pool):
            try:
                ensure_pool()
            except Exception:
                log.exception("tree worker pool warm-up failed")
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
        preview_stops: dict[str, int] = {}
        tree_hits = 0
        tree_misses = 0
        frame_bytes: list[int] = []
        tick_overruns = 0
        last_bytes: int | None = None
        held_buttons = frozenset()
        # EMA of one expand-wave wall time. Gate new waves so a parallel batch
        # cannot start unless it still fits before the next authoritative tick.
        expand_wave_ms_ema = 12.0
        header_size_est = 64
        spare_ms_samples: list[float] = []

        def _preview_byte_budget(confirmed_len: int) -> int | None:
            # Confirmed frames always win. Admit previews from stream budget only;
            # measured link headroom is often ~0 right after a large confirmed frame.
            if not self.stream_budget_kbps:
                return None
            return max(0, int(self.stream_budget_kbps * 125 * display_dt) - confirmed_len)

        def _note_expand_wave(work_ms: float) -> None:
            nonlocal expand_wave_ms_ema
            if work_ms <= 0:
                return
            # Ignore pool-spawn outliers so one cold wave cannot permanently
            # exceed the tick and freeze further expansion.
            capped = min(work_ms, display_dt * 1000.0 * 0.45)
            expand_wave_ms_ema = 0.7 * expand_wave_ms_ema + 0.3 * capped

        def _depth1_missing() -> int:
            if tree is None or tree.root is None:
                return 0
            return max(0, len(branches) - len(tree.root.children))

        try:
            while not reader_task.done():
                tick_started = time.monotonic()
                base_started = time.perf_counter()
                display_tick = (source.tick + 1) % stride == 0
                # Only the transition into a displayed frame consumes pending input.
                pressed_edges = released_edges = frozenset()
                if display_tick:
                    held_buttons = state["held"]
                    pressed_edges = frozenset(state["pressed_edges"])
                    released_edges = frozenset(state["released_edges"])
                    state["pressed_edges"].clear()
                    state["released_edges"].clear()
                sample_seq = state["seq"] if display_tick else state["applied_seq"]
                reused_sample = sample_seq == state["applied_seq"]
                if catalog.mode == "select_one":
                    step_buttons = held_buttons or normalize_held(catalog.mode, valid, pressed_edges)
                else:
                    step_buttons = held_buttons | pressed_edges
                t_emu = time.perf_counter()
                tree_hit = False
                if tree is not None and display_tick:
                    rgb, tree_hit = tree.advance(source, step_buttons)
                    if tree_hit and stride > 1 and held_buttons != step_buttons:
                        # The boundary can consume a tap that is no longer held.
                        # Its descendants assumed the tap would stay held.
                        tree.reset(source.snapshot(), rgb, source.tick)
                    tree.root_held = held_buttons
                    tree_hits += int(tree_hit)
                    tree_misses += int(not tree_hit)
                else:
                    source.step(step_buttons)
                    rgb = None
                emu_ms.append((time.perf_counter() - t_emu) * 1000.0)
                if display_tick and predictor is not None:
                    predictor.observe(held_buttons)
                if display_tick and sample_seq > state["applied_seq"]:
                    state["applied_seq"] = state["seq"]
                    input_status(state["seq"], "applied", source.tick)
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
                preview_result = {
                    "work_ms": 0.0, "branch_ms": [], "attempted": 0,
                    "sent": 0, "stop_reason": "no_branches" if not branches else "not_scheduled",
                    "expanded": 0,
                }
                scheduled_next_tick = next_t + dt
                # Cutoff is a small fixed margin before the next tick. Whether we
                # *start* a wave also requires room for the EMA wave cost so a
                # parallel expand cannot begin unless it still fits.
                margin_ms = max(1.0, self.preview_deadline_margin_ms)
                wave_est_ms = min(max(8.0, expand_wave_ms_ema), display_dt * 1000.0 * 0.45)
                preview_cutoff = scheduled_next_tick - margin_ms / 1000.0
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
                    image = (encode_pixel_exact(rgb) if getattr(source, "_pixel_exact_video", False)
                             else video.encode(rgb, decision.quality))
                    encode_ms.append((time.perf_counter() - t_enc) * 1000.0)
                    frame_bytes.append(len(image))
                    last_bytes = len(image)
                    header = FrameHeader(
                        tick=source.tick,
                        base_tick=source.tick,
                        input_seq=state["seq"],
                        server_ts=time.time(),
                        deadline_ms=decision.deadline_ms,
                    )
                    frame = pack_frame(header, image)
                    writer.write(frame)
                    netmon.note_frame_sent(len(frame))
                    base_work_ms.append((time.perf_counter() - base_started) * 1000.0)
                    if tree is not None and self.preview_compute_budget_fraction > 0:
                        # Authoritative cadence wins. Prefer expand+send when
                        # bytes remain; otherwise one gated depth-1 warm wave.
                        # Room left before the next tick (not before cutoff).
                        time_to_next_ms = max(
                            0.0, (scheduled_next_tick - time.monotonic()) * 1000.0
                        )
                        spare_ms = max(0.0, time_to_next_ms - margin_ms)
                        spare_ms_samples.append(spare_ms)
                        preview_budget_ms = min(
                            display_dt * 1000.0 * self.preview_compute_budget_fraction,
                            spare_ms,
                        )
                        remaining = _preview_byte_budget(len(frame))
                        queued_out = writer.transport.get_write_buffer_size()
                        can_ship = (
                            not queued_out
                            and (remaining is None or remaining >= header_size_est)
                        )
                        # Start a wave if one EMA-sized batch still fits before next tick.
                        can_afford_wave = time_to_next_ms >= (wave_est_ms + margin_ms)
                        if queued_out:
                            preview_result["stop_reason"] = "write_queue"
                        elif not can_afford_wave:
                            preview_result["stop_reason"] = "tick_deadline_margin"
                        elif can_ship:
                            order = self._preview_order(branches, header.tick // stride, predictor)
                            preview_result = await self._expand_tree_and_send(
                                tree, source, writer, netmon, header,
                                decision.quality, preview_cutoff, rgb,
                                share=share, remaining=remaining, order=order,
                                budget_ms=preview_budget_ms,
                                max_new=max(1, min(3, len(branches))) + path_depth - 1,
                                path_depth=path_depth,
                            )
                            _note_expand_wave(preview_result["work_ms"])
                        elif _depth1_missing() > 0:
                            order = self._preview_order(branches, header.tick // stride, predictor)
                            warm = tree.expand(
                                source,
                                order=order,
                                budget_ms=min(preview_budget_ms, wave_est_ms),
                                cutoff=preview_cutoff,
                                max_new=min(_depth1_missing(), 2),
                            )
                            _note_expand_wave(warm["work_ms"])
                            preview_result = {
                                "work_ms": warm["work_ms"],
                                "branch_ms": list(warm["branch_ms"]),
                                "attempted": warm["attempted"],
                                "sent": 0,
                                "expanded": warm["expanded"],
                                "stop_reason": (
                                    "byte_budget" if warm["expanded"] else warm["stop_reason"]
                                ),
                            }
                        else:
                            preview_result["stop_reason"] = "byte_budget"
                    elif branches:
                        preview_result["stop_reason"] = "compute_budget_disabled"
                    preview_work_ms.append(preview_result["work_ms"])
                    preview_branch_ms.extend(preview_result["branch_ms"])
                    preview_attempted.append(preview_result["attempted"])
                    preview_sent.append(preview_result["sent"])
                    preview_stops[preview_result["stop_reason"]] = (
                        preview_stops.get(preview_result["stop_reason"], 0) + 1
                    )
                next_t += dt
                # At most one more depth-1 warm wave after a display frame,
                # EMA-gated so we do not start work that cannot finish before next_t.
                if (
                    display_tick
                    and tree is not None
                    and tree.root is not None
                    and branches
                ):
                    warm_cutoff = next_t - margin_ms / 1000.0
                    missing = _depth1_missing()
                    spare_ms = (warm_cutoff - time.monotonic()) * 1000.0
                    if missing > 0 and spare_ms >= min(wave_est_ms, dt * 1000.0 * 0.45):
                        warm = tree.expand(
                            source,
                            order=self._preview_order(
                                branches, source.tick // stride, predictor
                            ),
                            budget_ms=min(spare_ms, wave_est_ms),
                            cutoff=warm_cutoff,
                            max_new=min(missing, 2),
                        )
                        _note_expand_wave(warm["work_ms"])
                        preview_attempted.append(warm["attempted"])
                        preview_branch_ms.extend(warm["branch_ms"])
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
                        "spare_ms_p50=%s wave_est_ms=%.1f",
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
                        _p50(spare_ms_samples),
                        expand_wave_ms_ema,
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
                    preview_stops.clear()
                    spare_ms_samples.clear()
                    tick_overruns = 0
                    frame_bytes.clear()
                    last_report = now
        finally:
            video.close()
            reader_task.cancel()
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
    async def _expand_tree_and_send(
        tree: PredictionTree,
        source,
        writer,
        netmon,
        base: FrameHeader,
        quality: int,
        cutoff: float,
        rgb,
        *,
        share: bool = False,
        remaining: int | None = None,
        order: list[int] | None = None,
        budget_ms: float = float("inf"),
        max_new: int | None = 2,
        path_depth: int = 1,
    ) -> dict:
        """Grow the standing tree, then send parent patches before descendants."""
        started = time.perf_counter()
        result = {
            "work_ms": 0.0, "branch_ms": [], "attempted": 0,
            "sent": 0, "expanded": 0, "stop_reason": "all_branches",
        }
        if budget_ms <= 0:
            result["stop_reason"] = "compute_budget_disabled"
            result["work_ms"] = (time.perf_counter() - started) * 1000.0
            return result
        if tree.root is None:
            tree.reset(source.snapshot(), rgb, source.tick)

        expand = tree.expand(
            source, order=order, budget_ms=budget_ms, cutoff=cutoff,
            max_new=max_new, follow_paths=path_depth > 1,
        )
        result["attempted"] = expand["attempted"]
        result["expanded"] = expand["expanded"]
        result["branch_ms"] = list(expand["branch_ms"])
        result["stop_reason"] = expand["stop_reason"]

        header_size = len(pack_frame(base, b""))
        if remaining is not None and remaining < header_size:
            result["stop_reason"] = "byte_budget"
            result["work_ms"] = (time.perf_counter() - started) * 1000.0
            return result

        sent_pixels: dict[bytes, int] = {}
        indices = order if order is not None else range(len(tree.branches))

        def candidates(parent, path=()):
            if len(path) >= path_depth:
                return
            ranked = indices
            if path:
                ranked = sorted(indices, key=lambda i: tree.branches[i] != parent.edge)
            for index in ranked:
                child = parent.children.get(tree.branches[index])
                if child is not None:
                    child_path = (*path, index + 1)
                    yield parent, child, child_path
                    if child.preview_sent:
                        yield from candidates(child, child_path)

        for parent, child, path in candidates(tree.root):
            if child.preview_sent:
                continue
            if writer.transport.get_write_buffer_size():
                result["stop_reason"] = "write_queue"
                break
            if time.monotonic() >= cutoff:
                result["stop_reason"] = "tick_deadline_margin"
                break
            flags = FLAG_SPECULATIVE
            branch_id = path[0]
            key = child.rgb.tobytes() if share and len(path) == 1 else None
            alias = sent_pixels.get(key) if key is not None else None
            if alias is not None:
                image = bytes([alias])
                flags |= FLAG_PREVIEW_ALIAS
            else:
                image = encode_patch(parent.rgb, child.rgb, quality)
            if len(path) > 1:
                flags |= FLAG_PREVIEW_PATH
                image = pack_preview_path(path, image)
            if time.monotonic() >= cutoff:
                result["stop_reason"] = "tick_deadline_margin"
                break
            header = FrameHeader(
                child.tick, base.tick, base.input_seq, base.server_ts,
                base.deadline_ms, flags, branch_id,
            )
            frame = pack_frame(header, image)
            if remaining is not None:
                if len(frame) > remaining:
                    result["stop_reason"] = "byte_budget"
                    continue
                remaining -= len(frame)
            writer.write(frame)
            child.preview_sent = True
            result["sent"] += 1
            if share and alias is None and image and key is not None:
                sent_pixels[key] = branch_id
            netmon.note_frame_sent(len(frame))
            if remaining is not None and remaining < header_size:
                result["stop_reason"] = "byte_budget"
                break
            await asyncio.sleep(0)

        result["work_ms"] = (time.perf_counter() - started) * 1000.0
        return result

    @staticmethod
    async def _send_previews(
        source, writer, netmon, branches, base, quality, cutoff, rgb, *,
        share=False, remaining=None, order: list[int] | None = None,
        budget_ms: float = float("inf"), estimated_branch_ms: float = 0.0,
        estimated_work_ms: float = 0.0,
    ):
        """Test/helper wrapper: one-shot depth-1 tree expand + send."""
        del estimated_branch_ms, estimated_work_ms
        tree = PredictionTree(branches=branches, max_depth=1, max_nodes=max(1, len(branches) + 1))
        tick = getattr(source, "tick", base.tick)
        try:
            tick = int(tick)
        except (TypeError, ValueError):
            tick = int(base.tick)
        tree.reset(source.snapshot(), rgb, tick)
        return await StreamServer._expand_tree_and_send(
            tree, source, writer, netmon, base, quality, cutoff, rgb,
            share=share, remaining=remaining, order=order, budget_ms=budget_ms,
            max_new=None,
        )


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
    p.add_argument("--stream-budget-kbps", type=int, default=0,
                   help="per-tick stream budget for admitting previews; confirmed frames always go first")
    p.add_argument(
        "--preview-order",
        choices=["probability", "roundrobin"],
        default="probability",
        help="how to spend the preview budget: sticky-Markov rank (default) or round-robin",
    )
    p.add_argument("--preview-compute-budget-fraction", type=float, default=0.25,
                   help="max fraction of a tick for tree growth; spare time only (default 0.25)")
    p.add_argument("--preview-tree-depth", type=int, default=2,
                   help="max speculative input depth to precompute (default 2)")
    p.add_argument("--preview-tree-nodes", type=int, default=16,
                   help="max nodes retained in the prediction tree (default 16)")
    p.add_argument("--tree-workers", type=int, default=4,
                   help="parallel mGBA worker processes for speculative tree expansion (default 4)")
    p.add_argument("--preview-deadline-margin-ms", type=float, default=1.0,
                   help="time reserved before the next authoritative tick (default 1 ms)")
    p.add_argument("--preview-network-headroom-fraction", type=float, default=0.9,
                   help="fraction of measured link headroom previews may consume (default 0.9)")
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
        choices=["off", "minimal"],
        default="minimal",
        help="frame scheduler: off=fixed quality/deadline+queue drop; minimal=netmon-aware quality/deadline/skip",
    )
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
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
        preview_network_headroom_fraction=args.preview_network_headroom_fraction,
        keyframe_interval=args.keyframe_interval,
        preview_tree_depth=args.preview_tree_depth,
        preview_tree_nodes=args.preview_tree_nodes,
        tree_workers=args.tree_workers,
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
