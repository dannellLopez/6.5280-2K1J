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
import json
import socket
import time
from pathlib import Path
from typing import Callable

from . import DEFAULT_PORT
from .codec import CODEC_ID, StreamCodec
from .controls import normalize_held
from .netmon import NetworkMonitor
from .protocol import (
    MSG_BYE,
    MSG_FEEDBACK,
    MSG_HELLO,
    MSG_INPUT,
    MSG_INPUT_STATUS,
    pack_message,
    PROTO_VERSION,
    FrameHeader,
    pack_frame,
    pack_hello,
    read_message,
    unpack_feedback,
    unpack_hello,
    unpack_input,
)
from .scheduler import FrameScheduler
from .sources import FrameSource, make_source

log = logging.getLogger("cloudpac.server")

# If this many bytes are still queued to the client, skip sending the new frame
# rather than letting latency build up.
MAX_BACKLOG_BYTES = 256 * 1024


class StreamServer:
    def __init__(
        self,
        source_factory: Callable[[], FrameSource],
        host: str = "0.0.0.0",
        port: int = DEFAULT_PORT,
        fps: int = 30,
        quality: int = 80,
        deadline_ms: int = 100,
        game_name: str = "pacman",
        scheduler: str = "minimal",
    ) -> None:
        self.source_factory = source_factory
        self.host, self.port = host, port
        self.fps, self.quality, self.deadline_ms = fps, quality, deadline_ms
        self.game_name = game_name
        self.scheduler_mode = scheduler
        self._server: asyncio.base_events.Server | None = None

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle, self.host, self.port)
        self.port = self._server.sockets[0].getsockname()[1]
        log.info(
            "listening on %s:%d (game=%s, %d fps, scheduler=%s)",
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
            catalog = source.controls()
            writer.write(
                pack_hello(
                    game=self.game_name, width=source.width, height=source.height,
                    fps=self.fps, codec=CODEC_ID, controls=catalog.to_json(),
                    input_status=True, scheduler=self.scheduler_mode, quality=self.quality,
                    rom_sha256=getattr(getattr(source, '_game', None), '_rom_hash', None),
                    worker_sha256=getattr(getattr(source, '_game', None), '_worker_hash', None),
                )  # fmt: skip
            )
            log.info("client connected: %s (%s, %d buttons)", peer, catalog.mode, len(catalog.buttons))
            await self._session(reader, writer, source, evaluation=bool(hello.get('evaluation')))
        except (asyncio.IncompleteReadError, ConnectionError, asyncio.TimeoutError):
            pass
        finally:
            log.info("client disconnected: %s", peer)
            if source is not None:
                source.close()
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    async def _session(self, reader, writer, source: FrameSource, *, evaluation=False) -> None:
        catalog = source.controls()
        valid = {button.id for button in catalog.buttons}
        state = {"held": frozenset(), "seq": 0, "bye": False, "applied_seq": 0}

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
                    seq, _client_ts, ids = unpack_input(payload)
                    if seq > state["seq"]:
                        if state["seq"] > state["applied_seq"]:
                            input_status(state["seq"], "superseded", source.tick)
                        state["seq"] = seq
                        state["held"] = normalize_held(catalog.mode, valid, ids)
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
        video = StreamCodec()
        dt = 1.0 / self.fps
        next_t = time.monotonic()
        last_report = time.monotonic()
        # Per-interval tick instrumentation (reset every report).
        emu_ms: list[float] = []
        encode_ms: list[float] = []
        frame_bytes: list[int] = []
        last_bytes: int | None = None
        try:
            while not reader_task.done():
                t_emu = time.perf_counter()
                source.step(state["held"])
                emu_ms.append((time.perf_counter() - t_emu) * 1000.0)
                if state["seq"] > state["applied_seq"]:
                    state["applied_seq"] = state["seq"]
                    input_status(state["seq"], "applied", source.tick)
                queued = writer.transport.get_write_buffer_size()
                netmon.note_queue(queued)
                decision = scheduler.decide(netmon, last_bytes=last_bytes)
                if not decision.send:
                    netmon.note_frame_dropped()
                else:
                    t_enc = time.perf_counter()
                    image = video.encode(source.render(), decision.quality)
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
                next_t += dt
                now = time.monotonic()
                if next_t < now - 5 * dt:
                    next_t = now
                await asyncio.sleep(max(0.0, next_t - now))
                if now - last_report > 5:
                    s = netmon.sample().summary()
                    sch = scheduler.summary()
                    log.info(
                        "sent=%d skipped=%d tick=%d rtt_ms=%s loss_pct=%s queue=%.0f%% "
                        "scheduler=%s emu_ms_p50=%s encode_ms_p50=%s bytes_p50=%s",
                        netmon.frames_sent_total,
                        sch["skipped"],
                        source.tick,
                        s["rtt_ms"],
                        s["loss_pct"],
                        100.0 * netmon.queue_occupancy,
                        self.scheduler_mode,
                        _p50(emu_ms),
                        _p50(encode_ms),
                        _p50(frame_bytes),
                    )
                    emu_ms.clear()
                    encode_ms.clear()
                    frame_bytes.clear()
                    last_report = now
        finally:
            video.close()
            reader_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await reader_task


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
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--quality", type=int, default=80, help="base intra quality 1-95 (scheduler may lower it)")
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

    try:
        make_source(args.source, rom_dir=args.rom_dir, rom=args.rom).close()
    except (NotImplementedError, ValueError, OSError) as exc:
        raise SystemExit(str(exc))

    server = StreamServer(
        lambda: make_source(args.source, rom_dir=args.rom_dir, rom=args.rom),
        host=args.host,
        port=args.port,
        fps=args.fps,
        quality=args.quality,
        deadline_ms=args.deadline_ms,
        game_name=_game_name(args.source, args.rom),
        scheduler=args.scheduler,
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
