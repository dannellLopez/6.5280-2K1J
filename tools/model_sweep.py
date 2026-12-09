"""Run paired Pac-Man trials at calibrated *total* RTTs and downlink rates.

From the repository root, run:
    python -m tools.model_sweep --output captures/model --rtt-ms 40 60
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import statistics
import sys
from contextlib import asynccontextmanager
from itertools import product
from pathlib import Path

from cloudpac.evaluation import read_events
from cloudpac.server import StreamServer, display_stride
from cloudpac.sources.mgba import MgbaFrameSource
from tools.mgba_preview_experiment import relay

PACMAN_ROM = Path("roms/pacman.gba")
UPLINK_KBPS = 100_000


@asynccontextmanager
async def forward(port, downlink_kbps, added_one_way_ms):
    tasks = set()

    async def connect(reader, writer):
        task = asyncio.current_task()
        tasks.add(task)
        try:
            upstream, downstream = await asyncio.open_connection("127.0.0.1", port)
            await asyncio.gather(
                relay(reader, downstream, UPLINK_KBPS, added_one_way_ms),
                relay(upstream, writer, downlink_kbps, added_one_way_ms),
            )
        finally:
            writer.close()
            tasks.discard(task)

    proxy = await asyncio.start_server(connect, "127.0.0.1", 0)
    try:
        yield proxy.sockets[0].getsockname()[1]
    finally:
        proxy.close()
        await proxy.wait_closed()
        pending = list(tasks)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)


async def measure(port, downlink_kbps, added_ms, *, bulk=False):
    async with forward(port, downlink_kbps, added_ms) as proxy_port:
        reader, writer = await asyncio.open_connection("127.0.0.1", proxy_port)
        clock = asyncio.get_running_loop().time
        try:
            samples = []
            for _ in range(10):
                start = clock()
                writer.write(b"P")
                await writer.drain()
                await asyncio.wait_for(reader.readexactly(1), 2)
                samples.append((clock() - start) * 1000)
            rate = None
            if bulk:
                writer.write(b"B")
                await writer.drain()
                await asyncio.wait_for(reader.readexactly(1), 2)
                start = clock()
                await asyncio.wait_for(reader.readexactly(256 * 1024), 10)
                rate = 256 * 1024 * 8 / ((clock() - start) * 1000)
            return statistics.median(samples[1:]), rate
        finally:
            writer.close()
            await writer.wait_closed()


async def calibrate(target_rtt_ms, downlink_kbps):
    async def echo(reader, writer):
        try:
            while kind := await reader.read(1):
                writer.write(b"x" * (256 * 1024 + 1) if kind == b"B" else kind)
                await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    async with await asyncio.start_server(echo, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        baseline, _ = await measure(port, downlink_kbps, 0)
        if baseline > target_rtt_ms + 2:
            raise RuntimeError(f"RTT target {target_rtt_ms:g} ms is below the {baseline:.2f} ms base path")
        added_ms = max(0, (target_rtt_ms - baseline) / 2)
        for _ in range(3):
            actual, rate = await measure(port, downlink_kbps, added_ms, bulk=True)
            if abs(actual - target_rtt_ms) <= 2:
                if abs(rate - downlink_kbps) > .10 * downlink_kbps:
                    raise RuntimeError(f"Measured downlink {rate:.0f} kbit/s differs from the {downlink_kbps} kbit/s cap")
                return {"baseline_rtt_ms": baseline, "measured_rtt_ms": actual,
                        "injected_one_way_ms": added_ms, "measured_downlink_kbps": rate}
            added_ms = max(0, added_ms + (target_rtt_ms - actual) / 2)
        raise RuntimeError(f"Could not reach {target_rtt_ms:g} ms RTT (last measured {actual:.2f} ms)")


def model(rtt, kbps, stride, bundle_bytes, processing_margin_ms):
    interval_ms = 1000 * stride / MgbaFrameSource.native_fps
    serialization_ms = 8 * bundle_bytes / kbps
    delivery_ms = rtt + processing_margin_ms + serialization_ms
    # Input samples have one interval of lead before the requested flip.
    network_depth = max(0, math.ceil(delivery_ms / interval_ms) - 1)
    # Base age includes an allowance of one full sampling interval.
    input_lead = max(1, math.ceil((rtt + interval_ms + processing_margin_ms) / interval_ms))
    # Classic NES Pac-Man first moved on native tick 4 in the paired maze probe.
    visible_depth = 1 + math.ceil(3 / stride)
    return dict(interval_ms=interval_ms, serialization_ms=serialization_ms, delivery_ms=delivery_ms,
                network_depth=network_depth, input_lead=input_lead, visible_depth=visible_depth,
                tree_depth=max(input_lead, network_depth, visible_depth),
                bytes_per_interval=kbps * interval_ms / 8,
                estimated_bundle_fits_rate=serialization_ms <= interval_ms)


def pacman():
    game = MgbaFrameSource(str(PACMAN_ROM))
    try:
        for tick in range(1, 601):
            game.step([8] if tick in (120, 240, 360, 480) else [])
    except BaseException:
        game.close()
        raise
    return game


async def trial(args, profile, trace, path, depth):
    finished = asyncio.Event()

    class TrialServer(StreamServer):
        async def _handle(self, reader, writer):
            try:
                await super()._handle(reader, writer)
            finally:
                finished.set()

    server = TrialServer(pacman, host="127.0.0.1", port=0, scheduler=args.scheduler,
                         speculative_branches=5 if depth else 0, preview_tree_depth=max(1, depth),
                         share_previews=True, stream_budget_kbps=profile["downlink_kbps"],
                         preview_compute_budget_fraction=.45, predictor=args.predictor,
                         preview_delta=args.preview_delta)
    await server.start()
    try:
        async with forward(server.port, profile["downlink_kbps"], profile["injected_one_way_ms"]) as port:
            proc = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "cloudpac.client", "--host", "127.0.0.1", "--port", str(port),
                "--windowed", "--display-fps", str(args.fps), "--playout-lead", str(profile["input_lead"]),
                "--duration", "5.5", "--replay", str(trace), "--evaluation", str(path),
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
                env={**os.environ, "SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy"},
            )
            try:
                output, _ = await asyncio.wait_for(proc.communicate(), 20)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                raise
            if proc.returncode:
                raise RuntimeError(output.decode(errors="replace"))
        await asyncio.wait_for(finished.wait(), 5)
    finally:
        await server.stop()


def measure_trial(path, interval_ms):
    events = read_events(path)
    first_presented = {}
    first_ready = {}
    changes, held = {}, []
    targets = {}
    bundles = {}
    applied_on_target = 0
    presented_frames = 0
    preview_bytes = 0
    reused_patches = 0
    for e in events:
        kind = e["event"]
        if kind == "presented":
            first_presented.setdefault(e["input_seq"], e)
            presented_frames += 1
        elif kind == "preview_ready":
            first_ready.setdefault(e["input_seq"], e["t"])
        elif kind == "preview_cache_rebased":
            reused_patches += e["patches"]
        elif kind == "input":
            targets[e["seq"]] = e.get("target_tick")
            if e["buttons"] != held:
                changes[e["seq"]] = e["t"]
                held = e["buttons"]
        elif kind == "input_status" and e["status"] == "applied":
            applied_on_target += targets.get(e["seq"]) == e["tick"]
        elif kind == "received":
            if e["speculative"]:
                preview_bytes += e["bytes"]
            base = e["base_tick"] if e["speculative"] else e["tick"]
            bundles[base] = bundles.get(base, 0) + e["bytes"]
    shown = [(first_presented[s]["t"] - t, first_presented[s]["speculative"])
             for s, t in changes.items() if s in first_presented]
    latencies = sorted(ms * 1000 for ms, _ in shown)
    bundle_sizes = sorted(bundles.values())
    ready_ms = [(first_ready[s] - t) * 1000 for s, t in changes.items() if s in first_ready]
    hit_rate = sum(s in first_ready for s in changes) / len(changes) if changes else None
    end = events[-1]
    if end["event"] != "end" or end["reason"] != "duration":
        raise RuntimeError(f"Trial did not reach its scheduled duration: {path}")
    summary = json.loads(path.with_suffix('.summary.json').read_text())
    return dict(changes=len(changes), preview_hit_rate=hit_rate, shown=len(shown),
                preview_hit_rate_on_changes=summary.get('preview_hit_rate_on_changes'),
                bytes_per_correct_frame_displayed=summary.get('bytes_per_correct_frame_displayed'),
                correct_frames_displayed=summary.get('correct_frames_displayed'),
                wire_bytes_total=summary.get('wire_bytes_total'),
                preview_frames_received=summary.get('preview_frames_received'),
                preview_bytes_mean=summary.get('preview_bytes_mean'), preview_first=sum(spec for _, spec in shown),
                preview_ready_by_deadline=sum(ms <= interval_ms for ms in ready_ms),
                preview_ready_p50_ms=statistics.median(ready_ms) if ready_ms else None,
                preview_bytes=preview_bytes, reused_patches=reused_patches,
                presented_fps=presented_frames / end["t"],
                input_to_flip_p50_ms=statistics.median(latencies) if shown else None,
                input_to_flip_p95_ms=latencies[math.ceil(.95 * len(latencies)) - 1] if shown else None,
                median_bundle_bytes=statistics.median(bundle_sizes) if bundles else 0,
                p95_bundle_bytes=bundle_sizes[math.ceil(.95 * len(bundle_sizes)) - 1] if bundles else 0,
                addressed_samples=sum(t is not None for t in targets.values()),
                applied_on_target=applied_on_target)


async def main(args):
    if not PACMAN_ROM.is_file():
        raise FileNotFoundError(PACMAN_ROM)
    stride = display_stride(MgbaFrameSource.native_fps, args.fps)
    args.output.mkdir(parents=True, exist_ok=False)
    trace = args.output / "turns.jsonl"
    with trace.open("w") as out:
        for i in range(16):
            print(json.dumps(dict(t=round(.8 + i * .265, 3), ids=[16 if i % 2 == 0 else 32])), file=out)
    results = []
    for target, kbps in product(args.rtt_ms, args.downlink_kbps):
        calibration = await calibrate(target, kbps)
        profile = dict(target_rtt_ms=target, downlink_kbps=kbps, stride=stride,
                       assumed_bundle_bytes=args.bundle_bytes,
                       assumed_processing_margin_ms=args.processing_margin_ms,
                       **calibration)
        profile.update(model(profile["measured_rtt_ms"], kbps, profile["stride"],
                             args.bundle_bytes, args.processing_margin_ms))
        print(json.dumps(profile), flush=True)
        if profile["input_lead"] > 8:
            raise RuntimeError("Model-selected input lead exceeds the supported range")
        for rep in range(args.repeats):
            modes = (0, profile["tree_depth"])
            for depth in modes if rep % 2 == 0 else reversed(modes):
                path = args.output / f"rtt{target:g}-rate{kbps:g}-d{depth}-r{rep}.jsonl"
                await trial(args, profile, trace, path, depth)
                row = dict(**profile, predictor=args.predictor, preview_delta=args.preview_delta, scheduler=args.scheduler, depth=depth, repeat=rep, **measure_trial(path, profile["interval_ms"]))
                results.append(row)
                (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
                print(f"{path.stem}: {row['input_to_flip_p50_ms'] or 0:.1f} ms median, "
                      f"{row['shown']}/{row['changes']} exact, {row['preview_first']} previews first, "
                      f"hit rate {row['preview_hit_rate'] if row['preview_hit_rate'] is None else round(row['preview_hit_rate'], 2)}",
                      flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rtt-ms", type=float, nargs="+", default=[40, 60])
    parser.add_argument("--downlink-kbps", type=int, nargs="+", default=[12000])
    parser.add_argument("--fps", type=int, choices=(15, 20, 30, 60), default=20)
    parser.add_argument("--bundle-bytes", type=int, default=45000)
    parser.add_argument("--processing-margin-ms", type=float, default=4)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--scheduler", choices=("off", "adaptive"), default="off",
                        help="off = fixed speculation (default, as before); adaptive = dynamic depth/branches")
    parser.add_argument("--preview-delta", action="store_true",
                        help="send previews as only the 8x8 blocks that differ from the parent")
    parser.add_argument("--predictor", choices=("markov", "pacman"), default="markov",
                        help="server input predictor that orders speculative branches")
    arguments = parser.parse_args()
    if (any(not math.isfinite(r) or r <= 0 for r in arguments.rtt_ms)
            or any(b <= 0 for b in arguments.downlink_kbps)
            or arguments.repeats < 1 or arguments.bundle_bytes <= 0
            or not math.isfinite(arguments.processing_margin_ms)
            or arguments.processing_margin_ms < 0):
        parser.error("RTT, bandwidth, bundle size and repeat count must be positive, with a nonnegative processing margin")
    asyncio.run(main(arguments))
