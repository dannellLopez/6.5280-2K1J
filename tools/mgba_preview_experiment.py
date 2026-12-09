"""Paired, windowed mGBA preview experiment. Run with the project's Python."""
import argparse
import asyncio
from itertools import cycle
import json
from pathlib import Path
import sys

import numpy as np

from cloudpac import client
from cloudpac.evaluation import Evaluation, read_events
from cloudpac.codec import StreamCodec
from cloudpac.preview import encode_patch
from cloudpac.protocol import FrameHeader, pack_frame
from cloudpac.server import StreamServer
from cloudpac.sources.mgba import MgbaFrameSource

# Fixed regions validated at the scripted checkpoint by inspecting each screen.
SCENES = {
    "nuthouse": ("room", [16, 128, 32, 64]),
    "ucity-advance": ("save-slot menu", [128, 128, 64, 64]),
    "varooom-3d": ("brightness menu", [16, 16, 32, 32]),
}
MODES = ("off", "fixed", "shared", "budget")


def marker(rom, rgb):
    if rom == "ucity-advance":  # White slot selector, excluding the slot numbers.
        mask = rgb[24:130, 15:24].min(axis=2) > 205
    elif rom == "varooom-3d":  # Three brightness selector arrow locations.
        arrows = [rgb[25:37, x:x + 7] for x in (19, 81, 159)]
        mask = np.concatenate(arrows, axis=1).min(axis=2) > 110
    else:  # Dark sprite outlines/white details around the initial room position.
        roi = rgb[8:112, 8:112]
        mask = (roi.max(axis=2) < 60) | (roi.min(axis=2) > 215)
    return np.packbits(mask).tobytes()


def source(rom):
    game = MgbaFrameSource(Path("roms") / (rom + ".gba"))
    for tick in range(1, 121):
        game.step((8,) if tick == 90 else (1,) if tick == 100 else ())
    return game


def window(rom):
    class TrackingEvaluation(Evaluation):
        def present(self, header, rgb=None):
            identity = header.tick, header.branch_id
            changed = identity != self.last_presented
            super().present(header, rgb)
            if changed:
                self.emit('marker', tick=header.tick, seq=header.input_seq,
                          speculative=header.speculative, bits=marker(rom, rgb).hex())

    # This window is replay-driven; physical keys must not perturb paired inputs.
    client._emit = lambda *_: None
    client.Evaluation = TrackingEvaluation
    del sys.argv[1:3]
    client.main()


async def relay(reader, writer, kbps, delay_ms=40):
    """Pipeline propagation delay and FIFO serialization, preserving stream order."""
    loop = asyncio.get_running_loop()
    chunks = asyncio.Queue()
    async def receive():
        free = loop.time()
        try:
            while data := await reader.read(4096):
                free = max(loop.time(), free) + len(data) / (kbps * 125)
                chunks.put_nowait((free + delay_ms / 1000, data))
        finally:
            chunks.put_nowait((0, b''))
    receiving = asyncio.create_task(receive())
    try:
        while True:
            due, data = await chunks.get()
            if not data:
                break
            await asyncio.sleep(max(0, due - loop.time()))
            writer.write(data)
            await writer.drain()
    except ConnectionError:
        # A timed trial can close the socket with queued chunks still in flight.
        pass
    finally:
        receiving.cancel()
        await asyncio.gather(receiving, return_exceptions=True)
        writer.close()


async def run_trial(rom, mode, path, trace):
    finished = asyncio.Event()

    class TrialServer(StreamServer):
        async def _handle(self, reader, writer):
            try:
                await super()._handle(reader, writer)
            finally:
                finished.set()

    server = TrialServer(lambda: source(rom), host='127.0.0.1', port=0, fps=30,
                          quality=80, scheduler='off', game_name=rom,
                          speculative_branches=0 if mode == 'off' else 4,
                          share_previews=mode in ('shared', 'budget'),
                          stream_budget_kbps=5000 if mode == 'budget' else 0)
    await server.start()
    connections = set()

    async def connect(reader, writer):
        task = asyncio.current_task()
        connections.add(task)
        upstream, downstream = await asyncio.open_connection('127.0.0.1', server.port)
        try:
            await asyncio.gather(relay(reader, downstream, 100000), relay(upstream, writer, 5000),
                                 return_exceptions=True)
        finally:
            writer.close()
            downstream.close()
            connections.discard(task)
    proxy = await asyncio.start_server(connect, '127.0.0.1', 0)
    try:
        proc = await asyncio.create_subprocess_exec(
            sys.executable, __file__, 'window', rom, '--host', '127.0.0.1', '--port',
            str(proxy.sockets[0].getsockname()[1]), '--windowed', '--duration', '6',
            '--replay', str(trace), '--evaluation', str(path), '--run-label', mode,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        output, _ = await proc.communicate()
        if proc.returncode:
            raise RuntimeError(output.decode(errors='replace'))
    finally:
        proxy.close()
        await proxy.wait_closed()
        await server.stop()
        for task in list(connections):
            task.cancel()
        await asyncio.gather(*connections, return_exceptions=True)
        await asyncio.wait_for(finished.wait(), timeout=10)


def score(rom, path):
    events = read_events(path)
    summary = json.loads(path.with_suffix('.summary.json').read_text())
    if summary['end_reason'] != 'duration' or summary['inputs'] != 16:
        raise RuntimeError(f"Incomplete trial {path}")
    inputs = {e['seq']: e for e in events if e['event'] == 'input'}
    applied = {e['tick']: e['seq'] for e in events if e['event'] == 'input_status'
               and e['status'] == 'applied'}
    marks = [e for e in events if e['event'] == 'marker']
    flips = [e for e in events if e['event'] == 'presented']
    assert len(marks) == len(flips)
    presses = {seq for seq, e in inputs.items() if e['buttons']}
    # For each applied press, run the old held input from the SAME state.
    # A marker difference lasting less than one tick still counts at that tick.
    refs = {}
    game = source(rom)
    actual, shadow = game.snapshot(), None
    held, old, seq = (), (), 0
    try:
        for tick in range(game.tick + 1, max(e['tick'] for e in marks) + 1):
            if tick in applied:
                seq = applied[tick]
                shadow, old, held = actual, held, inputs[seq]['buttons']
            game.restore(actual)
            game.step(held)
            actual = game.snapshot()
            if seq in presses and shadow is not None:
                intended = marker(rom, game.render())
                game.restore(shadow)
                game.step(old)
                shadow = game.snapshot()
                unchanged = marker(rom, game.render())
                if intended != unchanged:
                    refs[seq, tick] = (intended, unchanged)
    finally:
        game.close()

    def matches(observed, expected, old):
        # At least three marker pixels causally change. Check both the changed
        # pixels and the rest of the ROI to exclude unrelated/wrong-position images.
        obs, exp, prior = (int.from_bytes(x, 'big') for x in (observed, expected, old))
        delta = exp ^ prior
        changed = delta.bit_count()
        errors = obs ^ exp
        return (changed >= 3 and (errors & delta).bit_count() <= changed * .1
                and errors.bit_count() <= max(2, changed * .15))

    first_ref = {}
    for (seq, tick), pair in refs.items():
        first_ref.setdefault(seq, pair)
    first = {}
    early = {}
    early_refs = {}
    for mark, flip in zip(marks, flips):
        seq, tick = mark['seq'], mark['tick']
        assert (tick, seq, mark['speculative']) == (flip['tick'], flip['input_seq'], flip['speculative'])
        if seq not in presses:
            continue
        pair = refs.get((seq, tick))
        if mark['speculative'] and pair is None:
            pair = first_ref.get(seq)
        if pair and matches(bytes.fromhex(mark['bits']), *pair):
            times = early if mark['speculative'] else first
            times.setdefault(seq, (flip['t'] - inputs[seq]['t']) * 1000)
            if mark['speculative']:
                early_refs.setdefault(seq, pair)
    wins = {s: first[s] - t for s, t in early.items() if s in first and t < first[s]}
    reverted = 0
    for seq in wins:
        intended, old = early_refs[seq]
        start = inputs[seq]['t'] + early[seq] / 1000
        end = inputs[seq]['t'] + first[seq] / 1000
        if seq + 1 in inputs:
            end = min(end, inputs[seq + 1]['t'])
        reverted += any(start < flip['t'] < end and matches(bytes.fromhex(mark['bits']), old, intended)
                        for mark, flip in zip(marks, flips))
    wire = [e for e in events if e['event'] == 'received' and e.get('speculative')]
    cost = sum(e['bytes'] for e in wire)
    responses = [min(t, early.get(s, t)) for s, t in first.items()]
    return dict(presses=len(presses), correct_confirmed=len(first), early_correct=len(wins),
                preview_bytes=cost, reverted_before_confirmation=reverted, aliases=sum(e.get('alias', False) for e in wire),
                preview_frames=len(wire), application_kbps=round(summary['application_kbit_s']),
                response_ms=responses, saved_ms=list(wins.values()),
                presented_previews=sum(m['speculative'] for m in marks))


def checkpoint_probe(rom):
    """Isolate dedup from queue and timing changes on exactly the same roots."""
    game = source(rom)
    encoder = StreamCodec()
    masks = (64, 128, 32, 16)
    result = dict(bases=0, branches=0, distinct_images=0, fixed_bytes=0,
                  shared_bytes=0, budget_bytes=0, budget_admitted=0,
                  omit_neutral_bytes=0, neutral_matches=0,
                  meaningful_by_depth=[0] * 4, encoded_changed_siblings_reused=0)
    result['fixed_widths'] = {n: dict(wire_bytes=0, eligible_markers=0) for n in (1, 2, 4)}
    try:
        for direction in SCENES[rom][1] * 4:
            # Establish a different room or cursor state, then release the button.
            for held in ([direction],) * 5 + ([],) * 3:
                game.step(held)
                base = game.render()
                confirmed = encoder.encode(base, 80)
            root = game.snapshot()
            header = FrameHeader(game.tick, game.tick, 0, 0, 100)
            overhead = len(pack_frame(header, b''))
            available = max(0, 5000000 // (8 * 30) - overhead - len(confirmed))
            neutral = []
            for _ in range(4):
                game.step([])
                neutral_rgb = game.render()
                if not neutral:
                    first_neutral = neutral_rgb.tobytes()
                neutral.append(int.from_bytes(marker(rom, neutral_rgb), 'big'))
            seen, admitted, distinct = set(), set(), set()
            for i in range(4):
                direction = masks[(root.frame_index + i) % 4]
                game.restore(root)
                responded = False
                for depth in range(4):
                    game.step([direction])
                    future = game.render()
                    bits = int.from_bytes(marker(rom, future), 'big')
                    responded |= (bits ^ neutral[depth]).bit_count() >= 3
                    result['meaningful_by_depth'][depth] += int(responded)
                    if depth == 0:
                        key = future.tobytes()
                        distinct.add(key)
                        size = len(encode_patch(base, future, 80))
                        for width, counts in result['fixed_widths'].items():
                            if direction in masks[:width]:
                                counts['wire_bytes'] += overhead + size
                                counts['eligible_markers'] += int(responded)
                        if key == first_neutral:
                            result['neutral_matches'] += 1
                        else:
                            result['omit_neutral_bytes'] += overhead + (1 if key in seen else size)
                        result['fixed_bytes'] += overhead + size
                        result['shared_bytes'] += overhead + (1 if key in seen else size)
                        result['encoded_changed_siblings_reused'] += int(key in seen)
                        offer = overhead + (1 if key in admitted else size)
                        if offer <= available:
                            result['budget_bytes'] += offer
                            result['budget_admitted'] += 1
                            available -= offer
                            if size:
                                admitted.add(key)
                        if size:
                            seen.add(key)
            game.restore(root)
            result['distinct_images'] += len(distinct)
            result['branches'] += 4
            result['bases'] += 1
    finally:
        encoder.close()
        game.close()
    return result


async def experiment(args):
    args.output.mkdir(parents=True, exist_ok=False)
    if args.probe:
        probes = {rom: checkpoint_probe(rom) for rom in args.rom}
        (args.output / 'checkpoint-probe.json').write_text(json.dumps(probes, indent=2))
        return
    results = []
    for rom in args.rom:
        trace = args.output / (rom + '-trace.jsonl')
        buttons = cycle(SCENES[rom][1])
        with trace.open('w') as out:
            for i in range(16):
                print(json.dumps(dict(t=round(1.5 + .24*i, 2),
                                      ids=[] if i % 2 else [next(buttons)])), file=out)
        for rep in range(args.repeats):
            for mode in (MODES if rep % 2 == 0 else reversed(MODES)):
                path = args.output / f'{rom}-{rep}-{mode}.jsonl'
                await run_trial(rom, mode, path, trace)
                row = dict(rom=rom, rep=rep, mode=mode, **score(rom, path))
                results.append(row)
                (args.output / 'results.json').write_text(json.dumps(results, indent=2))
                print(rom, rep, mode, row['early_correct'], row['correct_confirmed'],
                      row['preview_bytes'], flush=True)


if __name__ == '__main__':
    if sys.argv[1:2] == ['window']:
        window(sys.argv[2])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--output', type=Path, required=True)
        parser.add_argument('--rom', choices=SCENES, nargs='+', default=list(SCENES))
        parser.add_argument('--probe', action='store_true', help='compare all policies on identical saved states')
        parser.add_argument('--repeats', type=int, default=2)
        asyncio.run(experiment(parser.parse_args()))
