import asyncio
import json
import logging
import statistics
import sys
from pathlib import Path

import numpy as np

from cloudpac import client
from cloudpac.evaluation import Evaluation, read_events
from cloudpac.server import StreamServer
from cloudpac.sources.mgba import MgbaFrameSource

OUT = Path(__file__).resolve().parent
TRACE = OUT / 'turns.jsonl'
WARM = 600
PROFILES = [('d24', 20, 24, 12000), ('d42', 20, 42, 12000),
            ('d60', 20, 60, 12000), ('d55-f15', 15, 55, 12000),
            ('d68', 20, 68, 12000), ('d75', 20, 75, 12000)]


def game():
    source = MgbaFrameSource('roms/pacman.gba')
    for tick in range(1, WARM + 1):
        source.step([8] if tick in (120, 240, 360, 480) else [])
    return source


def pixels(rgb):
    roi = rgb[105:146, :165]
    mask = (roi[:, :, 0] > 160) & (roi[:, :, 1] > 160) & (roi[:, :, 2] < 100)
    return int.from_bytes(np.packbits(mask).tobytes(), 'big')


def window():
    class VisibleEvaluation(Evaluation):
        def present(self, header, rgb=None):
            before = self.last_presented
            super().present(header, rgb)
            if before != self.last_presented:
                self.emit('pixels', tick=header.tick, base=header.base_tick,
                          seq=header.input_seq, spec=header.speculative,
                          pixels=hex(pixels(rgb)))

    client.Evaluation = VisibleEvaluation
    del sys.argv[1]
    client.main()


async def relay(reader, writer, kbps, delay_ms):
    loop = asyncio.get_running_loop()
    queue = asyncio.Queue()

    async def read():
        free = loop.time()
        try:
            while data := await reader.read(4096):
                free = max(loop.time(), free) + len(data) / (kbps * 125)
                queue.put_nowait((free + delay_ms / 1000, data))
        finally:
            queue.put_nowait((0, b''))

    task = asyncio.create_task(read())
    try:
        while True:
            due, data = await queue.get()
            if not data:
                return
            await asyncio.sleep(max(0, due - loop.time()))
            writer.write(data)
            await writer.drain()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        writer.close()


async def trial(profile, depth, rep):
    name, fps, rtt, kbps = profile
    path = OUT / f'{name}-d{depth}-r{rep}.jsonl'
    finished = asyncio.Event()

    class Server(StreamServer):
        async def _handle(self, reader, writer):
            try:
                await super()._handle(reader, writer)
            finally:
                finished.set()

    server = Server(game, '127.0.0.1', 0, scheduler='off', quality=90,
                    speculative_branches=5 if depth else 0,
                    preview_tree_depth=max(1, depth), preview_tree_nodes=32, preview_compute_budget_fraction=.45,
                    share_previews=True, stream_budget_kbps=kbps)
    await server.start()
    tasks = set()

    async def connect(reader, writer):
        task = asyncio.current_task()
        tasks.add(task)
        upstream, downstream = await asyncio.open_connection('127.0.0.1', server.port)
        try:
            await asyncio.gather(relay(reader, downstream, 100000, rtt / 2),
                                 relay(upstream, writer, kbps, rtt / 2),
                                 return_exceptions=True)
        finally:
            writer.close()
            downstream.close()
            tasks.discard(task)

    proxy = await asyncio.start_server(connect, '127.0.0.1', 0)
    try:
        proc = await asyncio.create_subprocess_exec(
            sys.executable, __file__, 'window', '--host', '127.0.0.1', '--port',
            str(proxy.sockets[0].getsockname()[1]), '--windowed', '--display-fps', str(fps),
            '--duration', '5.5', '--replay', str(TRACE), '--evaluation', str(path),
            '--run-label', f'{name}-d{depth}-r{rep}',
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        output, _ = await asyncio.wait_for(proc.communicate(), 20)
        if proc.returncode:
            raise RuntimeError(output.decode())
    finally:
        proxy.close()
        await proxy.wait_closed()
        await server.stop()
        for task in list(tasks):
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await asyncio.wait_for(finished.wait(), 5)
    return path


def close_enough(observed, expected, old):
    changed = (expected ^ old).bit_count()
    return changed >= 4 and (observed ^ expected).bit_count() <= max(2, changed // 6)


def score(path):
    events = read_events(path)
    played = [e for e in events if e['event'] == 'presented']
    markers = [e for e in events if e['event'] == 'pixels']
    assert len(played) == len(markers)
    frames = [e for e in events if e['event'] == 'received']
    switches = {}
    previous = []
    switch_at = []
    for event in events:
        if event['event'] == 'input' and event['buttons'] != previous:
            previous = event['buttons']
            switches[event['seq']] = event
            switch_at.append(event['seq'])
    def switch_of(seq):
        return next((s for s in reversed(switch_at) if s <= seq), None)

    ready = {(e['base_tick'], e['tick'], e['input_seq']): e.get('path')
             for e in events if e['event'] == 'preview_ready'}
    by_base = {}
    for e in markers:
        if e['spec']:
            by_base.setdefault(e['base'], []).append(e)
    branches = events[0]['metadata']['server']['preview_buttons']
    stride = events[0]['metadata']['server']['frame_stride']
    refs = {}
    spec_refs = {}
    with_game = game()
    try:
        actual = with_game.snapshot()
        shadow = None
        old = ()
        held = ()
        current = None
        for tick in (e for e in events if e['event'] == 'input_tick'):
            next_held = tuple(tick['held'])
            if next_held != held:
                shadow, old = actual, held
                held, current = next_held, switch_of(tick['seq'])
            with_game.restore(actual)
            with_game.step(tick['step_buttons'])
            actual = with_game.snapshot()
            if shadow is not None and current is not None:
                intended = pixels(with_game.render())
                with_game.restore(shadow)
                with_game.step(old)
                shadow = with_game.snapshot()
                refs[tick['tick'], current] = intended, pixels(with_game.render())
            for shown in by_base.get(tick['tick'], []):
                key = shown['base'], shown['tick'], shown['seq']
                predicted = ready.get(key)
                switch = switch_of(shown['seq'])
                if not predicted or switch is None:
                    continue
                first_seq = shown['seq'] - len(predicted) + 1
                if not first_seq <= switch <= shown['seq']:
                    continue
                actions = [tuple(branches[index-1]) for index in predicted]
                def run_path(ignore_turn):
                    with_game.restore(actual)
                    prev = held
                    for seq, action in enumerate(actions, first_seq):
                        for _ in range(stride - 1):
                            with_game.step(prev)
                        if ignore_turn and seq >= switch:
                            action = prev
                        with_game.step(action)
                        prev = action
                    return pixels(with_game.render())
                spec_refs[key] = run_path(False), run_path(True)
    finally:
        with_game.close()

    first, confirmed, speculative = {}, {}, {}
    for entry, flip in zip(markers, played):
        seq = switch_of(entry['seq'])
        if seq not in switches:
            continue
        ev = switches[seq]
        pair = (spec_refs.get((entry['base'], entry['tick'], entry['seq'])) if entry['spec']
                else refs.get((entry['tick'], seq)))
        if pair is None or not close_enough(int(entry['pixels'], 16), *pair):
            continue
        latency = 1000*(flip['t'] - ev['t'])
        if latency < 0:
            continue
        first.setdefault(seq, latency)
        (speculative if entry['spec'] else confirmed).setdefault(seq, latency)
    return {
        'changes': len(switches), 'first_visible_ms': list(first.values()),
        'confirmed_visible_ms': list(confirmed.values()),
        'spec_visible_ms': list(speculative.values()),
        'spec_first': sum(s in first and first[s] == v for s, v in speculative.items()),
        'changes_by_order_ms': [first.get(s) for s in switch_at],
        'previews': sum(e['speculative'] for e in frames),
        'kbps': sum(e['bytes'] for e in frames)*8/1000/events[-1]['t'],
        'presented_fps': len(played)/events[-1]['t'],
    }


async def main():
    TRACE.write_text(''.join(json.dumps({'t':round(0.8 + i*0.265, 3), 'ids':[16 if i % 2 == 0 else 32]})+'\n'
                             for i in range(16)))
    result_path = OUT / 'results.jsonl'
    if sys.argv[1] == 'run':
        matrix = [(p, d, 0) for p in PROFILES for d in (0, 2)]
    elif sys.argv[1] == 'nearby':
        matrix = [(p, d, 0) for p in PROFILES[-2:] for d in (0, 2)]
        matrix += [(PROFILES[2], d, rep) for rep in (1, 2)
                   for d in ((2, 0) if rep == 1 else (0, 2))]
    else:
        name = sys.argv[1]
        profile = next(p for p in PROFILES if p[0] == name)
        matrix = [(profile, d, rep) for rep in (1, 2) for d in ((2, 0) if rep == 1 else (0, 2))]
    for profile, depth, rep in matrix:
        path = await trial(profile, depth, rep)
        result = score(path)
        row = dict(profile=profile[0], fps=profile[1], rtt=profile[2], limit_kbps=profile[3],
                   depth=depth, rep=rep, **result)
        with result_path.open('a') as f:
            print(json.dumps(row), file=f)
        vals = result['first_visible_ms']
        print(profile[0], depth, rep, 'median', round(statistics.median(vals), 1) if vals else None,
              'visible', len(vals), 'spec_first', result['spec_first'], flush=True)


if sys.argv[1] == 'window':
    window()
else:
    logging.basicConfig(level=logging.WARNING)
    asyncio.run(main())
