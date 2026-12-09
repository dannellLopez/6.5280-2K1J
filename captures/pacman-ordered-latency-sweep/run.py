import asyncio
import json
import logging
import os
import statistics
import sys
from pathlib import Path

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


def window():
    import pygame

    eval_log = None
    original_flip = pygame.display.flip

    class TimingEvaluation(Evaluation):
        def __init__(self, path, metadata):
            super().__init__(path, {**metadata, "display_driver": "dummy"})
            nonlocal eval_log
            eval_log = self

    def measured_flip():
        original_flip()
        if eval_log is not None:
            eval_log.emit('flip')

    pygame.display.flip = measured_flip
    client.Evaluation = TimingEvaluation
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
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            env={**os.environ, 'SDL_VIDEODRIVER': 'dummy', 'SDL_AUDIODRIVER': 'dummy'})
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



async def main():
    TRACE.write_text(''.join(json.dumps({'t':round(0.8 + i*0.265, 3),
                                        'ids':[16 if i % 2 == 0 else 32]})+'\n' for i in range(16)))
    profiles = [
        (('r22-f20', 20, 22, 8000), 2),
        (('r42-f20', 20, 42, 12000), 2),
        (('r60-f20', 20, 60, 12000), 2),
        (('r95-f15', 15, 95, 24000), 2),
        (('r24-f30', 30, 24, 16000), 3),
    ]
    choices = set(sys.argv[2:])
    for rep in (range(1, 3) if choices else range(1)):
        for profile, enabled in profiles:
            if choices and profile[0] not in choices:
                continue
            for depth in ((0, enabled) if rep % 2 == 0 else (enabled, 0)):
                path = await trial(profile, depth, rep)
                print(path.name, flush=True)


if sys.argv[1] == 'window':
    window()
else:
    logging.basicConfig(level=logging.WARNING)
    asyncio.run(main())
