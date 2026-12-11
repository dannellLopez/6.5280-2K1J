"""WebSocket gateway so a browser can play a cloudpac server.

Each browser connection runs the real StreamClient (playout, previews, rebase)
on the gateway host, over an emulated link (fixed one-way delay + rate cap)
to one backend server. Whatever the client would display is streamed to the
browser as PNG; button state comes back as JSON. The emulated link is applied
identically to every mode, so the comparison is controlled.

    python -m tools.web_gateway --port 8765 --modes opt=5281 base=5282 plain=5283
"""
import argparse
import asyncio
import json
import statistics
import time
from io import BytesIO
from urllib.parse import parse_qs, urlparse

import websockets
from PIL import Image

from cloudpac.client import StreamClient
from cloudpac.controls import normalize_held
from tools.model_sweep import forward

MAX_SESSIONS = 10
MAX_SECONDS = 300
sessions = 0


def png(rgb) -> bytes:
    out = BytesIO()
    Image.fromarray(rgb).save(out, "PNG", compress_level=1)
    return out.getvalue()


async def play(ws, args):
    global sessions
    q = parse_qs(urlparse(ws.request.path).query)
    mode = q.get("mode", ["opt"])[0]
    if mode not in args.modes:
        await ws.close(1008, "unknown mode")
        return
    delay = max(0.0, min(250.0, float(q.get("delay", ["30"])[0])))  # one-way ms
    rate = max(500, min(50000, int(q.get("rate", ["12000"])[0])))   # kbit/s
    if sessions >= MAX_SESSIONS:
        await ws.send(json.dumps({"type": "busy"}))
        await ws.close(1013, "busy")
        return
    sessions += 1
    try:
        async with forward(args.modes[mode], rate, delay) as proxy_port:
            client = StreamClient("127.0.0.1", proxy_port, mode="gui", run_label=f"web-{mode}")
            params = await client.connect()
            controls = client.controls
            await ws.send(json.dumps({
                "type": "hello", "mode": mode, "width": params["width"], "height": params["height"],
                "buttons": [{"id": b.id, "label": b.label, "keys": list(b.keys)} for b in controls.buttons],
            }))
            run = asyncio.create_task(client.run())
            valid = {b.id for b in controls.buttons}
            held = frozenset()
            edges = [set(), set()]  # pressed, released since the last sample
            waiting = {}            # input seq -> time, for inputs that changed the held buttons
            shown = {"lat": [], "spec": 0, "frames": 0}

            async def inputs():
                nonlocal held
                async for message in ws:
                    try:
                        ids = normalize_held(controls.mode, valid, json.loads(message)["held"])
                    except Exception:
                        continue
                    edges[0] |= ids - held
                    edges[1] |= held - ids
                    held = ids

            async def sampler():
                # Like the desktop client: send the held set every input tick, even when
                # nothing changed, because the playout schedule advances on these samples.
                dt = 1.0 / max(1, float(params.get("input_fps", params.get("fps", 60))))
                nxt = time.monotonic()
                while not run.done():
                    nxt += dt
                    await asyncio.sleep(max(0, nxt - time.monotonic()))
                    pressed, released = tuple(edges[0]), tuple(edges[1])
                    edges[0].clear(); edges[1].clear()
                    client.send_buttons(tuple(sorted(held)), pressed=pressed, released=released)
                    if pressed or released:
                        waiting[client._seq] = time.monotonic()

            async def video():
                drawn, dt = None, 1.0 / float(params.get("display_fps", params.get("fps", 60)))
                nxt = time.monotonic()
                while not run.done():
                    nxt += dt
                    await asyncio.sleep(max(0, nxt - time.monotonic()))
                    latest = client._playout.next_frame()
                    if latest and latest[0] is not drawn:
                        drawn = latest[0]
                        now = time.monotonic()
                        shown["frames"] += 1
                        shown["spec"] += bool(drawn.speculative)
                        for seq in [q for q in waiting if q <= drawn.input_seq]:
                            shown["lat"].append((now - waiting.pop(seq)) * 1000)
                        await ws.send(png(latest[1]))
                    if client.closed is not None and client.closed.is_set():
                        break

            async def stats():
                while not run.done():
                    await asyncio.sleep(1)
                    await ws.send(json.dumps({
                        "type": "stats", **client.stats.summary(),
                        "displayed_ms_p50": round(statistics.median(shown["lat"][-30:]), 1) if shown["lat"] else None,
                        "displayed_inputs": len(shown["lat"]),
                        "speculative_shown": shown["spec"], "frames_shown": shown["frames"]}))

            tasks = [asyncio.create_task(stats()), asyncio.create_task(inputs()), asyncio.create_task(sampler()), asyncio.create_task(video())]
            try:
                await asyncio.wait(tasks + [run], timeout=MAX_SECONDS, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for t in tasks + [run]:
                    t.cancel()
                await client.close("web")
    finally:
        sessions -= 1
        await ws.close()


async def main(args):
    async with websockets.serve(lambda ws: play(ws, args), args.host, args.port, max_size=2**16):
        print(f"gateway on {args.host}:{args.port} modes={args.modes}", flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--modes", nargs="+", default=["opt=5281", "base=5282", "plain=5283"])
    a = p.parse_args()
    a.modes = {k: int(v) for k, v in (m.split("=") for m in a.modes)}
    asyncio.run(main(a))
