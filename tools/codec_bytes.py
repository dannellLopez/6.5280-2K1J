"""Compare video codecs on real frames: size, speed and exactness.

Drives a frame source along a seeded random input walk and, for every displayed
frame, encodes it with each codec, decodes it with a separate decoder, and
records bytes, encode and decode time, and the largest pixel error.

    pixel-exact  encode_pixel_exact: lossless zlib per frame (the mGBA default)
    palette      StreamCodec(palette=True): lossless palette I-frames, XOR P-frames
    dct          StreamCodec(palette=False): lossy DCT I/P frames at --quality

    python -m tools.codec_bytes --source mgba --rom roms/pacman.gba --warmup 600 --frames 400
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cloudpac.codec import StreamCodec, decode_frame, encode_pixel_exact  # noqa: E402
from cloudpac.sources import make_source  # noqa: E402

KINDS = {1: "dct-intra", 2: "dct-inter", 3: "dct-intra", 4: "dct-inter", 5: "pixel-exact",
         6: "palette-intra", 7: "palette-inter"}


def frames(source, args):
    game = make_source(source, **({"rom": args.rom} if source == "mgba" else {}))
    game.reset()
    labels = {b.label.casefold(): b.id for b in game.controls().buttons}
    start = labels.get("start")
    for tick in range(1, args.warmup + 1):
        game.step([start] if start is not None and tick in args.start_ticks else [])
    branches = [(labels[n],) for n in ("up", "down", "left", "right")] + [()]
    rng, held, left = random.Random(args.seed), (), 0
    out = []
    try:
        for tick in range(args.frames * args.stride):
            if left <= 0:
                held, left = rng.choice(branches), max(1, int(rng.expovariate(1 / args.hold)))
            left -= 1
            game.step(held)
            if (tick + 1) % args.stride == 0:
                out.append(game.render().copy())
    finally:
        game.close()
    return out


def stats(values):
    ordered = sorted(values)
    return {"mean": round(statistics.fmean(ordered), 1), "p50": ordered[len(ordered) // 2],
            "p95": ordered[min(len(ordered) - 1, int(len(ordered) * .95))], "max": ordered[-1]}


def run(name, images, quality):
    if name == "pixel-exact":
        encode, decode = (lambda im: encode_pixel_exact(im)), decode_frame
        closers = []
    else:
        enc = StreamCodec(palette=(name == "palette"))
        dec = StreamCodec(palette=(name == "palette"))
        encode, decode = (lambda im: enc.encode(im, quality)), dec.decode
        closers = [enc.close, dec.close]
    sizes, enc_ms, dec_ms, err, kinds = [], [], [], 0, {}
    for image in images:
        t0 = time.perf_counter()
        data = encode(image)
        t1 = time.perf_counter()
        shown = decode(data)
        t2 = time.perf_counter()
        sizes.append(len(data))
        enc_ms.append((t1 - t0) * 1000)
        dec_ms.append((t2 - t1) * 1000)
        err = max(err, int(np.abs(shown.astype(int) - image).max()))
        kind = KINDS.get(data[4], f"v{data[4]}")
        kinds.setdefault(kind, []).append(len(data))
    for close in closers:
        close()
    return {"codec": name, "frames": len(images), "bytes": stats(sizes), "total_bytes": sum(sizes),
            "encode_ms": stats(enc_ms), "decode_ms": stats(dec_ms), "max_abs_error": err,
            "lossless": err == 0,
            "by_kind": {k: {"count": len(v), "mean_bytes": round(statistics.fmean(v))} for k, v in kinds.items()}}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="stub", choices=["stub", "mgba"])
    p.add_argument("--rom")
    p.add_argument("--frames", type=int, default=400, help="displayed frames to encode")
    p.add_argument("--stride", type=int, default=3, help="ticks per displayed frame")
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--start-ticks", type=int, nargs="*", default=[120, 240, 360, 480])
    p.add_argument("--quality", type=int, default=90)
    p.add_argument("--hold", type=int, default=12)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--json")
    args = p.parse_args(argv)
    images = frames(args.source, args)
    colors = max(len(np.unique(im.reshape(-1, 3), axis=0)) for im in images)
    results = [run(name, images, args.quality) for name in ("pixel-exact", "palette", "dct")]
    out = {"source": args.source, "frames": len(images), "stride": args.stride,
           "quality": args.quality, "max_colors_in_a_frame": colors, "results": results}
    print(json.dumps(out, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
