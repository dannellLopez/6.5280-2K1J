"""Measure speculative preview sizes: bounding-box patches vs changed-block patches.

Drives a frame source along a seeded random input walk. At every `--stride`
ticks it snapshots the source, renders each depth-1 branch (and, with
`--depth 2`, each depth-2 child against its parent, as the server does), and
encodes every preview both ways. Nothing touches the network, so the numbers
isolate the patch encoder.

    python -m tools.preview_bytes --source stub --ticks 600
    python -m tools.preview_bytes --source mgba --rom roms/pacman.gba --ticks 600 --stride 2 --depth 2
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cloudpac.preview import apply_patch, encode_patch  # noqa: E402
from cloudpac.sources import make_source  # noqa: E402


def stats(values):
    if not values:
        return {"count": 0}
    ordered = sorted(values)
    return {
        "count": len(values), "mean": round(statistics.fmean(values), 1),
        "p50": ordered[len(ordered) // 2], "p95": ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))],
        "max": ordered[-1], "total": sum(values),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="stub", choices=["stub", "mgba"])
    p.add_argument("--rom")
    p.add_argument("--ticks", type=int, default=600, help="emulator ticks to walk")
    p.add_argument("--stride", type=int, default=2, help="ticks per displayed frame")
    p.add_argument("--depth", type=int, choices=[1, 2], default=1)
    p.add_argument("--quality", type=int, default=90)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--hold", type=int, default=12, help="mean ticks a random direction is held")
    p.add_argument("--warmup", type=int, default=0,
                   help="ticks to run before measuring, so an emulated ROM can leave its title screen")
    p.add_argument("--start-ticks", type=int, nargs="*", default=[120, 240, 360, 480],
                   help="warm-up ticks on which Start is pressed (ignored without --warmup)")
    p.add_argument("--json", help="write the result here")
    args = p.parse_args(argv)

    kwargs = {"rom": args.rom} if args.source == "mgba" else {}
    game = make_source(args.source, **kwargs)
    game.reset()
    labels = {b.label.casefold(): b.id for b in game.controls().buttons}
    branches = [(labels[name],) for name in ("up", "down", "left", "right")] + [()]
    rng = random.Random(args.seed)
    start = labels.get("start")
    for tick in range(1, args.warmup + 1):
        game.step([start] if start is not None and tick in args.start_ticks else [])
    held, left = (), 0
    box_sizes, block_sizes, chose_blocks, identical = [], [], 0, 0
    worst_error, apply_ms = 0, []
    started = time.perf_counter()
    try:
        for tick in range(args.ticks):
            if left <= 0:
                held, left = rng.choice(branches), max(1, int(rng.expovariate(1 / args.hold)))
            left -= 1
            if tick % args.stride == 0 and (args.warmup or tick > 60):  # skip the boot frames
                snapshot, base = game.snapshot(), game.render()
                for edge in branches:
                    for _ in range(args.stride):
                        game.step(edge)
                    child = game.render()
                    children = [(base, child)]
                    if args.depth == 2:
                        grand_snapshot = game.snapshot()
                        for second in branches:
                            for _ in range(args.stride):
                                game.step(second)
                            children.append((child, game.render()))
                            game.restore(grand_snapshot)
                    game.restore(snapshot)
                    for parent, future in children:
                        box = encode_patch(parent, future, args.quality)
                        if not box:
                            identical += 1
                            continue
                        blocks = encode_patch(parent, future, args.quality, blocks=True)
                        box_sizes.append(len(box))
                        block_sizes.append(len(blocks))
                        chose_blocks += blocks.startswith(b"\xff\xff")
                        t0 = time.perf_counter()
                        shown = apply_patch(parent, blocks)
                        apply_ms.append((time.perf_counter() - t0) * 1000)
                        worst_error = max(worst_error, int(abs(shown.astype(int) - future).max()))
            game.step(held)
    finally:
        game.close()

    result = {
        "source": args.source, "ticks": args.ticks, "stride": args.stride, "depth": args.depth,
        "quality": args.quality, "seed": args.seed, "identical_previews_skipped": identical,
        "bbox_bytes": stats(box_sizes), "block_bytes": stats(block_sizes),
        "block_format_chosen": f"{chose_blocks}/{len(block_sizes)}",
        "savings_pct": round(100 * (1 - sum(block_sizes) / sum(box_sizes)), 1) if box_sizes else None,
        "max_abs_pixel_error_vs_child": worst_error,
        "apply_ms_mean": round(statistics.fmean(apply_ms), 3) if apply_ms else None,
        "wall_s": round(time.perf_counter() - started, 1),
    }
    print(json.dumps(result, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
