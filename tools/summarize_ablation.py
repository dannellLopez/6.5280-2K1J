"""Print the ablation tables from the sweeps `tools/run_ablation.sh` wrote.

    python -m tools.summarize_ablation captures/ablation
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

COLUMNS = [
    ("preview_hit_rate_on_changes", "hit rate on changes", "{:.2f}"),
    ("preview_frames_received", "previews received", "{:.0f}"),
    ("preview_bytes_mean", "mean preview bytes", "{:.0f}"),
    ("bytes_per_correct_frame_displayed", "bytes / correct frame", "{:.0f}"),
    ("input_to_flip_p50_ms", "input-to-flip p50 ms", "{:.0f}"),
    ("input_to_flip_p95_ms", "input-to-flip p95 ms", "{:.0f}"),
]


def mean_sd(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None]
    if not values:
        return None
    return statistics.fmean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def main(root):
    sweeps = {p.parent.name: json.loads(p.read_text()) for p in sorted(Path(root).glob("*/results.json"))}
    if not sweeps:
        raise SystemExit(f"no results.json under {root}")
    print("| Sweep | depth | runs | " + " | ".join(label for _, label, _ in COLUMNS) + " |")
    print("|---|---|---|" + "---|" * len(COLUMNS))
    for name, rows in sweeps.items():
        for depth in sorted({r["depth"] for r in rows}):
            group = [r for r in rows if r["depth"] == depth]
            cells = []
            for key, _, fmt in COLUMNS:
                stat = mean_sd(group, key)
                cells.append("n/a" if stat is None else f"{fmt.format(stat[0])} ± {fmt.format(stat[1])}")
            print(f"| {name} | {depth} | {len(group)} | " + " | ".join(cells) + " |")
    first = next(iter(sweeps.values()))[0]
    print(f"\nTarget RTT {first['target_rtt_ms']} ms (measured {first['measured_rtt_ms']:.1f} ms), "
          f"downlink {first['downlink_kbps']} kbit/s. Mean ± sd over repeats. "
          "depth 0 is the no-speculation baseline in every sweep.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "captures/ablation")
