import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

base = Path(__file__).resolve().parent
groups = defaultdict(dict)
for branch in (base, base.with_name('pacman-latency-wide')):
    for line in (branch / 'results.jsonl').read_text().splitlines():
        row = json.loads(line)
        groups[row['profile'], row['rep']][row['depth']] = row

def quantile(xs, q=.5):
    return round(median(xs) if q == .5 else sorted(xs)[math.ceil(q * len(xs)) - 1], 1) if xs else None

rows = []
for (profile, rep), pair in groups.items():
    if set(pair) != {0, 2}:
        continue
    off, on = pair[0], pair[2]
    diffs = [y-x for x,y in zip(off['changes_by_order_ms'], on['changes_by_order_ms'])
             if x is not None and y is not None]
    rows.append(dict(profile=profile, repeat=rep, fps=off['fps'], added_rtt_ms=off['rtt'],
                     downlink_kbps=off['limit_kbps'], on_verified_turns=len(on['first_visible_ms']),
                     off_median_ms=quantile(off['first_visible_ms']), on_median_ms=quantile(on['first_visible_ms']),
                     off_p95_ms=quantile(off['first_visible_ms'], .95), on_p95_ms=quantile(on['first_visible_ms'], .95),
                     paired_median_change_ms=quantile(diffs),
                     visible_preview_first=on['spec_first'],
                     visible_preview_median_ms=quantile(on['spec_visible_ms']),
                     off_fps=round(off['presented_fps'], 1), on_fps=round(on['presented_fps'], 1),
                     off_kbps=round(off['kbps']), on_kbps=round(on['kbps'])))
with (base / 'summary.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
