import csv
import json
import math
from pathlib import Path
from statistics import median, mean

folder = Path(__file__).resolve().parent
rows = [json.loads(line) for line in (folder / 'results.jsonl').read_text().splitlines()]
baselines = {(r['profile'], r['rep']): r for r in rows if r['depth'] == 0}
out = []
for profile in ('near', 'slack', 'tight'):
    for depth in range(4):
        runs = [r for r in rows if r['profile'] == profile and r['depth'] == depth]
        if not runs:
            continue
        times = sorted(t for r in runs for t in r['first_visible_ms'])
        paired = [
            result - baseline for r in runs
            if (profile, r['rep']) in baselines
            for result, baseline in zip(r['changes_by_order_ms'],
                                        baselines[profile, r['rep']]['changes_by_order_ms'])
            if result is not None and baseline is not None
        ]
        out.append(dict(profile=profile, nominal_fps=runs[0]['fps'], added_rtt_ms=runs[0]['rtt'],
                        downlink_kbps=runs[0]['limit_kbps'], server_depth=depth, runs=len(runs),
                        visible_median_ms=round(median(times),1) if times else None,
                        visible_p95_ms=round(times[math.ceil(.95*len(times))-1],1) if times else None,
                        matched_turn_delta_ms=round(median(paired),1) if paired else None,
                        scored_turns=len(times), total_turns=sum(r['changes'] for r in runs),
                        previews_received=sum(r['previews'] for r in runs),
                        preview_first_turns=sum(r['spec_first'] for r in runs),
                        mean_frame_kbps=round(mean(r['kbps'] for r in runs),1)))
with (folder / 'summary.csv').open('w', newline='') as f:
    c = csv.DictWriter(f, fieldnames=list(out[0]))
    c.writeheader()
    c.writerows(out)
