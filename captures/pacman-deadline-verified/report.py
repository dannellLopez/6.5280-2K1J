import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

OUT = Path(__file__).resolve().parent
START, END = 1.0, 5.0


def ms_stats(values):
    if not values:
        return None, None
    vals = sorted(values)
    return round(median(vals) * 1000, 1), round(vals[math.ceil(.95 * len(vals)) - 1] * 1000, 1)


def examine(path):
    by_kind = defaultdict(list)
    for line in path.read_text().splitlines():
        e = json.loads(line)
        by_kind[e['event']].append(e)
    assert by_kind['session'][0]['metadata']['display_driver'] == 'dummy'
    assert by_kind['end'][0]['reason'] == 'duration'
    frames = lambda kind: [e for e in by_kind[kind] if START <= e['t'] < END]
    span = END - START
    presented = frames('presented')
    presented_ticks = {e['tick'] for e in presented}

    # The exact input sequence must be carried by the decoded or displayed frame.
    decoded_by_seq = {}
    first_flip, confirmed_flip = {}, {}
    for e in by_kind['decoded']:
        decoded_by_seq.setdefault(e['input_seq'], e)
    for e in by_kind['presented']:
        first_flip.setdefault(e['input_seq'], e)
        if not e['speculative']:
            confirmed_flip.setdefault(e['input_seq'], e)
    by_tick = {e['tick']: e['t'] for e in by_kind['decoded']}

    changes = []
    held = []
    for event in by_kind['input']:
        if event['buttons'] != held:
            changes.append(event)
        held = event['buttons']

    ready = frames('preview_ready')
    decodes = frames('decoded')
    targets = {e['seq']: e['target_tick'] for e in by_kind['input'] if e.get('target_tick')}
    statuses = by_kind['input_status']
    row = {
        'addressed_samples': len(targets),
        'applied_at_requested_tick': sum(e['status'] == 'applied' and targets.get(e['seq']) == e['tick']
                                         for e in statuses),
        'retimed_samples': sum(e['status'] == 'retimed' for e in statuses),
        'run': path.stem,
        'preview_ready_count': len(ready),
        'preview_received_count': len(frames('preview_path_received')),
        'mean_confirmed_frame_kbps': round(
            sum(e['bytes'] for e in frames('received') if not e['speculative']) * 8 / (span * 1000), 1),
        'mean_preview_frame_kbps': round(
            sum(e['bytes'] for e in frames('received') if e['speculative']) * 8 / (span * 1000), 1),
        'flip_fps': len(frames('flip')) / span,
        'unique_presented_ticks_fps': len(presented_ticks) / span,
        'presented_frame_events_fps': len(presented) / span,
        'confirmed_decode_fps': len(frames('decoded')) / span,
        'confirmed_presented_events_fps': sum(not e['speculative'] for e in presented) / span,
        'speculative_presented_events_fps': sum(e['speculative'] for e in presented) / span,
        'confirmed_decoded_ticks_not_presented_as_confirmed': len(
            {e['tick'] for e in frames('decoded')}
            - {e['tick'] for e in by_kind['presented'] if not e['speculative']}
        ),
        'regressions': sum(b['tick'] < a['tick'] for a, b in zip(presented, presented[1:])),
    }

    for label, inputs in (('samples', frames('input')), ('changes', changes)):
        first = [first_flip[e['seq']]['t'] - e['t'] for e in inputs if e['seq'] in first_flip]
        decode = [decoded_by_seq[e['seq']]['t'] - e['t'] for e in inputs if e['seq'] in decoded_by_seq]
        fallback = [confirmed_flip[e['seq']] for e in inputs
                    if e['seq'] in confirmed_flip and not first_flip[e['seq']]['speculative']]
        fallback_wait = [e['t'] - by_tick[e['tick']] for e in fallback]
        fallback_missing = sum(e['seq'] in decoded_by_seq and e['seq'] not in first_flip for e in inputs)
        row.update({
            f'{label}_count': len(inputs), f'{label}_displayed_exact': len(first),
            f'{label}_first_speculative': sum(first_flip[e['seq']]['speculative']
                                              for e in inputs if e['seq'] in first_flip),
            f'{label}_decoded_without_exact_display': fallback_missing,
            f'{label}_first_flip_p50_ms': ms_stats(first)[0],
            f'{label}_first_flip_p95_ms': ms_stats(first)[1],
            f'{label}_decode_p50_ms': ms_stats(decode)[0],
            f'{label}_decode_p95_ms': ms_stats(decode)[1],
            f'{label}_fallback_count': len(fallback),
            f'{label}_fallback_decode_to_flip_p50_ms': ms_stats(fallback_wait)[0],
            f'{label}_fallback_decode_to_flip_p95_ms': ms_stats(fallback_wait)[1],
        })
    return row


rows = [examine(path) for path in sorted(OUT.glob('r*-f*-d*-r*.jsonl')) if path.with_suffix('.summary.json').is_file()]
with (OUT / 'summary.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
for r in rows:
    print(r['run'], 'flip', r['flip_fps'], 'unique', r['unique_presented_ticks_fps'],
          'preview ready', r['preview_ready_count'], 'preview flips FPS', r['speculative_presented_events_fps'],
          'decoded', r['confirmed_decode_fps'], 'changes exact/spec-first',
          r['changes_displayed_exact'], r['changes_first_speculative'],
          'change flip p50/p95', r['changes_first_flip_p50_ms'], r['changes_first_flip_p95_ms'],
          'fallback wait p50/p95', r['changes_fallback_decode_to_flip_p50_ms'],
          r['changes_fallback_decode_to_flip_p95_ms'])
