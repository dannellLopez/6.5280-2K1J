"""Client-side evaluation logs and repeatable experiment reports."""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
from pathlib import Path
import subprocess
import sys
import threading
import time


from . import DEFAULT_PLAYOUT_LEAD

def distribution(values):
    values = sorted(values)
    if not values:
        return None
    def percentile(p):
        return values[max(0, math.ceil(p * len(values)) - 1)]
    return {"count": len(values), "p50": percentile(.5), "p95": percentile(.95),
            "p99": percentile(.99), "max": values[-1]}


def correct_frame_bytes(events, wire, gui, decoded, presented):
    """Bandwidth spent per frame the client displayed correctly.

    Numerator: every FRAME byte the client received, confirmed frames and
    speculative previews alike, so wasted speculation is charged to the frames
    that were useful. Denominator, in a GUI run: presented frames that were
    correct. A confirmed frame is always correct. A speculative frame is correct
    when the server later confirmed the same tick with the same input sequence,
    meaning the input it assumed is the one the server applied. Headless runs
    never display previews, so the denominator is the decoded confirmed frames.
    """
    confirmed = {(e.get('tick'), e.get('input_seq')) for e in decoded}
    if gui:
        correct = sum(not e.get('speculative') or (e.get('tick'), e.get('input_seq')) in confirmed
                      for e in presented)
        basis = 'presented'
    else:
        correct, basis = len(decoded), 'decoded'
    total = sum(e.get('bytes', 0) for e in wire)
    previews = [e.get('bytes', 0) for e in wire if e.get('speculative')]
    return {
        'wire_bytes_total': total,
        'wire_bytes_confirmed': total - sum(previews),
        'wire_bytes_preview': sum(previews),
        'preview_frames_received': len(previews),
        'preview_bytes_mean': sum(previews) / len(previews) if previews else None,
        'preview_bytes_p50': distribution(previews)['p50'] if previews else None,
        'correct_frames_displayed': correct,
        'correct_frame_basis': basis,
        'bytes_per_correct_frame_displayed': total / correct if correct else None,
    }


def summarize(events):
    inputs, received, presented = {}, [], []
    input_ticks = []
    start = next(e for e in events if e['event'] == 'session')
    gui = start['metadata']['mode'] == 'gui'
    end = next((e for e in reversed(events) if e['event'] == 'end'), events[-1])
    for event in events:
        kind = event['event']
        if kind == 'input':
            inputs[event['seq']] = {"time": event['t'], "status": 'unconfirmed',
                                    "buttons": event.get('buttons', [])}
        elif kind == 'input_status' and event['seq'] in inputs:
            inputs[event['seq']]['status'] = event['status']
        elif kind == 'input_tick':
            input_ticks.append(event)
            if event.get('seq') in inputs and not event.get('reused'):
                inputs[event['seq']]['status'] = 'applied'
        elif kind == 'preview_ready' or (kind == 'presented' and event.get('speculative')):
            if kind == 'presented':
                presented.append(event)
            item = inputs.get(event['input_seq'])
            if item is not None:
                metric = 'preview_ready' if kind == 'preview_ready' else 'preview_presented'
                item.setdefault(metric, max(0, (event['t'] - item['time']) * 1000))
                if kind == 'preview_ready':
                    item['preview_tick'] = event.get('tick')
                    item['preview_base_tick'] = event.get('base_tick')
                    item['preview_age_ms'] = event.get('preview_age_ms')
        elif kind in ('decoded', 'presented'):
            if kind == 'decoded':
                received.append(event)
            else:
                presented.append(event)
            item = inputs.get(event['input_seq'])
            if item is not None:
                item.setdefault(kind, max(0, (event['t'] - item['time']) * 1000))
    duration = max(0, end['t'] - start['t'])
    intervals = [(b['t'] - a['t']) * 1000 for a, b in zip(presented, presented[1:])]
    # Include a frozen final frame in stall time, even without a subsequent frame.
    gaps = intervals + ([(end['t'] - presented[-1]['t']) * 1000] if presented else [])
    threshold = 100.0
    wire = [e for e in events if e['event'] == 'received']
    attempts = {}
    windows = {}
    for event in events:
        if event['event'] == 'preview_attempt':
            attempts.setdefault(event['seq'], []).append(event)
        elif event['event'] == 'preview_window_closed':
            windows[event['input_seq']] = event
    preview_inputs = []
    for seq, item in sorted(inputs.items()):
        window = windows.get(seq)
        input_attempts = attempts.get(seq, [])
        ready = 'preview_ready' in item
        outcome = ('ready' if ready else window['reason'] if window else
                   input_attempts[-1]['reason'] if input_attempts else 'no_preview_attempt')
        preview_inputs.append({
            'seq': seq, 'buttons': item['buttons'], 'outcome': outcome,
            'input_to_preview_ready_ms': item.get('preview_ready'),
            'last_attempt': input_attempts[-1]['reason'] if input_attempts else None,
            'candidate_seen': True if ready else window.get('candidate_seen') if window else None,
            'candidate_tick': item.get('preview_tick') if ready else window.get('candidate_tick') if window else None,
            'candidate_age_ms': item.get('preview_age_ms') if ready else window.get('candidate_age_ms') if window else None,
        })
    # A hit is an input whose exact preview was ready. Inputs that change the held
    # buttons are the informative ones; repeating the same hold is easy to predict.
    changed = [row for previous, row in zip([None, *preview_inputs], preview_inputs)
               if previous is None or row['buttons'] != previous['buttons']]
    hits = sum(row['outcome'] == 'ready' for row in preview_inputs)
    change_hits = sum(row['outcome'] == 'ready' for row in changed)
    stride = start['metadata'].get('server', {}).get('frame_stride', 1)
    boundaries = [event for event in input_ticks if event['tick'] % stride == 0]
    preview_outcomes = {}
    for item in preview_inputs:
        preview_outcomes[item['outcome']] = preview_outcomes.get(item['outcome'], 0) + 1
    preview_to_decode = [i['decoded'] - i['preview_ready'] for i in inputs.values()
                         if 'preview_ready' in i and 'decoded' in i]
    preview_to_present = [i['presented'] - i['preview_presented'] for i in inputs.values()
                          if 'preview_presented' in i and 'presented' in i]
    for row in preview_inputs:
        item = inputs[row['seq']]
        row['input_to_confirmed_decode_ms'] = item.get('decoded')
        row['input_to_confirmed_presentation_ms'] = item.get('presented')
        row['preview_ready_ahead_of_decode_ms'] = (
            item['decoded'] - item['preview_ready']
            if 'decoded' in item and 'preview_ready' in item else None)
        row['preview_presentation_ahead_of_confirmed_ms'] = (
            item['presented'] - item['preview_presented']
            if 'presented' in item and 'preview_presented' in item else None)
    bytes_per_correct = correct_frame_bytes(events, wire, gui, received, presented)
    return {
        'schema': 1, 'metadata': start['metadata'], 'duration_s': duration,
        'measurement': 'software_input_to_presentation' if start['metadata']['mode'] == 'gui' else 'input_to_decode_only',
        'inputs': len(inputs),
        'inputs_decoded': sum('decoded' in i for i in inputs.values()),
        'inputs_presented': sum('presented' in i for i in inputs.values()),
        'inputs_superseded_before_step': sum(i['status'] == 'superseded' for i in inputs.values()),
        'inputs_applied_without_presentation': sum(i['status'] == 'applied' and 'presented' not in i for i in inputs.values()) if gui else None,
        'inputs_applied_without_decode': sum(i['status'] == 'applied' and 'decoded' not in i for i in inputs.values()),
        'inputs_unconfirmed': sum(i['status'] == 'unconfirmed' and 'decoded' not in i for i in inputs.values()),
        'client_input_samples': len(inputs),
        'display_opportunities': len(boundaries),
        'display_opportunities_reusing_sample': sum(bool(e.get('reused')) for e in boundaries),
        'server_input_ticks': len(input_ticks),
        'server_input_ticks_reusing_sample': sum(bool(i.get('reused')) for i in input_ticks),
        'server_input_reuse_pct': (100.0 * sum(bool(i.get('reused')) for i in input_ticks) / len(input_ticks)
                                   if input_ticks else None),
        'client_samples_per_server_tick': len(inputs) / len(input_ticks) if input_ticks else None,
        'input_to_preview_ready_ms': distribution([i['preview_ready'] for i in inputs.values() if 'preview_ready' in i]),
        'input_to_preview_presentation_ms': distribution([i['preview_presented'] for i in inputs.values() if 'preview_presented' in i]),
        'preview_input_outcomes': preview_outcomes,
        'predictor': start['metadata'].get('server', {}).get('predictor'),
        'preview_hit_rate': hits / len(preview_inputs) if preview_inputs else None,
        'preview_hit_rate_on_changes': change_hits / len(changed) if changed else None,
        'preview_hits': hits, 'preview_inputs_changed': len(changed),
        'preview_per_input': preview_inputs,
        'preview_ready_ahead_of_confirmed_decode_ms': distribution(preview_to_decode),
        'preview_presentation_ahead_of_confirmed_ms': distribution(preview_to_present),
        'input_to_decode_ms': distribution([i['decoded'] for i in inputs.values() if 'decoded' in i]),
        'input_to_presentation_ms': distribution([i['presented'] for i in inputs.values() if 'presented' in i]),
        'received_frames': len(wire), 'decoded_frames': len(received), 'presented_frames': len(presented),
        'decoded_fps': len(received) / duration if duration else 0,
        'presented_fps': (len(presented) / duration if duration else 0) if gui else None,
        'application_kbit_s': sum(e['bytes'] for e in wire) * 8 / 1000 / duration if duration else 0,
        **bytes_per_correct,
        'presentation_interval_ms': distribution(intervals),
        'decode_time_ms': distribution([e['decode_ms'] for e in received]),
        'stall_threshold_ms': threshold,
        'stall_count': sum(g > threshold for g in gaps) if gui else None,
        'stall_excess_ms': sum(max(0, g - threshold) for g in gaps) if gui else None,
        'first_presentation_ms': (presented[0]['t'] - start['t']) * 1000 if presented else None,
        'complete': end['event'] == 'end',
        'end_reason': end.get('reason'),
    }


def code_version():
    root = Path(__file__).resolve().parent.parent
    try:
        revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root, capture_output=True,
                                  text=True, check=True, timeout=3).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain'], cwd=root, capture_output=True,
                               text=True, check=True, timeout=3).stdout
        return {'revision': revision, 'dirty': bool(dirty)}
    except (OSError, subprocess.SubprocessError):
        return None


class Evaluation:
    """Serializes GUI/network-thread events using the client's monotonic clock."""
    def __init__(self, path, metadata):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Never overwrite an earlier experimental run.
        self.file = self.path.open('x')
        self.lock = threading.RLock()
        self.origin = time.monotonic()
        self.closed = False
        self.last_presented = None
        self.emit('session', stamp=self.origin, metadata={**metadata, 'python': platform.python_version(),
                                      'platform': platform.platform(), 'code': code_version()})

    def emit(self, event, *, stamp=None, **fields):
        with self.lock:
            if self.closed:
                return
            self.file.write(json.dumps({'event': event, 't': (time.monotonic() if stamp is None else stamp) - self.origin,
                                        **fields}) + '\n')

    def present(self, header, rgb=None):
        with self.lock:
            identity = (header.tick, header.branch_id if header.speculative else 0)
            if identity != self.last_presented:
                self.last_presented = identity
                self.emit('presented', tick=header.tick, input_seq=header.input_seq,
                          speculative=header.speculative, base_tick=header.base_tick)

    def close(self, reason='closed'):
        with self.lock:
            if self.closed:
                return
            self.emit('end', reason=reason)
            self.closed = True
            self.file.close()
        summary = summarize(read_events(self.path))
        self.path.with_suffix('.summary.json').write_text(json.dumps(summary, indent=2) + '\n')


def read_events(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    report = sub.add_parser('report', help='summarize logs into JSON and a per-run CSV')
    report.add_argument('logs', nargs='+')
    report.add_argument('--output', default='captures/report')
    run = sub.add_parser('run', help='repeat client sessions against an already running server')
    run.add_argument('--host', default='127.0.0.1')
    run.add_argument('--port', type=int, default=5280)
    run.add_argument('--runs', type=int, default=5)
    run.add_argument('--duration', type=float, default=30)
    run.add_argument('--replay', required=True)
    run.add_argument('--output', required=True, help='new directory for this experiment')
    run.add_argument('--label', default='unspecified')
    run.add_argument('--display-fps', type=float)
    run.add_argument('--playout-lead', type=int, choices=range(1, 9), default=DEFAULT_PLAYOUT_LEAD)
    run.add_argument('--windowed', action='store_true', help='measure presentation; otherwise decode-only headless')
    args = parser.parse_args()
    if args.command == 'run':
        if args.runs < 1 or args.duration <= 0:
            parser.error('runs and duration must be positive')
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=False)
        for index in range(args.runs):
            cmd = [sys.executable, '-m', 'cloudpac.client', '--host', args.host, '--port', str(args.port),
                   '--duration', str(args.duration), '--replay', args.replay,
                   '--evaluation', str(output / f'run-{index:03}.jsonl'), '--run-label', args.label,
                   '--windowed' if args.windowed else '--headless']
            cmd.extend(["--playout-lead", str(args.playout_lead)])
            if args.display_fps is not None:
                cmd.extend(["--display-fps", str(args.display_fps)])
            subprocess.run(cmd, check=True)
        paths = sorted(output.glob('*.jsonl'))
        prefix = output / 'report'
    else:
        paths, prefix = args.logs, Path(args.output)
    summaries = [{'log': str(path), **summarize(read_events(path))} for path in paths]
    prefix.parent.mkdir(parents=True, exist_ok=True)
    prefix.with_suffix('.json').write_text(json.dumps(summaries, indent=2) + '\n')
    rows = []
    for summary in summaries:
        row = {k: v for k, v in summary.items() if not isinstance(v, dict)}
        for metric in ('input_to_decode_ms', 'input_to_presentation_ms', 'presentation_interval_ms'):
            for key, value in (summary[metric] or {}).items():
                row[f'{metric}_{key}'] = value
        rows.append(row)
    columns = sorted({key for row in rows for key in row})
    with prefix.with_suffix('.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f'Reports: {prefix.with_suffix(".json")} and {prefix.with_suffix(".csv")}')


if __name__ == '__main__':
    main()
