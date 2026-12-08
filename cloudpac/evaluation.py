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


def distribution(values):
    values = sorted(values)
    if not values:
        return None
    def percentile(p):
        return values[max(0, math.ceil(p * len(values)) - 1)]
    return {"count": len(values), "p50": percentile(.5), "p95": percentile(.95),
            "p99": percentile(.99), "max": values[-1]}


def summarize(events):
    inputs, received, presented = {}, [], []
    start = next(e for e in events if e['event'] == 'session')
    gui = start['metadata']['mode'] == 'gui'
    end = next((e for e in reversed(events) if e['event'] == 'end'), events[-1])
    for event in events:
        kind = event['event']
        if kind == 'input':
            inputs[event['seq']] = {"time": event['t'], "status": 'unconfirmed'}
        elif kind == 'input_status' and event['seq'] in inputs:
            inputs[event['seq']]['status'] = event['status']
        elif kind == 'preview_ready' or (kind == 'presented' and event.get('speculative')):
            if kind == 'presented':
                presented.append(event)
            item = inputs.get(event['input_seq'])
            if item is not None:
                metric = 'preview_ready' if kind == 'preview_ready' else 'preview_presented'
                item.setdefault(metric, max(0, (event['t'] - item['time']) * 1000))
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
        'input_to_preview_ready_ms': distribution([i['preview_ready'] for i in inputs.values() if 'preview_ready' in i]),
        'input_to_preview_presentation_ms': distribution([i['preview_presented'] for i in inputs.values() if 'preview_presented' in i]),
        'input_to_decode_ms': distribution([i['decoded'] for i in inputs.values() if 'decoded' in i]),
        'input_to_presentation_ms': distribution([i['presented'] for i in inputs.values() if 'presented' in i]),
        'received_frames': len(wire), 'decoded_frames': len(received), 'presented_frames': len(presented),
        'decoded_fps': len(received) / duration if duration else 0,
        'presented_fps': (len(presented) / duration if duration else 0) if gui else None,
        'application_kbit_s': sum(e['bytes'] for e in wire) * 8 / 1000 / duration if duration else 0,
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
            identity = (header.tick, header.branch_id)
            if identity != self.last_presented:
                self.last_presented = identity
                self.emit('presented', tick=header.tick, input_seq=header.input_seq,
                          speculative=header.speculative)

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
