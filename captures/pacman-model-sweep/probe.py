import json
from pathlib import Path
from collections import Counter
from statistics import median
from cloudpac.preview import encode_patch
from cloudpac.protocol import FrameHeader, pack_frame

p = Path(__file__).resolve().parent
n = {'__file__': str(p / 'run.py')}
exec((p / 'run.py').read_text().split("if sys.argv[1] == 'window':")[0], n)
events = [json.loads(l) for l in (p / 'near-d0-r0.jsonl').read_text().splitlines()]
g = n['game']()
results = []
try:
    for e in (e for e in events if e['event'] == 'input_tick'):
        g.step(e['step_buttons'])
        if not (660 <= e['tick'] <= 850 and e['tick'] % 6 == 0 and e['held'] in ([16], [32])):
            continue
        root = g.snapshot()
        image = g.render()
        held = e['held']
        alt = [16 if held == [32] else 32]
        for stride in (2, 3):
            variants = []
            for action in (held, alt):
                g.restore(root)
                frames = []
                for i in range(1, stride * 3 + 1):
                    g.step(held if i < stride else action)
                    if i % stride == 0:
                        frames.append(g.render())
                variants.append(frames)
            first = None
            patch_bytes = []
            prev = image
            for depth, (same, alternate) in enumerate(zip(*variants), 1):
                header = FrameHeader(e['tick'] + stride * depth, e['tick'], e['seq'], 0, 100, 1, 1)
                patch_bytes.append(len(pack_frame(header, encode_patch(prev, alternate, 90))))
                prev = alternate
                if first is None and (n['pixels'](same) ^ n['pixels'](alternate)).bit_count() >= 4:
                    first = depth
            results.append(dict(stride=stride, base_tick=e['tick'], first_visible_depth=first,
                                patch_bytes=patch_bytes))
        g.restore(root)
finally:
    g.close()
(p / 'offline-horizon.json').write_text(json.dumps(results, indent=2) + '\n')
for stride in (2, 3):
    rows = [x for x in results if x['stride'] == stride]
    depth = Counter(r['first_visible_depth'] for r in rows)
    by_depth = [median(sum(r['patch_bytes'][:d]) for r in rows) for d in (1, 2, 3)]
    print(stride, dict(depth), by_depth)
