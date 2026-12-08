import sys, json, re, collections
from pathlib import Path
seen = collections.defaultdict(set); tot = collections.Counter(); nblocks = 0
for o in sys.argv[1:]:
    cfg = json.loads((Path(o) / 'config.json').read_text()); run = Path(cfg['run'].replace('-r1-', '-r2-'))
    lines = (run / 'producer.stderr').read_text(errors='replace').splitlines()
    nat_blocks = 0; prev_root = True; per = collections.defaultdict(list); cut = len(cfg['argv'][cfg['argv'].index('daemon') + 1:cfg['argv'].index('--stream')])
    roots = 0
    for l in lines:
        m = re.search(r'GPU_CLASS_CENSUS kind=(\S+) .*key=([0-9a-f]+)', l)
        if not m: continue
        if roots >= cut: break  # cold pass only
        seen[m.group(1)].add(m.group(2)); tot[m.group(1)] += 1
        if m.group(1) == 'root': roots += 1
    nblocks += roots
print('cold-pass blocks', nblocks, 'TOTAL', dict(tot), 'DISTINCT', {k: len(v) for k, v in seen.items()})
