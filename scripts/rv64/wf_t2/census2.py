#!/usr/bin/env python3
"""usage: census2.py <out dir with config.json> -> distinct class keys per kind, cache stats per block"""
import sys, json, re, collections
from pathlib import Path
out = Path(sys.argv[1]); cfg = json.loads((out / 'config.json').read_text())
run = Path(cfg['run']); run = run if run.exists() else Path(str(run).replace('-r1-', '-r2-'))
lines = (run / 'producer.stderr').read_text(errors='replace').splitlines()
blocks = []; cur = collections.defaultdict(list); cache = []
for l in lines:
    m = re.search(r'GPU_CLASS_CENSUS kind=(\S+) .*key=([0-9a-f]+)', l)
    if m:
        if m.group(1) == 'native_class' and cur.get('root'):
            blocks.append(cur); cur = collections.defaultdict(list)
        cur[m.group(1)].append(m.group(2)); continue
    m = re.search(r'GPU_RECURSION_NODE .*kind=(\d) binding_class=([0-9a-f]+)', l)
    if m: cur['built_binding_k' + m.group(1)].append(m.group(2)); continue
    if 'GPU_RECURSION_CLASS_CACHE block_nodes' in l: cache.append(l.split('GPU_RECURSION_CLASS_CACHE ')[1])
    m = re.search(r'GPU_RECURSION_INSTALL .*', l)
    if m: cur['install'].append(m.group(0))
if any(cur.values()): blocks.append(cur)
seen = collections.defaultdict(set); tot = collections.Counter()
for i, b in enumerate(blocks):
    row = []
    for k in sorted(b):
        if k == 'install': continue
        d = set(b[k]); n = len(d - seen[k]); tot[k] += len(b[k]); seen[k] |= d
        row.append(f"{k}:{len(b[k])}/{n}new")
    print(f"block{i}: " + " ".join(row))
print("TOTAL", dict(tot)); print("DISTINCT", {k: len(v) for k, v in seen.items()})
for c in cache: print("CACHE", c)
