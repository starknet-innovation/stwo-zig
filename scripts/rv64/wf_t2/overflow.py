#!/usr/bin/env python3
"""usage: overflow.py <train vectors> <test vectors> [R] : regenerate rungs from train (gen_rungs logic), report test overflow"""
import re, sys, collections, subprocess
EXACT = (0, 12)
def load(path):
    segs = collections.defaultdict(list); seen = set()
    for l in open(path):
        if 'RV64_CANON_VECTOR' not in l: continue
        key = l[l.index('RV64_CANON_VECTOR'):].strip()
        fam = re.search(r"family=(\w+)", l).group(1)
        vec = tuple(int(x) for x in re.search(r"vector=\{([^}]*)\}", l).group(1).split(","))
        segs[fam].append(vec)
    return segs
cost = lambda v: sum((1 << x) if x else 0 for i, x in enumerate(v) if i != 0)
def rungs_for(segs, R):
    table = {}
    for fam in ("cpu_first", "cpu_middle", "cpu_last", "cpu_single"):
        vs = sorted(set(segs.get(fam, [])), key=cost)
        if not vs: continue
        by_exact = collections.defaultdict(list)
        for v in vs: by_exact[tuple(v[i] for i in EXACT)].append(v)
        rungs = []
        for ex, group in sorted(by_exact.items()):
            n = len(group); k = max(1, min(R, n))
            for j in range(k):
                part = group[: round(n * (j + 1) / k)]
                rungs.append(tuple(max(v[c] for v in part) for c in range(len(group[0]))))
        rungs = sorted(set(rungs), key=cost)
        while len(rungs) > R:
            for i in range(len(rungs) - 1):
                a, b = rungs[i], rungs[i + 1]
                if all(a[e] == b[e] for e in EXACT):
                    rungs[i:i + 2] = [tuple(max(x, y) for x, y in zip(a, b))]; break
            else: break
        table[fam] = rungs
    return table
train, test = load(sys.argv[1]), load(sys.argv[2]); R = int(sys.argv[3]) if len(sys.argv) > 3 else 9
table = rungs_for(train, R)
for fam in sorted(set(train) | set(test)):
    rs = table.get(fam, []); over = 0; actual = padded = 0; used = set(); exact_miss = 0
    for v in test.get(fam, []):
        fit = [r for r in rs if all(r[i] == v[i] for i in EXACT) and all(r[c] >= v[c] for c in range(len(v)))]
        if not fit:
            over += 1
            if not any(all(r[i] == v[i] for i in EXACT) for r in rs): exact_miss += 1
            continue
        r = min(fit, key=cost); used.add(r); actual += cost(v); padded += cost(r)
    print(f"{fam}: train_segs={len(train.get(fam, []))} rungs={len(rs)} test_segs={len(test.get(fam, []))} overflow={over} (exact-key miss {exact_miss}) fitted_overhead_x={padded/actual if actual else 0:.3f} rungs_used={len(used)}")
