#!/usr/bin/env python3
"""wf-admission RULE CHANGE (opt-in copy; the /workspace/m3 harness is unmodified).

Live measurement with a persisted recursion class store (STWO_RV64_CLASS_STORE).
The unmodified harness forbids prewarming / preinstalled blocks. A class store
loaded at service start is a form of prewarm: classes built by an EARLIER
process (from other blocks, or - labelled best case - from these blocks) are
restored into the build-once cache before the first ticket. This script makes
that explicit:

  * it runs the unmodified `bench15 live --prepare-only` for the exact daemon
    argv, adds only `--env STWO_RV64_CLASS_STORE=<dir>` (and, with --write,
    `STWO_RV64_CLASS_STORE_WRITE=1`), optionally `--repeat 2` (cold+warm),
  * validates with the harness's own `accepted_run` (repeat 1: unchanged;
    repeat 2: the same 8 relaxations as wf_t2/repeat_live.py),
  * records a `class_store` section in live.json: store dir, provenance (which
    blocks populated it, from which runs), record count and bytes, the
    service-start load line, and per-block hits / store_hits / misses.
  * with --write it appends this run's blocks to <store>/PROVENANCE.json.

usage: store_live.py <assets> <out> <svc> "<blocks>" --store DIR [--write]
                     [--repeat 1|2] [--label TEXT] [--env K=V ...]
"""
import argparse, hashlib, json, os, re, subprocess, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('assets'); ap.add_argument('out'); ap.add_argument('svc'); ap.add_argument('blocks')
ap.add_argument('--store', required=True)
ap.add_argument('--write', action='store_true')
ap.add_argument('--repeat', type=int, default=1, choices=(1, 2))
ap.add_argument('--label', default='')
args, extra = ap.parse_known_args()
assets, out, svc = args.assets, Path(args.out), args.svc
blocks = [int(b) for b in args.blocks.split()]
store = Path(args.store)
store.mkdir(parents=True, exist_ok=True)
extra = list(extra) + ['--env', f'STWO_RV64_CLASS_STORE={store}']
if args.write:
    extra += ['--env', 'STWO_RV64_CLASS_STORE_WRITE=1']
if not any('STWO_RV64_RECURSION_CLASS_CACHE=' in e for e in extra):
    extra += ['--env', 'STWO_RV64_RECURSION_CLASS_CACHE=1']

ROOT = Path('/workspace/m3/src/roster')
m3 = f'/workspace/m3/runs/{svc}/service'
env = dict(os.environ, RV64_M3_ROOT=m3)


def listing():
    files = sorted(p for p in store.rglob('*') if p.is_file() and p.suffix in ('.rec', '.bin'))
    h = hashlib.sha256()
    total = 0
    for p in files:
        st = p.stat(); total += st.st_size
        h.update(f'{p.relative_to(store)}:{st.st_size}\n'.encode())
    return dict(records=sum(p.suffix == '.rec' for p in files), bytes=total, listing_sha256=h.hexdigest())


before = listing()
subprocess.run([sys.executable, 'scripts/rv64_m8_bench15.py', 'live', '--assets', assets, '--preset', '/root/ref-preset.json',
                '--workload', '/root/ref-census.json', '--guest-execution', 'cuda', '--device-cap-bytes', '96636764160',
                '--receiver-workers', '12', '--quiet-mode', 'diagnostic', '--blocks', *map(str, blocks), '--out', str(out),
                '--prepare-only', *extra], cwd=ROOT, env=env, check=True, stdout=subprocess.DEVNULL)
config = json.loads((out / 'config.json').read_text())
cmd = list(config['argv'])
i = cmd.index('--repeat'); assert cmd[i + 1] == '1'; cmd[i + 1] = str(args.repeat)
sys.path.insert(0, str(ROOT))
from scripts.rv64 import rv64_m7_integration_stack as stack  # noqa
from scripts.rv64.rv64_m8_bench15_lib import live as L  # noqa
t0 = time.time()
with (out / 'service.log').open('w') as log:
    rc = subprocess.run(cmd, cwd=ROOT, env=dict(stack.clean_environment(os.environ), RV64_M3_ROOT=m3), stdout=log, stderr=subprocess.STDOUT).returncode
run = Path(config['run'].replace('-r1-', f'-r{args.repeat}-'))
all_blocks = blocks * args.repeat
src = Path(L.__file__).read_text()
fn = src[src.index('def accepted_run('):src.index('\ndef native_request_metrics(')]
if args.repeat == 2:
    rel = [("manifest.get('execution_order') != blocks", "manifest.get('execution_order') not in (blocks, blocks[:len(blocks)//2])"),
           ("live['distinct_blocks'] != len(blocks)", "live['distinct_blocks'] != len(set(blocks))"),
           ("receipt['repeat'] != 1", "receipt['repeat'] != 2"),
           ("receipt['blocks'] != blocks", "receipt['blocks'] != blocks[:len(blocks)//2]"),
           ("preinstalled not in (0, len(blocks))", "preinstalled not in (0, len(blocks), len(set(blocks)))"),
           ("request['trial'] != 0", "request['trial'] not in (0, 1)"),
           ("request['ordinal'] != index", "request['ordinal'] not in (index, index - len(blocks)//2)")]
    for a, b in rel:
        assert a in fn, a
        fn = fn.replace(a, b)
ns = dict(vars(L))
exec(fn, ns)
census = json.loads(Path('/root/ref-census.json').read_text())

# Per-block class-cache / store counters from the producer log.
stderr = (run / 'producer.stderr').read_text(errors='replace') if (run / 'producer.stderr').exists() else ''
load = [l for l in stderr.splitlines() if l.startswith('GPU_CLASS_STORE load') or l.startswith('GPU_CLASS_STORE service_start')]
saves = [l for l in stderr.splitlines() if l.startswith('GPU_CLASS_STORE save')]
skips = [l for l in stderr.splitlines() if l.startswith('GPU_CLASS_STORE skip') or 'save_skip' in l or 'save_error' in l]
per_block, pend = [], None
for line in stderr.splitlines():
    m = re.match(r'GPU_RECURSION_CLASS_CACHE block_nodes=(\d+) hits=(\d+) misses=(\d+) waits=(\d+) verified=(\d+) cached=(\d+) store_hits=(\d+) store_loaded=(\d+) build_wall_ns=(\d+)', line)
    if m:
        pend = dict(nodes=int(m[1]), hits=int(m[2]), misses=int(m[3]), verified=int(m[5]), store_hits=int(m[7]), store_loaded=int(m[8]), build_wall_s=int(m[9]) / 1e9)
    m = re.match(r'GPU_ADMISSION_INPUTS block=(\d+)', line)
    if m and pend is not None:
        pend['block'] = int(m[1]); per_block.append(pend); pend = None

prov_path = store / 'PROVENANCE.json'
provenance = json.loads(prov_path.read_text()) if prov_path.exists() else []
section = dict(rule_change='class store loaded at service start (prewarm from an earlier process); not a qualified headline unless the store was populated from blocks disjoint from the measured ones',
               dir=str(store), write=args.write, label=args.label, before=before, after=listing(), provenance=provenance,
               populated_from_measured_blocks=sorted({b for p in provenance for b in p['blocks']} & set(blocks)),
               load=load, saves=saves, skips=skips[:50], per_block=per_block, daemon_rc=rc, wall_s=round(time.time() - t0, 1))
try:
    res = ns['accepted_run'](run, all_blocks, config['assets'], False, require_native=True, guest_census=census)
except Exception as e:  # keep the evidence of a failed run
    res = dict(failed=repr(e))
res['class_store'] = section
(out / 'live.json').write_text(json.dumps(res, indent=1))
if args.write and rc == 0:
    provenance.append(dict(blocks=blocks, svc=svc, run=str(run), repeat=args.repeat, label=args.label, time=time.strftime('%Y-%m-%dT%H:%M:%S')))
    prov_path.write_text(json.dumps(provenance, indent=1))
if 'failed' in res:
    print(out.name, 'FAILED', res['failed']); sys.exit(1)
rows = res['requests']; n = len(blocks)
fmt = lambda rs: [(r['block'], round(r['ticket_to_root_s'], 2), round(r['admission_s'], 2), round(r['device_gpu_s'], 2)) for r in rs]
mean = lambda rs, k: round(sum(r[k] for r in rs) / len(rs), 3)
print(out.name, res['receiver']['status'], 'service_start_s', res['service_start_s'], 'store', section['after']['records'], 'records', round(section['after']['bytes'] / 1e9, 2), 'GB')
print(' cold mean ticket', mean(rows[:n], 'ticket_to_root_s'), 'adm', mean(rows[:n], 'admission_s'), fmt(rows[:n]))
if args.repeat == 2:
    print(' warm mean ticket', mean(rows[n:], 'ticket_to_root_s'), 'adm', mean(rows[n:], 'admission_s'), fmt(rows[n:]))
for pb in per_block:
    print(' cache', pb)
for l in load: print(' ', l)
