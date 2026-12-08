#!/usr/bin/env python3
"""wf-t2 rule change (documented): cold+warm pass in ONE daemon.
Runs the unmodified harness `bench15 live --prepare-only` to get the exact
daemon argv, changes only `--repeat 1` -> `--repeat 2` (the daemon itself
accepts repeat 2 in live mode), runs it, then validates with a COPY of
accepted_run whose only relaxations are repeat==2 and blocks listed twice.
usage: repeat_live.py <assets> <out> <svc> "<blocks>" [--env K=V ...]"""
import json, os, subprocess, sys, time, re, types
from pathlib import Path
assets, out, svc, blocks = sys.argv[1], Path(sys.argv[2]), sys.argv[3], [int(b) for b in sys.argv[4].split()]
extra = sys.argv[5:]
ROOT = Path('/workspace/m3/src/roster')
m3 = f'/workspace/m3/runs/{svc}/service'
env = dict(os.environ, RV64_M3_ROOT=m3)
subprocess.run([sys.executable, 'scripts/rv64_m8_bench15.py', 'live', '--assets', assets, '--preset', '/root/ref-preset.json',
                '--workload', '/root/ref-census.json', '--guest-execution', 'cuda', '--device-cap-bytes', '96636764160',
                '--receiver-workers', '12', '--quiet-mode', 'diagnostic', '--blocks', *map(str, blocks), '--out', str(out),
                '--prepare-only', *extra], cwd=ROOT, env=env, check=True, stdout=subprocess.DEVNULL)
config = json.loads((out / 'config.json').read_text())
cmd = list(config['argv'])
i = cmd.index('--repeat'); assert cmd[i + 1] == '1'; cmd[i + 1] = '2'
sys.path.insert(0, str(ROOT))
from scripts.rv64 import rv64_m7_integration_stack as stack  # noqa
from scripts.rv64.rv64_m8_bench15_lib import live as L
with (out / 'service.log').open('w') as log:
    subprocess.run(cmd, cwd=ROOT, env=dict(stack.clean_environment(os.environ), RV64_M3_ROOT=m3), stdout=log, stderr=subprocess.STDOUT, check=True)
run = Path(config['run'].replace('-r1-', '-r2-'))
src = Path(L.__file__).read_text()
fn = src[src.index('def accepted_run('):src.index('\ndef native_request_metrics(')]
rel = [("manifest.get('execution_order') != blocks", "manifest.get('execution_order') not in (blocks, blocks[:len(blocks)//2])"),
       ("live['distinct_blocks'] != len(blocks)", "live['distinct_blocks'] != len(set(blocks))"),
       ("receipt['repeat'] != 1", "receipt['repeat'] != 2"),
       ("receipt['blocks'] != blocks", "receipt['blocks'] != blocks[:len(blocks)//2]"),
       ("set(manifest.get('blocks', {})) != set(map(str, blocks))", "set(manifest.get('blocks', {})) != set(map(str, blocks))"),
       ("preinstalled not in (0, len(blocks))", "preinstalled not in (0, len(blocks), len(set(blocks)))"),
       ("request['trial'] != 0", "request['trial'] not in (0, 1)"),
       ("request['ordinal'] != index", "request['ordinal'] not in (index, index - len(blocks)//2)")]
for a, b in rel:
    assert a in fn, a
    fn = fn.replace(a, b)
ns = dict(vars(L))
exec(fn, ns)
census = json.loads(Path('/root/ref-census.json').read_text())
res = ns['accepted_run'](run, blocks * 2, config['assets'], False, require_native=True, guest_census=census)
(out / 'live.json').write_text(json.dumps(res, indent=1))
rows = res['requests']; n = len(blocks)
fmt = lambda rs: [(r['block'], round(r['ticket_to_root_s'], 2), round(r['admission_s'], 2), round(r['device_gpu_s'], 2)) for r in rs]
mean = lambda rs, k: round(sum(r[k] for r in rs) / len(rs), 3)
print(out.name, res['receiver']['status'], 'service_start_s', res['service_start_s'])
print(' cold mean ticket', mean(rows[:n], 'ticket_to_root_s'), 'adm', mean(rows[:n], 'admission_s'), fmt(rows[:n]))
print(' warm mean ticket', mean(rows[n:], 'ticket_to_root_s'), 'adm', mean(rows[n:], 'admission_s'), fmt(rows[n:]))
