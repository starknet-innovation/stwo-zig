"""Paired full-block CPU measurements. Only publish statistics for complete accepted baskets."""
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import time

from scripts.rv64 import rv64_resident_basket as resident
from scripts.rv64.rv64_m7_integration_stack import write
from scripts.rv64.rv64_resident_receiver import receive_one
from scripts.rv64.rv64_validation import sha, validate_assets, validate_receivers

ROOT = Path(__file__).resolve().parents[3]
ARMS = ('base', 'candidate')
PROFILE = 'd2_native_b4_q54_p20_fold4'


def statements():
    fixtures = ROOT / 'tests/fixtures/ethereum/basket.json'
    census = ROOT / 'vectors/reports/rv64-productionisation/ethereum-guest-execution-20261123.json'
    blocks = json.loads(fixtures.read_text())['blocks']
    pins = json.loads(census.read_text())['blocks']
    by_block = {r['block']: r for r in pins}
    if not len(blocks) == len({r['block'] for r in blocks}) == len(pins) == len(by_block) == 15:
        raise ValueError('expected the 15 distinct Ethereum statements')
    result = {}
    for row in sorted(blocks, key=lambda r: r['gas_used']):
        block = row['block']
        pin = by_block[block]
        if pin['output_hex'] != row['new_payload_request_root'][2:] + '0101000000000000000114':
            raise ValueError(f'{block} public output differs from the basket')
        result[block] = dict(block=block, gas=row['gas_used'], input_sha256=pin['input_sha256'],
                             expected_output=pin['output_hex'])
    return result


def workload(path):
    spec = json.loads(path.read_text())
    guest, resources = spec['guest'], spec['resources']
    comparison = spec.get('comparison', 'same')
    if comparison not in ('same', 'coalesced-k4') or (comparison == 'coalesced-k4' and
            (resources.get('one_truth_per_family') or resources.get('coalesce_truth_families'))):
        raise ValueError('invalid CPU schedule comparison')
    if (guest['execution_profile'] != 'ethereum_services_v3' or not 1 <= guest['workers'] <= 32
            or not 0 < guest['batch_steps'] < 1 << 23 or not guest['symbols']
            or guest['terminal_pc'] <= 0 or guest['terminal_pc'] % 4
            or guest.get('max_batches', 0) or resources['keccak_uniform_throughput'] is not True
            or resources['park_main'] is not True or resources['disk_bytes'] <= 0
            or 'device_affinity' in resources['schedule']):
        raise ValueError('expected complete v3 CPU execution with parked MAIN')
    pins = statements()
    if set(spec['terminal_instructions']) != set(map(str, pins)):
        raise ValueError('incomplete or unknown execution lengths')
    elf = path.parent / 'guest.elf'
    validate_assets({'guest': elf}, {'guest': guest['elf_sha256']})
    for block, job in pins.items():
        steps = spec['terminal_instructions'][str(block)]
        if type(steps) is not int or not 0 < steps <= guest['max_steps']:
            raise ValueError(f'{block} invalid execution length')
        data = path.parent / f'{block}.bin'
        validate_assets({'input': data}, {'input': job['input_sha256']})
        segments = (steps + guest['batch_steps'] - 1) // guest['batch_steps']
        request = dict(guest, elf=str(elf), input=str(data), input_sha256=job['input_sha256'],
                       expected_output=job['expected_output'])
        job.update(terminal_instructions=steps, segments=segments, resources=resources, config=request,
                   comparison=comparison)
    return pins


def executables(path):
    entries = json.loads(path.read_text())
    files = {}
    for arm in ARMS:
        r = entries[arm]
        binary = (path.parent / r['binary']).resolve(strict=True)
        if not os.access(binary, os.X_OK) or not re.fullmatch('[a-f0-9]{40}', r['commit']):
            raise ValueError('expected executable and full commit hash for ' + arm)
        files[arm] = dict(r, binary=str(binary))
    if any(files['base'][key] == files['candidate'][key] for key in ('commit', 'sha256')):
        raise ValueError('expected distinct CPU builds')
    validate_assets({a: files[a]['binary'] for a in ARMS}, {a: files[a]['sha256'] for a in ARMS})
    return files


def check_root(result, output, leaves, arity=2):
    rec = result['recursive']
    if (result.get('accepted') is not True or result.get('completed_ethereum_block') is not True
            or bytes(result['output']).hex() != output or rec.get('accepted') is not True
            or rec.get('fold_arity', 2) != arity or rec.get('leaf_proofs') != leaves
            or rec.get('fold_proofs') != resident.planned_fold_count(leaves, arity)
            or rec.get('outer_backend') != 'cpu' or rec.get('assignment_source') != 'cpu_circuit_builder'
            or any(rec.get(k) != 0 for k in ('restored_leaves', 'restored_folds',
                                            'gpu_new_leaf_proofs', 'gpu_new_fold_proofs'))):
        raise ValueError('expected a fresh complete CPU recursive proof')


def measure(case, job, files, arm, trial):
    # Combined production requires resident MAIN. Nonresident CPU execution above
    # eight workers instead needs parked MAIN and the separate recursion command.
    case.mkdir(parents=True)
    request, limits, proof = case / 'request.json', case / 'resources.json', case / 'proof'
    (case / 'capture').mkdir()
    config = dict(job['config'], output_directory=str(case / 'capture'))
    write(request, config)
    reduced = arm == 'candidate' and job.get('comparison') == 'coalesced-k4'
    resources = dict(job['resources'])
    if reduced:
        resources['coalesce_truth_families'] = True
    write(limits, resources)
    expected = {p: sha(p) for p in (request, limits)}
    validate_assets({'guest': config['elf'], 'input': config['input']},
                    {'guest': config['elf_sha256'], 'input': job['input_sha256']})
    validate_assets({a: files[a]['binary'] for a in ARMS}, {a: files[a]['sha256'] for a in ARMS})
    block = job['block']
    verifier = files['base']
    env = resident.receiver_environment({})
    if reduced:
        env.update(STWO_RV64_M8_TRUTH_SPLIT='1',
                   STWO_RV64_OUTER_PROFILE='cpu_direct_products_k4_cap3_b2_q108_p20_fold4_v1')
    plan = dict(profile=PROFILE, jobs=[dict(job, request=str(request), resources=resources)],
                resident_environment=env, producer_cwd=str(case), assets={'recursive_receiver': verifier['binary']})
    cmd = [files[arm]['binary'], '--security-profile', PROFILE]
    load = os.getloadavg()
    start = time.monotonic_ns()
    native = resident.B.measure([*cmd, 'produce-candidate', str(request), '-', str(proof), '0', str(limits)],
                                case, 'native', env, cwd=case)
    recursion = resident.B.measure([*cmd, 'recurse-candidate', str(request), str(proof),
                                   str(job['resources']['fixed_setup_bytes']), str(32 << 30)],
                                  case, 'recursion', env, cwd=case)
    prove_ns = time.monotonic_ns() - start
    result = json.loads((case / 'recursion.stdout').read_text())
    report = json.loads((proof / 'report.json').read_text())
    check_root(result, job['expected_output'], job['segments'] + report['truth_proofs'], 4 if reduced else 2)
    if reduced and report.get('coalesce_truth_families') is not True:
        raise ValueError('producer did not use the requested coalesced schedule')
    if any(sha(p) != pin for p, pin in expected.items()):
        raise ValueError('request or resources changed during proving')
    verdict = receive_one(plan, block, proof, case, config['workers'], grouped=False, parked_cpu=True)
    write(case / 'receiver.json', verdict)
    validate_receivers([verdict], [str(proof)], verifier['sha256'], require_artifact_binding=True)
    wall = time.monotonic_ns() - start
    if any(sha(p) != pin for p, pin in expected.items()) or sha(files[arm]['binary']) != files[arm]['sha256']:
        raise ValueError('CPU benchmark identity changed during verification')
    physical = verdict['physical']
    rec = result['recursive']
    if (physical['root_bytes'] != rec['root_proof_bytes'] or
            any(physical[k] != rec[k] for k in ('leaf_proofs', 'fold_proofs', 'fold_arity'))):
        raise ValueError('receiver and producer recursive proofs disagree')
    row = dict(block=block, arm=arm, trial=trial, prove_s=prove_ns / 1e9, verified_wall_s=wall / 1e9,
               proof_count=physical['leaf_proofs'] + physical['fold_proofs'], **physical,
               verify_s=verdict['process']['wall_ns'] / 1e9, load_before=load, load_after=os.getloadavg(),
               native=native, recursion=recursion, receiver=verdict, root_sha256=sha(proof / 'recursion-om31/root.proof'))
    write(case / 'accepted.json', row)
    return row


def summary(samples, rounds):
    pins = statements()
    index = {(x['block'], x['arm'], x['trial']): x for x in samples}
    expected = {(b, a, t) for b in pins for a in ARMS for t in range(rounds)}
    if rounds < 1 or len(index) != len(samples) or index.keys() != expected:
        raise ValueError('incomplete or duplicate paired CPU basket')
    rows = []
    for block, job in pins.items():
        row = dict(block=block, gas=job['gas'])
        for arm in ARMS:
            for metric in ('prove_s', 'verify_s', 'verified_wall_s', 'proof_count', 'recursive_proof_bytes', 'root_bytes'):
                values = [index[block, arm, t][metric] for t in range(rounds)]
                if not all(math.isfinite(v) and v > 0 for v in values):
                    raise ValueError('invalid CPU timing or proof metric')
                row[f'{arm}_{metric}'] = statistics.median(values)
        rows.append(row)
    result = {'blocks': rows}
    for name, fn in [('mean', statistics.mean), ('median', statistics.median)]:
        result[name] = {k: fn(r[k] for r in rows) for k in rows[0] if k != 'block'}
    for row in [*rows, result['mean'], result['median']]:
        row['time_reduction_pct'] = 100 * (1 - row['candidate_prove_s'] / row['base_prove_s'])
    return result


def markdown(result):
    lines = ['# Ethereum CPU proving on 15 blocks', '',
             'Each block shows median wall seconds over the paired runs. Proving includes guest execution, '
             'native proofs, handoff, recursion and root publication. Verified wall also includes the isolated '
             'receiver and artifact checks. Summary rows weight each block equally.', '',
             f"Base `{result['assets']['base']['commit']}` and candidate `{result['assets']['candidate']['commit']}`",
             '', f"Profile `{PROFILE}` · {result['rounds']} pairs per block · {result['host']['cpu']} · "
             f"{result['host']['available_cpus']} logical CPUs available", '',
             'The mean and median reductions compare the respective aggregate times.', '',
             '| Block | Gas | Base prove | PR prove | Reduction | Base verified | PR verified |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for row in [*result['blocks'], dict(block='Mean', **result['mean']), dict(block='Median', **result['median'])]:
        lines.append(f"| {row['block']} | {row['gas']:,.2f} | {row['base_prove_s']:.3f} | "
                     f"{row['candidate_prove_s']:.3f} | {row['time_reduction_pct']:.2f}% | "
                     f"{row['base_verified_wall_s']:.3f} | {row['candidate_verified_wall_s']:.3f} |")
    lines.extend(['', '## Physical recursive proofs', '',
                  'The tree includes all leaves and folds, counting the published root once. '
                  'Tree bytes exclude native artifacts and manifests.', '',
                  '| Block | Base nodes | PR nodes | Base tree bytes | PR tree bytes | Base root bytes | PR root bytes |',
                  '|---|---:|---:|---:|---:|---:|---:|'])
    for row in [*result['blocks'], dict(block='Mean', **result['mean']), dict(block='Median', **result['median'])]:
        values = [f"{row[f'{arm}_{metric}']:,.2f}" for metric in ('proof_count', 'recursive_proof_bytes', 'root_bytes')
                  for arm in ARMS]
        lines.append(f"| {row['block']} | " + " | ".join(values) + " |")
    if result['comparison'] == 'coalesced-k4':
        lines.insert(2, 'Includes a schedule change from binary folds to coalesced service leaves and four-way folds.\n')
    return '\n'.join(lines) + '\n'


def run(args):
    path = args.workload.resolve(strict=True)
    jobs = workload(path)
    files = executables(args.assets.resolve()) if args.assets else None
    if args.check_only:
        print(json.dumps(dict(status='INPUTS_CHECKED', binaries_checked=files is not None,
                              proofs=0, blocks=len(jobs), workload_sha256=sha(path))))
        return
    if any(k.startswith('STWO_') or k == 'LD_PRELOAD' for k in os.environ):
        raise ValueError('use a clean environment for CPU verification')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    gas = [r['gas'] for r in jobs.values()]
    info = Path('/proc/cpuinfo')
    model = re.search(r'^model name\s*:\s*(.+)$', info.read_text(), re.M) if info.exists() else None
    host = dict(machine=platform.machine(), system=platform.platform(), cpus=os.cpu_count(),
                cpu=model[1] if model else platform.processor() or platform.machine(),
                available_cpus=len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count())
    if platform.system() == 'Darwin':
        host['cpu'] = subprocess.check_output(['/usr/sbin/sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip()
    manifest = dict(schema='rv64-cpu-paired/v1', assets=files, workload_sha256=sha(path), host=host,
                    comparison=next(iter(jobs.values())).get('comparison', 'same'),
                    profile=PROFILE, rounds=args.rounds, jobs=list(jobs.values()),
                    mean_gas=statistics.mean(gas), median_gas=statistics.median(gas))
    write(out / 'manifest.json', manifest)
    samples = []
    for trial in range(args.rounds):
        for i, (block, job) in enumerate(jobs.items()):
            for arm in (ARMS if (i + trial) % 2 == 0 else ARMS[::-1]):
                case = out / str(block) / f'{trial}-{arm}'
                try:
                    row = measure(case, job, files, arm, trial)
                except Exception as exc:
                    write(out / 'failure.json', dict(block=block, trial=trial, arm=arm, error=str(exc),
                                                     process=getattr(exc, 'measurement', None)))
                    raise
                samples.append(row)
                print(block, arm, trial, row['prove_s'], flush=True)
    if workload(path) != jobs or sha(path) != manifest['workload_sha256'] or executables(args.assets.resolve()) != files:
        raise ValueError('workload or CPU build changed during the benchmark')
    result = dict(manifest, **summary(samples, args.rounds), samples=samples)
    write(out / 'cpu.json', result)
    (out / 'cpu.md').write_text(markdown(result))
    print(markdown(result))
