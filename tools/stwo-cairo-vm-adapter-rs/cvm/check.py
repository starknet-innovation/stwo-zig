"""Run after the pinned build. No partial files or panic count as rejection."""
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import re
import time
from tempfile import TemporaryDirectory, TemporaryFile

bench, tools = map(Path, sys.argv[1:])
layouts = ('all_cairo_stwo', 'stwo_no_ecop')
cases = ('proof', 'proof_exact', 'proof_sparse', 'proof_offsets', 'proof_output',
         'proof_blake', 'proof_qm31', 'proof_elsewhere', 'proof_stwo', 'proof_no_ecop')


# Fixed public words from the Rust-matched fixture runs. No proof can
# supply its own expected output.
expected = {
    ('proof_output', 'all_cairo_stwo'): [
        '42',
    ],
    ('proof_stwo', 'all_cairo_stwo'): [
        '1485379671692874437951521502731600590364862042304528384156660318821586767680',
        '8',
        '1267650600228229401496703205377',
        '1590252087433376791875644726012779423683501236913937337746052470473806035332',
    ],
    ('proof_no_ecop', 'stwo_no_ecop'): [
        '2592987851775965742543459319508348457290966253241455514226127639100457844774',
        '2770622743311322201885054480618168867495736712025179262569706589718119347533',
    ],
}


def run(*args, bad=None, **kwargs):
    proc = sp.run(args, capture_output=True, **kwargs)
    if bad is None:
        if proc.returncode:
            raise RuntimeError((args, proc.returncode, proc.stderr.decode()))
    elif proc.returncode != 1 or bad.encode() not in proc.stderr or proc.stdout:
        raise RuntimeError((args, proc.returncode, proc.stderr))
    if bad:
        print("rejected", args[1], bad, flush=True)
    elif len(args) > 1 and args[1] in ("prove", "direct-prove"):
        print(proc.stderr.decode(), end="", flush=True)
    return proc.stdout


def measure(args, data=b''):
    # Files keep pipe backpressure out of the stage clocks. Linux wait4 reports KiB.
    with TemporaryFile() as src, TemporaryFile() as dest, TemporaryFile() as log:
        src.write(data)
        src.seek(0)
        start = time.perf_counter_ns()
        with sp.Popen(args, stdin=src, stdout=dest, stderr=log) as p:
            _, status, usage = os.wait4(p.pid, 0)
            elapsed = time.perf_counter_ns() - start
            p.returncode = os.waitstatus_to_exitcode(status)
        log.seek(0)
        text = log.read().decode()
        if status:
            raise RuntimeError(text)
        dest.seek(0)
        result = dest.read()
        fields = {k: int(v) for k, v in re.findall(r'(\w+_ns)=(\d+)', text)}
        return result, dict(wall_ns=elapsed, rss_kib=usage.ru_maxrss, size=len(result), **fields)


def samples(path, layout, repeat):
    bridge = tools / 'cvm-bridge'
    for i in range(repeat):
        row = dict(mode='stream', program=path.stem, layout=layout, sample=i)
        if i % 2:
            native, row['rust'] = measure([bridge, 'native', layout, path])
        raw, row['c'] = measure([tools / 'export', layout], path.read_bytes())
        compact, row['bridge'] = measure([bridge, 'convert', layout, path], raw)
        if not i % 2:
            native, row['rust'] = measure([bridge, 'native', layout, path])
        if compact != native:
            raise RuntimeError('compact parity')
        _, row['zig'] = measure([tools / 'admit'], compact)
        print(json.dumps(row), flush=True)


def frames(path, layout, count):
    def close_worker(process):
        if process.poll() is None:
            process.kill()
        process.wait()
        for stream in (process.stdin, process.stdout):
            if stream:
                stream.close()

    # Connect each VM directly to its own Zig validator. The reference file
    # never reaches the producer. Only a one-byte receipt crosses Python.
    from contextlib import ExitStack
    bridge = tools / 'cvm-bridge'
    with TemporaryDirectory() as tmp, ExitStack() as stack:
        reference = Path(tmp) / 'native.cpi'
        reference.write_bytes(run(bridge, 'native', layout, path))
        workers = {}
        for k in ('direct', 'native', 'public'):
            producer = sp.Popen([bridge, k+'-frames', layout, path],
                                stdin=sp.PIPE, stdout=sp.PIPE)
            stack.callback(close_worker, producer)
            consumer = sp.Popen([tools / 'admit', 'frames', reference],
                                stdin=producer.stdout, stdout=sp.PIPE)
            producer.stdout.close()
            stack.callback(close_worker, consumer)
            workers[k] = producer, consumer
        for i in range(-3, count):
            row = dict(mode='resident', program=path.stem, layout=layout, sample=i)
            order = list(workers)
            order = order[i % 3:] + order[:i % 3]
            for k in order:
                p, zig = workers[k]
                start = time.perf_counter_ns()
                p.stdin.write(b'\x01')
                p.stdin.flush()
                if zig.stdout.read(1) != b'1':
                    raise RuntimeError((k, 'missing Zig validation'))
                row[k] = dict(wall_ns=time.perf_counter_ns()-start)
            print(json.dumps(row), flush=True)
        for p, zig in workers.values():
            p.stdin.close()
            if zig.stdout.read() or p.wait() or zig.wait():
                raise RuntimeError('worker shutdown')
            zig.stdout.close()


def cold(path, layout, count):
    # Include a fresh Zig process on both sides, without sharing a measured result.
    for i in range(count):
        row = dict(mode='fresh', program=path.stem, layout=layout, sample=i)
        pair = []
        for k in (('direct', 'native') if i % 2 else ('native', 'direct')):
            cpi, result = measure([tools / 'cvm-bridge', k, layout, path])
            _, receipt = measure([tools / 'admit'], cpi)
            pair.append(cpi)
            row[k] = dict(run=result, zig=receipt, wall_ns=result['wall_ns']+receipt['wall_ns'])
        if pair[0] != pair[1]:
            raise RuntimeError('fresh compact mismatch')
        print(json.dumps(row), flush=True)


def scaled(path, count):
    # Same construction as tests/proof.py in the pinned C repository.
    doc = json.loads(path.read_bytes())
    for old, new in ((17, count), (51, 3*count)):
        if doc['data'].count(hex(old)) != 1:
            raise RuntimeError('hash fixture drift')
        doc['data'][doc['data'].index(hex(old))] = hex(new)
    return json.dumps(doc).encode()


def prove_compact(cpu, src, dest, report):
    args = (cpu, 'prove', '--prover-input', src, '--verify')
    run(*args, '--proof', dest, '--report-out', report)
    end = time.perf_counter_ns()
    receipt = json.loads(report.read_bytes())
    if (receipt['verification']['zig'] is not True or receipt['timing']['execute_ns'] != 0
            or receipt['proof']['sha256'] != hashlib.sha256(dest.read_bytes()).hexdigest()):
        raise RuntimeError('Zig proof receipt')
    return receipt, end


def proof_samples(cpu, count):
    # Time both routes through the same prover, verifier and publication.
    # Inspect receipts and compare inputs and claims outside the clock.
    for (case, layout) in expected:
        path = bench / (case + '.json')
        for i in range(count):
            row = dict(mode='verified', program=case, layout=layout, sample=i)
            pair = []
            for k in (('direct', 'native') if i % 2 else ('native', 'direct')):
                with TemporaryDirectory() as tmp:
                    src, dest, report = (Path(tmp) / f for f in ('in.cpi', 'proof.json', 'report.json'))
                    start = time.perf_counter_ns()
                    cpi = run(tools / 'cvm-bridge', k, layout, path)
                    src.write_bytes(cpi)
                    staged = time.perf_counter_ns()
                    receipt, end = prove_compact(cpu, src, dest, report)
                    pair.append((cpi, json.loads(dest.read_bytes())['claim']['public_data']))
                    if i == 0 and k == 'direct' and (out := os.getenv('PROOF_OUT')):
                        for file, kind in ((dest, 'zig'), (report, 'report')):
                            with (Path(out) / f'{case}-{kind}.json').open('xb') as f:
                                f.write(file.read_bytes())
                    row[k] = dict(wall_ns=end-start, preparation_ns=staged-start,
                                  sha256=receipt['proof']['sha256'], timing=receipt['timing'])
            if pair[0] != pair[1]:
                raise RuntimeError('proof input or public claim mismatch')
            print(json.dumps(row), flush=True)


def zig_proof(cpu, path, layout, cpi, data):
    with TemporaryDirectory() as tmp:
        src, dest, report = (Path(tmp) / f for f in ('input.cpi', 'proof.json', 'report.json'))
        src.write_bytes(cpi)
        receipt, _ = prove_compact(cpu, src, dest, report)
        print('Zig verified', path.stem, receipt['timing'], flush=True)
        if path.stem == 'proof_output':
            changed = bytearray(data)
            changed[982] ^= 1  # private operand, unchanged public output
            src.write_bytes(run(tools / 'cvm-bridge', 'convert', layout, path, input=changed))
            bad = Path(tmp) / 'unexpected.json'
            run(cpu, 'prove', '--prover-input', src, '--verify', '--proof', bad,
                bad='InvalidMultiplicityKey')
            if bad.exists():
                raise RuntimeError('published rejected proof')


def check_frames(cpi):
    frame = len(cpi).to_bytes(8, 'little') + cpi
    cmd = (tools / 'admit', 'frames')
    with TemporaryDirectory() as tmp:
        reference = Path(tmp) / 'native.cpi'
        reference.write_bytes(cpi + b'x')
        run(*cmd, reference, input=frame, bad='NativeMismatch')
    if run(*cmd, input=frame * 3) != b'111':
        raise RuntimeError('wrong frame acknowledgements')
    for tail in (b'x', bytes(8), (2**30).to_bytes(8, 'little'), frame[:-1],
                 (len(cpi)+1).to_bytes(8, 'little') + cpi + b'x'):
        proc = sp.run(cmd, input=frame + tail, capture_output=True)
        if proc.returncode != 1 or proc.stdout != b'1':
            raise RuntimeError('bad frame accepted or acknowledgement lost')


def bad_programs(path, layout):
    with TemporaryDirectory() as tmp:
        program = Path(tmp) / 'bad.json'
        args = (tools / 'cvm-bridge', 'direct', layout, program)
        for index, replacement, error in [(11, '0x2b', 'assertion_failed'),
                                          (5, '0x1', 'invalid_instruction')]:
            doc = json.loads(path.read_bytes())
            doc['data'][index] = replacement
            program.write_text(json.dumps(doc))
            run(*args, bad=error)
        doc = json.loads(path.read_bytes())
        del doc['identifiers']['__main__.__end__']
        program.write_text(json.dumps(doc))
        run(*args, bad='proof labels')


def check():
    for layout in layouts:
        for case in cases:
            path = bench / (case + '.json')
            export = (tools / 'export', layout)
            if case == 'proof_stwo' and layout == layouts[1]:
                run(*export, input=path.read_bytes(), bad='builtin')
                run(tools / 'cvm-bridge', 'direct', layout, path, bad='layout')
                continue
            data = run(*export, input=path.read_bytes())
            args = (tools / 'cvm-bridge', 'compare', layout, path)
            run(*args, input=data)
            run(tools / 'cvm-bridge', 'direct-compare', layout, path, input=b'')
            print(layout, case, 'parity', len(data), flush=True)
            if json.loads(path.read_bytes())['builtins']:
                cpi = run(tools / 'cvm-bridge', 'convert', layout, path, input=data)
                fused = run(tools / 'cvm-bridge', 'direct', layout, path, input=b'')
                if fused != cpi:
                    raise RuntimeError('in-process compact mismatch')
                run(tools / 'admit', input=fused)
                check_frames(cpi)
                frame = len(cpi).to_bytes(8, 'little') + cpi
                for mode in ('native-frames', 'direct-frames', 'public-frames'):
                    reply = run(tools / 'cvm-bridge', mode, layout, path, input=b'\1'*3)
                    if reply != frame*3:
                        raise RuntimeError('repeated execution mismatch')
                    run(tools / 'cvm-bridge', mode, layout, path, input=b'\0', bad='request')
                print('Zig compact roundtrip', len(cpi))
                if cpi != run(tools / 'cvm-bridge', 'native', layout, path):
                    raise RuntimeError('native compact mismatch')
                if (case, layout) in expected and (cpu := os.getenv('ZIG_CPU')):
                    zig_proof(cpu, path, layout, fused, data)
            else:
                run(tools / 'cvm-bridge', 'convert', layout, path, input=data, bad='requires output')
                run(tools / 'cvm-bridge', 'direct', layout, path, bad='requires output')
            if audit := os.environ.get('LEAN_CHECK'):
                records = run(tools / 'cvm-bridge', 'direct-audit', layout, path)
                checked = int(run('lean', '--run', audit, input=records))
                rows = int.from_bytes(data[8:16], 'little')
                cells = int.from_bytes(data[24:32], 'little')
                if checked != 3*rows + cells:
                    raise RuntimeError('audit size')
                print('Lean', checked)
                if case == "proof_output":
                    lines = records.splitlines()
                    lines[1] = b"p 0 0 2"
                    run("lean", "--run", audit, input=b"\n".join(lines), bad="relocation mismatch")
            if os.getenv('PROVE') and (case, layout) in expected:
                prove = (tools / 'cvm-bridge', 'prove', layout, path,
                         json.dumps(expected[case, layout]), hashlib.blake2s(data).hexdigest())
                proof = run(tools / 'cvm-bridge', 'direct-prove', layout, path, prove[4])
                if not json.loads(proof)['claim']:
                    raise RuntimeError('missing proof')
                if target := os.getenv('PROOF_OUT'):
                    with (Path(target) / (case + '-proof.json')).open('xb') as f:
                        f.write(proof)
                print('verified', case, len(proof), flush=True)
                if case == 'proof_output':
                    broken = bytearray(data)
                    broken[982] ^= 1
                    run(*prove, input=broken, bad='export digest mismatch')
            if case == 'proof_stwo':
                # Locate the first completed Pedersen instance, skipping variable size cells.
                i = 32 + 32*int.from_bytes(data[8:16], 'little')
                for _ in range(3):
                    used = int.from_bytes(data[i:i+8], 'little')
                    i += 16
                    for _ in range(used):
                        i += (1, 33, 17)[data[i]]
                if int.from_bytes(data[i:i+8], 'little') != 51:
                    raise RuntimeError('Pedersen fixture drift')
                run(*args, input=data[:i]+bytes([50])+data[i+1:], bad='partial instance')
                changed = bytearray(data)
                changed[i+16+2*33+1] ^= 1
                run(*args, input=changed, bad='native memory')
            if case != 'proof_output':
                continue
            bad_programs(path, layout)
            run(*args, input=data[:-1], bad='failed to fill')
            run(*args, input=data+b'x', bad='trailing')
            run(*args, input=data[:8]+bytes([255])*8+data[16:], bad='shape')
            # CVMRAW01 offsets on this pinned 9-row fixture. Private stack[5]=6, output[0]=42.
            if (data[982], data[1081]) != (6, 42):
                raise RuntimeError('fixture drift')
            run(*args, input=data[:982]+bytes([255])*32+data[1014:], bad='noncanonical felt')
            run(*args, input=data[:931]+bytes([42])+data[932:], bad='pointer')
            run(*args, input=data[:328]+bytes([17])+data[329:], bad='reserved sizes')
            for pos, reason in [(32, 'trace'), (32+9*32+16+1, 'program'),
                                (1081, 'native memory'), (982, 'native memory'), (-8, 'public')]:
                changed = bytearray(data)
                changed[pos] ^= 1
                run(*args, input=changed, bad=reason)


def dense():
    with TemporaryDirectory() as tmp:
        for n in (4, 16, 200, 235, 236, 1024, 4096):
            path = Path(tmp) / f'proof_stwo_{n}.json'
            path.write_bytes(scaled(bench / 'proof_stwo.json', n))
            run(tools / 'cvm-bridge', 'direct-compare', layouts[0], path)
            if n in (200, 4096):
                want = run(tools / 'cvm-bridge', 'native', layouts[0], path)
                for mode in ('direct-frames', 'public-frames'):
                    got = run(tools / 'cvm-bridge', mode, layouts[0], path, input=b'\1'*3)
                    if got != (len(want).to_bytes(8, 'little') + want)*3:
                        raise RuntimeError('dense repeated execution mismatch')
                run(tools / 'admit', input=want)
            print('Dense parity', n, flush=True)


if repeat := int(os.getenv('PROOF_SAMPLES', '0')):
    if repeat < 1 or any(os.getenv(k) for k in ('SAMPLES', 'PROVE', 'LEAN_CHECK')):
        raise ValueError('run verified timing separately')
    proof_samples(os.environ['ZIG_CPU'], repeat)
elif repeat := int(os.getenv('SAMPLES', '0')):
    if repeat < 1 or os.getenv("PROVE") or os.getenv("LEAN_CHECK") or os.getenv("ZIG_CPU"):
        raise ValueError("run timing separately from proof and correspondence checks")
    for case in ('proof_output', 'proof_stwo', 'proof_no_ecop'):
        path, layout = bench / (case + '.json'), layouts[case == 'proof_no_ecop']
        samples(path, layout, repeat)
        cold(path, layout, repeat)
        frames(path, layout, repeat)
    with TemporaryDirectory() as tmp:
        for n in (200, 4096):
            path = Path(tmp) / f'proof_stwo_{n}.json'
            path.write_bytes(scaled(bench / 'proof_stwo.json', n))
            cold(path, layouts[0], repeat)
            frames(path, layouts[0], repeat)
else:
    check()
    dense()
