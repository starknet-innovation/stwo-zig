"""Differential tests against the committed Rust SNOS leaves."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[3]
VECTORS = ROOT / 'vectors/starknet/mainnet'
MEMBERS = ('version.json', 'metadata.json', 'additional_data.json',
           'execution_resources.json', 'memory.bin')


def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def digest(stream):
    h = sha256()
    while data := stream.read(1 << 20):
        h.update(data)
    return h.digest()


def identity(path):
    with ZipFile(path) as z:
        require(sorted(z.namelist()) == sorted(MEMBERS), path)
        h = sha256()
        for member in MEMBERS:
            with z.open(member) as f:
                h.update(digest(f))
        return h.hexdigest()


def check(binary, case):
    source = VECTORS / case['file']
    with source.open('rb') as f:
        require(digest(f).hex() == case['sha256'], 'source digest')
    pin = identity(source)
    with TemporaryDirectory() as folder:
        work = Path(folder)
        job, pie = work / 'job.zip', work / 'rebuilt.zip'
        for args in [('capture', source, job), ('build', job, pie, pin)]:
            out = subprocess.check_output([binary, *args], text=True)
            require(out.strip() == pin, 'receipt')
        require(pie.stat().st_size <= 256 << 20, 'sidecar limit')
        require(identity(pie) == pin, 'member divergence')
        with ZipFile(job) as z, ZipFile(pie) as ref:
            size = z.getinfo('snos.cells').file_size
            total = ref.getinfo('memory.bin').file_size
            require(0 < size < total and size % 40 == 0, 'sparse size')
            if case['blocks'] == [15627905, 15627907]:
                require(total == 990840 * 40 and size == 441289 * 40, 'first touch count')
            print(source.name, 'sparse bytes', size, 'full bytes', total, pin, flush=True)

        def reject(file, token, reason):
            dest = work / 'bad.zip'
            p = subprocess.run([binary, 'build', file, dest, token], capture_output=True)
            require(p.returncode == 1 and reason in p.stderr and not p.stdout, p.stderr[-800:])
            require(not dest.exists() and not list(work.glob('bad.zip.tmp.*')), 'partial publish')

        reject(job, ('0' if pin[0] != '0' else '1') + pin[1:], b'digest mismatch')
        reject(pie, pin, b'unknown or duplicate member')
        if case['blocks'] == [15627905, 15627907]:
            # The source pin never comes from the input being tested.
            duplicate = subprocess.run([binary, 'build', job, pie, pin], capture_output=True)
            require(duplicate.returncode == 1 and b'cannot publish' in duplicate.stderr
                    and not duplicate.stdout and identity(pie) == pin, 'replacement')
            # Corrupt the ZIP CRC in the central directory. A local header
            # mismatch is also grounds for refusing to open memory.
            broken = work / 'crc.zip'
            raw = bytearray(job.read_bytes())
            pos = raw.rfind(b'PK\x01\x02')
            require(pos > 0 and raw[pos+46:pos+56] == b'snos.cells', 'directory drift')
            raw[pos+16] ^= 1
            broken.write_bytes(raw)
            reject(broken, pin, b'memory')
            # Synthetic interior headers. The boundary values come from
            # the pinned OS output. Exercise out-of-order JSON-RPC replies.
            block = 15627904
            start = '0x416fb113c196b5ba1e48c888c16a3330044d93b01038c8ca71a1b40b62015f7'
            end = '0x4a9ca9a9bfe1afa8f437bf938551b1b6015ab1d35f29863165f0b2862965399'
            reply = [{'jsonrpc': '2.0', 'id': 0, 'result': '0x534e5f4d41494e'}]
            for i, value in enumerate([start, '0x12', '0x23', end]):
                reply.append({'jsonrpc': '2.0', 'id': i+1, 'result': {
                    'block_number': block+i, 'block_hash': value,
                    'parent_hash': reply[-1]['result']['block_hash'] if i else '0x0',
                    'new_root': case['initial_root'] if not i else case['final_root'],
                    'status': 'ACCEPTED_ON_L1'}})
            for i in range(1, 4):
                prev, current = reply[i]['result'], reply[i+1]['result']
                reply.append({'jsonrpc': '2.0', 'id': 4+i, 'result': {
                    'block_hash': current['block_hash'], 'old_root': prev['new_root'],
                    'new_root': current['new_root'], 'state_diff': {}}})
            response, dest = work / 'headers.json', work / 'bound.zip'
            args = [binary, 'recorded', job, dest, pin, response]
            response.write_text(json.dumps(reply[::-1]))
            subprocess.run(args, check=True)
            require(identity(dest) == pin, 'recorded headers')
            dest.unlink()
            mutations = [(4, 'parent_hash', '0x0'), (4, 'new_root', '0x1'),
                         (4, 'block_number', block), (4, 'status', 'REJECTED'),
                         (6, 'old_root', '0x1'), (6, 'block_hash', '0x1'),
                         (5, 'new_root', '0x1'), (5, 'state_diff', None),
                         (7, 'id', 5), (0, 'result', '0x1')]
            for index, key, value in mutations:
                bad = json.loads(json.dumps(reply))
                obj = bad[index] if key in ('id', 'result') else bad[index]['result']
                obj[key] = value
                response.write_text(json.dumps(bad))
                p = subprocess.run(args, capture_output=True)
                require(p.returncode == 1 and b'header binding' in p.stderr and not p.stdout,
                        'bad header accepted')
                require(not dest.exists() and not list(work.glob('bound.zip.tmp.*')), 'bad publication')
            for mutation, reason in [('frame', b'frame pointer'), ('step', b'final state'),
                                     ('order', b'cross-chunk'), ('tail', b'cell length'),
                                     ('output', b'contains program or output')]:
                with ZipFile(job) as src, ZipFile(work / 'mutant.zip', 'w') as out:
                    for name in src.namelist():
                        data = bytearray(src.read(name))
                        if name == 'snos.cells':
                            if mutation == 'frame':
                                data[13] ^= 128  # initial output pointer now targets segment 3
                            elif mutation == 'order':
                                k = 4096*40
                                data[k:k+40] = data[k-40:k]
                            elif mutation == 'output':
                                data[5:7] = b'\0\x01'  # first record becomes segment two
                            elif mutation == 'tail':
                                data.pop()
                        if name == 'execution_resources.json' and mutation == 'step':
                            res = json.loads(data)
                            res['n_steps'] -= 1
                            data = json.dumps(res).encode()
                        out.writestr(name, data)
                reject(work / 'mutant.zip', pin, reason)


def compare(binary, rust, case, rounds):
    """Paired full PIE replay. Sparse preparation and proof time stay separate."""
    import re
    import statistics
    import time
    require(rounds > 0, 'ROUNDS must be positive')
    source = VECTORS / case['file']
    with source.open('rb') as f:
        require(digest(f).hex() == case['sha256'], 'source')
    pin = identity(source)
    with TemporaryDirectory() as folder:
        work = Path(folder)
        job, pie = work / 'job.zip', work / 'out.zip'
        subprocess.run([binary, 'capture', source, job], check=True)
        commands = {'rust': [rust, source, pie], 'replay': [binary, 'replay', source, pie, pin],
                    'build': [binary, 'build', job, pie, pin]}
        data = {k: [] for k in commands}
        for i in range(rounds):
            order = list(commands)
            for k in order[i % 3:] + order[:i % 3]:
                log = work / 'rss'
                start = time.monotonic_ns()
                p = subprocess.run(['/usr/bin/time', '-f', '%M', '-o', log, *commands[k]],
                                   capture_output=True, text=True)
                wall_ms = (time.monotonic_ns()-start)/1e6
                require(p.returncode == 0, p.stderr[-1800:])
                metrics = {name: float(value) for name, value in re.findall(r'(\w+_ms)=([\d.]+)', p.stderr)}
                metrics.update(wall_ms=wall_ms, rss_kib=int(log.read_text()), bytes=pie.stat().st_size)
                if k == 'rust':
                    # Secure replay checks compatibility inside the VM. Hash memory
                    # separately because the serializer can reorder JSON maps.
                    with ZipFile(pie) as a, ZipFile(source) as b:
                        with a.open('memory.bin') as ma, b.open('memory.bin') as mb:
                            require(digest(ma) == digest(mb), 'Rust memory divergence')
                        for member in ('metadata.json', 'version.json'):
                            require(json.loads(a.read(member)) == json.loads(b.read(member)), member)
                else:
                    require(identity(pie) == pin, 'C member divergence')
                pie.unlink()
                data[k].append(metrics)
                print('sample', source.stem, i, k, json.dumps(metrics), flush=True)
        for k, rows in data.items():
            print('median', source.stem, k,
                  json.dumps({key: statistics.median(r[key] for r in rows) for key in rows[0]}), flush=True)


def prove(binary, job, pin, directory, live):
    """Only expose the resulting bundle after independent verification."""
    from os import rename
    destination = Path(directory).resolve()
    require(not destination.exists(), 'choose a new proof directory')
    with TemporaryDirectory(dir=destination.parent) as folder:
        work = Path(folder)
        pie = work / 'leaf.zip'
        receipt = subprocess.check_output([binary, 'mainnet' if live else 'build', job, pie, pin],
                                          text=True)
        require(receipt.strip() == pin and identity(pie) == pin, 'PIE identity')
        cpu = ROOT / 'zig-out/bin/stwo-cairo-cpu'
        verifier = ROOT / 'tools/stwo-cairo-official-verifier-rs/target/release/stwo-cairo-official-verifier'
        proof = work / 'leaf.proof'
        report, result = work / 'report.json', work / 'verdict.json'
        subprocess.run([cpu, 'run-and-prove', '--program', pie, '--program-type', 'pie',
                        '--proof', proof, '--proof-format', 'binary', '--report-out', report,
                        '--verify'], check=True)
        subprocess.run([verifier, 'verify', '--proof', proof, '--channel', 'blake2s',
                        '--proof-format', 'binary', '--result', result], check=True)
        r, v = json.loads(report.read_bytes()), json.loads(result.read_bytes())
        with pie.open('rb') as f:
            require(r['execution']['program_type'] == 'pie' and
                    r['execution']['program_sha256'] == digest(f).hex(), 'wrong PIE')
        with proof.open('rb') as f:
            require(r['verification']['zig'] is True and v['verified'] is True and
                    r['proof']['sha256'] == v['proof_sha256'] == digest(f).hex(), 'verdict')
        (work / 'receipt.json').write_text(json.dumps({
            'members_sha256': pin, 'headers': 'mainnet' if live else 'offline',
            'proof_sha256': v['proof_sha256']}, indent=2) + '\n')
        require(not destination.exists(), 'proof directory appeared during run')
        rename(work, destination)
    print(destination)


def check_lock():
    import tomllib
    def packages(path):
        return {(p['name'], p['version'], p.get('source'), p.get('checksum'))
                for p in tomllib.loads(path.read_text())['package'] if 'source' in p}
    source = ROOT / 'tools/stwo-cairo-vm-adapter-rs/Cargo.lock'
    require(not (packages(Path(sys.argv[2])) - packages(source)), 'reference dependency drift')


if __name__ == '__main__':
    if sys.argv[1] in ('prove', 'prove-live'):
        _, mode, binary, job, pin, dest = sys.argv
        prove(Path(binary).resolve(), job, pin, dest, mode == 'prove-live')
        sys.exit(0)
    if sys.argv[1] == 'lock':
        check_lock()
        sys.exit(0)
    import os
    rust = os.getenv('RUST_REPLAY')
    fixtures = json.loads((VECTORS / 'manifest.json').read_bytes())['pies']
    wanted = set(sys.argv[2:] or ['15627905-15627907'])
    for case in fixtures:
        key = Path(case['file']).stem
        if case['initial_root'] and key in wanted:
            binary = Path(sys.argv[1]).resolve()
            if rust:
                compare(binary, rust, case, int(os.getenv('ROUNDS', '3')))
            else:
                check(binary, case)
            wanted.remove(key)
    require(not wanted, f'unknown cases {wanted}')
