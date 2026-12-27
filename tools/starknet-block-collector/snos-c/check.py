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
            for mutation, reason in [('frame', b'frame pointer'), ('step', b'final state'),
                                     ('order', b'cross-chunk'), ('tail', b'cell length')]:
                with ZipFile(job) as src, ZipFile(work / 'mutant.zip', 'w') as out:
                    for name in src.namelist():
                        data = bytearray(src.read(name))
                        if name == 'snos.cells':
                            if mutation == 'frame':
                                data[13] ^= 128  # initial output pointer now targets segment 3
                            elif mutation == 'order':
                                k = 4096*40
                                data[k:k+40] = data[k-40:k]
                            elif mutation == 'tail':
                                data.pop()
                        if name == 'execution_resources.json' and mutation == 'step':
                            res = json.loads(data)
                            res['n_steps'] -= 1
                            data = json.dumps(res).encode()
                        out.writestr(name, data)
                reject(work / 'mutant.zip', pin, reason)


if __name__ == '__main__':
    fixtures = json.loads((VECTORS / 'manifest.json').read_bytes())['pies']
    wanted = set(sys.argv[2:] or ['15627905-15627907'])
    for case in fixtures:
        key = Path(case['file']).stem
        if case['initial_root'] and key in wanted:
            check(Path(sys.argv[1]).resolve(), case)
            wanted.remove(key)
    require(not wanted, f'unknown cases {wanted}')
