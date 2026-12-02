"""Generate independent FRI pair vectors and model one unpadded line layer."""
import ctypes
import json
import random
import shutil
import statistics
import subprocess
import tempfile
import sys
import time
from pathlib import Path

P = 2**31 - 1


def multiply(a, b):
    """Schoolbook polynomial product, descending through v²=u, u²=2+i, i²=-1."""
    n = len(a)
    if n == 1:
        return [a[0] * b[0] % P]
    h = n // 2
    ac = multiply(a[:h], b[:h])
    bd = multiply(a[h:], b[h:])
    ad = multiply(a[:h], b[h:])
    bc = multiply(a[h:], b[:h])
    factor = {2: [-1], 4: [2, 1], 8: [0, 0, 1, 0]}[n]
    low = multiply(bd, factor)
    return [(x + y) % P for x, y in zip(ac + ad, low + bc)]


def rust_cases(width):
    fixture = Path(__file__).resolve().parents[3] / "vectors/waist/fields.json"
    for case in json.loads(fixture.read_text())["fri_folds"]:
        log_size = case["line_log_size"]
        for pair, expected in enumerate(case["fold_line_values"]):
            # half_odds coset, at bit_reverse(2*pair) of the generator.
            index = int(f"{2 * pair:0{log_size}b}"[::-1], 2)
            exponent = (1 + 4 * index) << (29 - log_size)
            point, base = [1, 0], [2, 1268011823]
            while exponent:
                if exponent & 1:
                    point = multiply(point, base)
                base = multiply(base, base)
                exponent >>= 1
            words = [pow(point[0], -1, P)]
            rows = case["line_eval"][2 * pair:2 * pair + 2]
            for value in rows + [case["alpha"], expected]:
                words.extend(value + [0] * (width - 4))
            yield words


def vectors(width, output):
    rng = random.Random(518)
    corners = [0, 1, 2, P // 2, P - 2, P - 1]
    with output.open("w") as f:
        golden = list(rust_cases(width))
        for words in golden:
            print(*(f"{v:x}" for v in words), file=f)
        print(f"{len(golden)} Rust-oracle pairs, {4096-len(golden)} synthetic")
        for i in range(4096 - len(golden)):
            draw = (lambda: rng.choice(corners)) if i < 512 else (lambda: rng.randrange(P))
            a, b, alpha = ([draw() for _ in range(width)] for _ in range(3))
            t = draw()
            if i < width**2:  # Isolate every basis product at the wire boundary.
                a = [int(j == i // width) for j in range(width)]
                b = [0] * width
                alpha = [int(j == i % width) for j in range(width)]
                t = 1
            product = multiply(alpha, [(x - y) * t % P for x, y in zip(a, b)])
            result = [(x + y + z) % P for x, y, z in zip(a, b, product)]
            print(*(f"{v:x}" for v in [t] + a + b + alpha + result), file=f)


def traffic(rows, width, levels):
    assert rows % (1 << levels) == 0 and levels >= 1
    outputs = rows >> levels
    payload = (rows + outputs) * width * 4
    twiddles = (rows - outputs) * 4
    return payload, payload + twiddles


def report():
    rows = 1 << 20
    assert traffic(16, 8, 4) == (544, 604)
    for width in (4, 8):
        for levels in (1, 4):
            payload, resident = traffic(rows, width, levels)
            print(f"{width=} {levels=} host bytes={payload} resident bytes={resident}")
    # Prefault and warm buffers. Report payload/time, not DRAM transactions.
    size = 32 << 20
    a, b = (ctypes.create_string_buffer(size) for _ in range(2))
    ctypes.memset(a, 0x5a, size)
    ctypes.memmove(b, a, size)
    samples = []
    for _ in range(11):
        start = time.perf_counter_ns()
        ctypes.memmove(b, a, size)
        samples.append(time.perf_counter_ns() - start)
    assert b.raw == a.raw
    print(f"32 MiB host copy median {statistics.median(samples)/1e6:.3f} ms")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        report()
    elif sys.argv[1] in ("lint", "test"):
        source = Path(__file__).resolve().parent
        tool = shutil.which("verilator") or shutil.which("verilator-cli")
        if not tool:
            sys.exit("Install Verilator 5 to exercise the FPGA RTL")
        for width in (4, 8):
            with tempfile.TemporaryDirectory() as tmp:
                cmd = [tool, "--timing", "--top-module", "replay", f"-GW={width}",
                       "--Mdir", tmp, "fold_pair.sv", "replay.sv"]
                lint = sys.argv[1] == "lint"
                subprocess.run(cmd + ["--lint-only" if lint else "--binary"], cwd=source, check=True)
                if not lint:
                    fixture = Path(tmp) / "vectors.hex"
                    vectors(width, fixture)
                    subprocess.run([Path(tmp) / "Vreplay", f"+vectors={fixture}"], check=True)
    else:
        vectors(int(sys.argv[1]), Path(sys.argv[2]))
