# Unpadded Cairo VM C witnesses for Stwo-zig

[Issue 21, slice 2](https://github.com/teddyjfpender/cairo-vm-c/issues/21).
The Cairo frontend owns admission of compact v1. This isolated experiment leaves
the installed adapter, its pins and the Zig proof protocol unchanged.
The associated profile repair synchronizes the two asset manifests to the
existing reader and vector pins. Reinstall the profiles before running Zig. The adapter
owner must review the local extraction in [adapter.patch](adapter.patch) before
adoption. Removing this directory rolls back the experiment.
See [linked timings and verification](BENCHMARK.md) and the
[original stream results and limitations](RESULTS.md).

## Run

Use Linux x86-64, Zig 0.15.2, Python 3, a C11 compiler, GNU Make, patch and
Rust nightly-2026-11-30. The two Git checkouts must contain the commits in
[Makefile](Makefile). The build extracts those exact trees into a fresh target.
Use an absolute OUT path if overriding the default. Start here from this directory.

```bash
export CVM=/path/to/cairo-vm-c PROVING=/path/to/proving
export RAYON_NUM_THREADS=2
make check
ulimit -s 65536
export RUST_MIN_STACK=16777216
make proof
# With the CPU product and corrected profile files installed
ZIG_CPU=/path/to/stwo-cairo-cpu make check
p=target/c/bench/proof_output.json
target/export all_cairo_stwo < "$p" > target/run.raw &&
digest=$(python3 -c 'import hashlib; print(hashlib.blake2s(open("target/run.raw","rb").read()).hexdigest())') &&
target/cvm-bridge prove all_cairo_stwo "$p" '["42"]' "$digest" < target/run.raw > target/proof.json
target/cvm-bridge convert all_cairo_stwo "$p" < target/run.raw > target/run.cpi &&
target/admit < target/run.cpi
SAMPLES=15 python3 check.py target/c/bench target > target/samples.jsonl
```

For the installed product, use `stwo-cairo-cpu prove --prover-input target/run.cpi
--proof target/zig.json --verify`. The two proof formats and protocol revisions
require their own verifiers. The small `admit` program only checks that the real
Zig reader accepts the bytes and the writer reproduces them exactly.

Only consume stdout on success. Use a private temporary directory and rename
completed files after checking exit status. The C process frees its VM and
scratch after export. Each consumer owns its decoded buffers. The stream can
also be piped with `set -o pipefail`. Treat private witnesses as sensitive data.

## What runs once

The exporter uses the C compiler JSON reader and one fast `cvm_proof_unpadded`
call. The C runner owns all execution, the end self-jump and filling unread
builtin outputs. It exports `cvm_size` cells per segment and `cvm_proof_public`
addresses. Neither C nor Zig relocates them. The patch factors the existing
upstream `adapt` immediately after its CairoRunner getters. Both paths call the
same padding, relocator, memory builder and opcode grouping code. Each input
is consumed once. The C reserved sizes only check the resulting table.

* `compare` runs a separate native oracle with the pinned vm_runner Cairo 0
  configuration, secure checks enabled and a step limit. It compares pre-step
  rows, typed cells including holes, builtin bases, public offsets and page
  numbers, then full serialized ProverInput bytes. Only empty public map entries
  and nondeterministic public address order are normalized. This uses the Rust
  VM API directly, without running the vm_runner CLI.
* `native` is the Rust-only compact baseline. `convert` and `prove` never run
  Cairo in Rust. After comparison with upstream's default bootloader context,
  ordinary Cairo 0 export uses the program's declared builtin list on both paths.
  The upstream prover and Zig validator require output. The newer adapter has
  no generic opcode. Its slot in the existing compact writer stays empty.
* `prove` takes expected decimal output words as a JSON string array. It checks
  the serialized proof's full program, output and pinned CanonicalSmall root,
  then invokes the upstream Rust verifier. For nonempty output it also requires
  rejection after changing a public output word. The test separately changes a
  private multiplication operand. The native oracle detects this independently.
  Proof mode checks a trusted BLAKE2s digest of the original export while
  decoding, before adaptation. This only detects changes since capture. It
  cannot certify an incorrect original or authenticate sources. Keep the
  digest separately and never regenerate it from a suspect file. A panic or
  signal fails the test. Set PROOF_OUT to an empty directory to retain the three
  verified proofs from make proof. The larger stack is needed for the
  low-optimization prover build on the all-builtin fixture.

## Private stream

All integers are little-endian u64 except tags. CVMRAW01 is followed by row,
segment and public counts. Rows contain PC segment, PC offset, AP and FP.
Each segment contains used and reserved counts, then used cells. Tag 0 is a
hole, 1 carries a canonical 32-byte felt, 2 a segment and offset. Public pairs
follow in C order, all on page zero. The selected layout identifies the
builtin map, including unused segments and the trailing modular zero segment.

Only locally produced, hint-free Cairo 0 witnesses are supported. Limits are
16 MiB JSON in the C reader, 65,536 words and steps, 131,088 stack slots and
65,537 slots per remaining segment. The importer checks shape, tags, code,
entry and exit, pointers, builtin boundaries and public addresses. This is a
trusted local transport. Semantic validity requires a proof or a reference
comparison. The upstream adapter contains assertions and arbitrary malformed
inputs may terminate the process. There is no network-facing parser or
production admission change.

## Lean correspondence

With [Cairo VM Lean](https://github.com/starknet-innovation/cairo-vm-lean/tree/2cf42ed9cf2fddffc67ff3e4f91beff8c219d25e)
built, run `LEAN_CHECK=$PWD/Check.lean make check` under its Lake environment
with Lean 4.23.0-rc2. Audit mode observes the actual relocated trace and public
addresses, retaining their paired source coordinates. Check.lean uses
Layout.fromSizes, Layout.pointer and Layout.cell. It checks every PC, AP, FP
and public key, distinguishing pointers from in-bounds cells. It does not
prove C execution, Rust source refinement or cryptographic soundness.

For the lightweight replay, run `make correspondence CAIRO_LEAN=/path/to/cairo-vm-lean`.
It extracts the pinned contract and executable definitions without importing
Mathlib. This is a fixture check. The full Lean project and theorem suite
are separate gates.

## Linked execution

After building, use this path for a local compiled program.

```sh
p=target/c/bench/proof_output.json
target/cvm-bridge direct all_cairo_stwo "$p" > target/direct.cpi &&
target/admit <target/direct.cpi
# After make proof
target/cvm-bridge direct-prove all_cairo_stwo "$p" '["42"]' >target/direct-proof.json
```

The Rust VM program reader decodes the compiler artifact once. The private
LP64 shim copies its canonical words into a C program and owns the runner,
trace and public buffers. The bridge reads the successful run through typed
getters. It creates neither a child process nor a CVMRAW01 buffer. Direct
execution and stream import share structural checks and adapter code.
Only the stream proof path requires a separately trusted export digest.
Direct-compare adds a native reference run. Direct-audit records the same
relocation observations for Lean. At most 2,048 rows use upstream sequential
opcode grouping to avoid the Rayon startup and merge costs. The native
comparison retains the pinned parallel implementation.

## Reuse and benchmarking

For repeated executions of a single program, select direct-frames or
native-frames instead of direct or native. Each 0x01 request executes the
program again. Each response has a little-endian u64 byte length and one
compact document. EOF ends the session. Treat a partial reply or a nonzero
exit as failure. The Zig reader accepts this stream via `admit frames` and
emits ASCII 1 only after each complete validation and byte-identical round trip.

The benchmark connects each producer directly to its own Zig reader via a
pipe. With `admit frames native.cpi`, Zig also compares every document to a
separately generated reference before acknowledging it. The validator reuses
up to 8 MiB of arena capacity between requests. No parsed objects survive.

Direct-frames keeps a compiled C program and scratch buffers. After a dense
Pedersen run it prepares the VM's immutable window table on the second request.
This trades about 2.77 MiB and one-time setup for reduced builtin cost.
Public-frames is a separate opt-in for **public operands only**. It uses the VM's
8,192-slot cache with full input equality and retains builtin results within
this worker. It does not cache executions, witness documents or proofs.
Never share the public worker with private jobs.

SAMPLES records the original stream benchmark, independent fresh processes
through Zig on both sides, and interleaved resident runs. Negative sample
indices expose startup and are excluded from warm medians. The dense variants
use the pinned test's loop-count and stop-pointer changes. Tests exercise both
sides of the serial cutoff, multiple resets, failed requests and truncated
frames. Timing excludes proving and is separate from verification.

For a separate, proof-inclusive comparison use the same CPU executable on
both compact inputs. Set PROOF_OUT to an empty directory to keep each
fixture's first linked proof and verification report.

```sh
ZIG_CPU=/path/to/stwo-cairo-cpu PROOF_SAMPLES=3 python3 check.py target/c/bench target > verified.jsonl
```

This times fresh program execution through proof publication and process
exit. It includes compact staging and verification. Receipt hash, public
claim and compact byte comparisons run after each clock stops. Each proof
uses a new directory and a new prover process.
