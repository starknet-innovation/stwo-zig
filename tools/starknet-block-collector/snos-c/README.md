# SNOS-C recorded witness runner

This Linux tool executes the Starknet OS from a sparse job and writes a Cairo PIE
for the existing Stwo-zig CPU product. The C binary does not link Rust or
invoke a second VM. It supports the committed Starknet 0.14.3 full-output,
no-KZG leaves. The job is private execution material, even when the resulting
block header is public.

**Scope.** Capture starts from a trusted Rust SNOS PIE. This replaces repeated
execution and PIE generation for a recorded job. Creating inputs for a new
block still needs transaction execution, contract data, authenticated state
reads, commitment updates and OS hints. The RPC check here provides header
and state update binding only. Use the [collector](../README.md) for fresh Rust SNOS inputs.
The installed proof path uses the official Rust simple bootloader adapter,
the Zig CPU prover and two verifiers. Proving a PIE runs the bootloader task.
It does not use the hint-free Cairo 0 bridge.

## Quick start

On Ubuntu 24.04 with Git, GNU Make, pkg-config, an LP64 C11 compiler and
Python 3.11 or later for tests, start in this directory.

```sh
sudo apt-get install libjson-c-dev libssl-dev libcurl4-openssl-dev libisal-dev libminizip-dev
git clone https://github.com/teddyjfpender/cairo-vm-c /tmp/snos-vm
export CVM=/tmp/snos-vm
make -j3 check
make check CASES="15627902-15627904 15627905-15627907 15627902-15627907 15630654-15630683"
```

The build archives the pinned revision from CVM into a private build tree.
The binary uses Linux /proc/self/fd and a same-filesystem hard link for
no-replace publication. Use a trusted directory and immutable regular input
files. All output paths must be new. Keep jobs private and consume only on
successful exit.

```sh
set -eu
umask 077
work=$(mktemp -d)
src=../../../vectors/starknet/mainnet/pies/leaves/15627905-15627907.zip
echo "e7e76d57001b6b05eac0024d8b8262a85ce496c95e96c9f22f4f6e71079f22f6  $src" | sha256sum -c -
pin=364a9c3a07da12c832b25f4a77c6949692aebd0accd9d84605bf88980a73b40c
build/snos-c capture "$src" "$work/job.zip"
build/snos-c build "$work/job.zip" "$work/leaf.zip" "$pin"
python3 ../pie_info.py "$work/leaf.zip"
build/snos-c mainnet "$work/job.zip" "$work/live.zip" "$pin"
```

Capture is a one-time cost per recorded job. The second command needs only
the sparse job and trusted pin. The last command additionally queries
`https://mainnet.nodes.starknet.org/rpc/v0_10`. A bounded batch contains
the chain ID and one getBlockWithTxHashes request per height from predecessor
through last block. A getStateUpdate request for each included block checks
its block hash and old and new roots against consecutive headers. This checks
root continuity without recomputing the roots from the state diffs. The client
also checks accepted status, heights, parent links and both OS boundaries.
It rejects incomplete or duplicate IDs and sends
only public block numbers. The `recorded` mode takes a saved JSON-RPC batch
response as a final argument and performs the same comparison offline.
Neither option independently authenticates the RPC provider.

## Prove and verify

Install the CPU product from the Stwo-zig root with Zig 0.15.2 and Rust.
Keep dependency checkouts outside the source tree.

```sh
cargo fetch --locked --manifest-path tools/stwo-cairo-vm-adapter-rs/Cargo.toml
zig build stwo-cairo-cpu -Doptimize=ReleaseFast
# The locked ruint and stwo-cairo-common need these gates on the pinned nightly.
RUSTFLAGS='-Zcrate-attr=feature(const_slice_reverse,lazy_get)' \
  cargo +nightly-2025-07-14 build --locked --release --manifest-path tools/stwo-cairo-official-verifier-rs/Cargo.toml
```

Back in this directory, run one of these in the shell with CVM, work and pin set.

```sh
make prove JOB="$work/job.zip" PINNED_DIGEST="$pin" DEST="$work/offline"
make prove-live JOB="$work/job.zip" PINNED_DIGEST="$pin" DEST="$work/live"
```

The Python harness stages the PIE, binary proof, CPU report and Rust verdict
in a temporary directory. It checks the exact PIE digest and matches both proof
hashes to the generated file before moving the bundle to DEST. It never publishes
a failed verifier run as a successful example.

## Reconstruction contract

The compact job has the four unchanged JSON members and a private snos.cells
stream. It is intentionally not a valid PIE. Do not give it to the bootloader.

1. Capture validates ordered 40-byte cells, replays assigned memory in
   4,096-row windows and records first accesses. An operand read takes
   precedence over any destination alias. A call supplies its own frame
   and return address. An assertion supplies its destination, or an output
   via the inverse copy rule. Unclassified cells remain explicit.
2. Capture drops the program segment, derived stack cells and every output
   cell. It rejects any output that is not reconstructible by these rules.
   Unread explicit cells, builtin segments, extra segments, resources and
   additional data remain part of the trusted input.
3. Build decodes the program from metadata. It loads the sparse assignments,
   rejects explicit program or output cells and runs once with deduction.
   It checks the entry frame, exact steps, final registers, returned builtin
   pointers, builtin calculations, output coverage and flags.
4. The pin is SHA-256 of the concatenated raw SHA-256 digests of version.json,
   metadata.json, additional_data.json, execution_resources.json and complete
   memory.bin in that order. ZIP timestamps and compression do not affect it.
   Obtain the pin from an independent trusted source. Generating a pin from
   untrusted input is not verification.

Input is restricted to the canonical compiler serialization, eleven ordered
builtins, empty ECDSA, at most 32 million reserved cells, 100 million steps,
1 GiB of PIE memory and 32 MiB per JSON member. The installed adapter's
256 MiB archive cap is enforced before publication. Unexpected profiles can
fail closed. No general untrusted ZIP or arbitrary-program admission is intended.

## Repeat measurements

```sh
ROUNDS=3 make benchmark CASES="15627905-15627907 15630654-15630683"
```

The isolated test oracle uses cairo-vm 3.2.0 and checks its dependency
versions and checksums against the installed adapter lock. It uses
cairo_run_pie with secure execution and the all_cairo layout. It writes the
regenerated PIE using Rust's standard writer. The C replay command starts
from the same full ZIP and checks assigned memory. C build starts further
along, from a captured sparse job. The harness rotates order, starts fresh
processes, checks each output, and reports wall time, peak RSS in KiB, stage
clocks and output bytes. Process wall time includes synchronization. File
comparison runs after the clock. Capture, RPC, Rust SNOS preparation, proof
generation and verification are outside these replay measurements. See
[measurements and qualification](RESULTS.md).

The scoped GitHub workflow runs fixture and sanitizer checks on code changes.
For a push touching the tool or workflow, the commit markers `[snos-mainnet]`,
`[snos-bench]` and `[snos-proof]` also request live checks, replay timing
and three-block proof parity respectively. Only the proof marker runs the
expensive CPU build. The evidence artifact excludes the witness and PIE.
