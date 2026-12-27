# SNOS-C measurements and qualification

**Recorded witnesses only.** The 25× Rust SNOS objective is open. No timing
below compares complete RPC-to-PIE jobs or includes proving in the replay ratio.
The small and large fixtures are real mainnet leaves with 785,807 and
13,370,386 Cairo steps respectively.

## Replay and publication

[Hosted comparison](https://github.com/starknet-innovation/stwo-zig/actions/runs/52168734289) on Ubuntu 24.04. The two replay commands
start from the same Rust ZIP. Both execute the VM, check the result, serialize
a new PIE and sync it. C checks a pinned digest and a fixed profile. Rust
runs cairo-vm 3.2.0 secure replay and its compatibility checks. These checks
have different scope. The sparse build starts from a previously captured job.

Times in milliseconds, median of three fresh processes per case in rotating
order. Read includes setup and for C adds the metadata and memory medians.
Execution includes validation. Write includes serialization, compression
and synchronization. Wall includes startup and teardown. Stage medians need
not sum to elapsed wall time. Peak RSS is the median of process peaks.

| Blocks | Mode | Read | Execute | Write | Wall | MiB | ZIP bytes |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | Rust replay | 123.77 | 628.89 | 953.75 | 1714.95 | 226.7 | 5,204,749 |
| 3 | C replay | 64.77 | 32.97 | 85.94 | 192.95 | 52.9 | 7,741,071 |
| 3 | C sparse build | 38.10 | 37.12 | 74.70 | 160.93 | 53.0 | 7,741,071 |
| 30 | Rust replay | 1639.83 | 12333.77 | 13793.57 | 27860.25 | 2580.1 | 79,122,115 |
| 30 | C replay | 813.86 | 715.10 | 1165.13 | 2739.89 | 576.6 | 117,098,607 |
| 30 | C sparse build | 393.58 | 789.36 | 1162.95 | 2390.13 | 576.6 | 117,098,607 |

Ratios divide Rust by C for full replay only. Memory reduction compares peak RSS.

| Blocks | Read | Execute | Write | Wall | Less RSS |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 1.91× | 19.08× | 11.10× | 8.89× | 76.6% |
| 30 | 2.01× | 17.25× | 11.84× | 10.17× | 77.7% |

The faster codec costs about 48% more compressed bytes. C can use one worker
alongside the caller. Neither host nor caches were isolated. The check after
each timed process independently hashes C's five members and compares Rust's
memory and parsed program metadata with the source. Excluded costs include
capture, network, original SNOS preparation, proof generation and verification.

[First comparison](https://github.com/starknet-innovation/stwo-zig/actions/runs/52166828465) measured 2.08× and 2.33× full replay.
The first large sparse writer exceeded the adapter ZIP limit.
[Compressed output](https://github.com/starknet-innovation/stwo-zig/actions/runs/52167272266) fit both leaves. Subsequent runs
covered [streaming I/O](https://github.com/starknet-innovation/stwo-zig/actions/runs/52167765410) and
[overlapped compression](https://github.com/starknet-innovation/stwo-zig/actions/runs/52168376449). Runner differences preclude
attributing across-host deltas to a single optimization.

## Correspondence

The manifest locks each original ZIP. Member pins below ignore ZIP packaging.
Capture retains some private assignments, builtins and OS metadata. Build
regenerates the omitted stack cells and every output cell.

| Inclusive range | Omitted stack | Output cells | Member pin |
| --- | ---: | ---: | --- |
| 15627902–15627904 | 820,760 | 206 | `1da2984b2158390516038438a503cf88b8943e48dd738fc54f5a74db32e25cac` |
| 15627905–15627907 | 533,000 | 188 | `364a9c3a07da12c832b25f4a77c6949692aebd0accd9d84605bf88980a73b40c` |
| 15627902–15627907 | 1,070,351 | 248 | `461b5dced5859244d361993f976789de91774c8e47bcbd8ec603edc143fa6dad` |
| 15630654–15630683 | 9,190,256 | 1,082 | `dcb504175a9bbacafbbef24f384100f3e7ef5cf88b418d1f1bd421111a072adf` |

[Current C checks and live RPC](https://github.com/starknet-innovation/stwo-zig/actions/runs/52168846811)
passed on d1670bd7. All four leaves matched. The three-block 15627905 case
also ran under ASan and UBSan. The suite rejected changes to the frame, step
count, cell ordering, length, CRC, output assignments, pin and simulated RPC
replies, and refused to replace a published file.

The three-block and 30-block jobs matched SN_MAIN headers and state update
roots at every height. One live invocation per range measured 666 and 3,386 ms
inside the C runner, including 504 and 882 ms in RPC. Separate one-time capture
took 186 and 2,919 ms from the existing Rust PIE. These observations exclude
obtaining the original PIE. The compressed sparse job for 30 blocks occupied
44,267,390 bytes. The resulting 117,098,607-byte PIE fits the 256 MiB ZIP cap.

## Proof qualification

Two CI runs are pending qualification. The [first build](https://github.com/starknet-innovation/stwo-zig/actions/runs/52166828465)
uses an earlier uncompressed writer. The [paired build](https://github.com/starknet-innovation/stwo-zig/actions/runs/52168568022)
uses the compressed writer and checks proof parity on 15627905–15627907.
Neither job is counted as verified here.

## Remaining work

Fresh blocks need independent transaction replay, class loading, authenticated
state reads, commitment updates and OS hint handling. The header and update
checks do not recompute state roots. Other OS profiles, KZG, aggregator runs,
large-leaf proving, complete C source refinement and production release gates
remain open. The earlier Lean observations on the hint-free Cairo bridge do
not cover this OS runner.
