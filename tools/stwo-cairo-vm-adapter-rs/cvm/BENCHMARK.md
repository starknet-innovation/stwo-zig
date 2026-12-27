# Linked Cairo VM C qualification

The 10× target remains open. This is a Linux CPU experiment on public,
hint-free Cairo 0 fixtures. See [usage](README.md) and the
[initial stream qualification](RESULTS.md) for pins, compatibility, the
unresolved upstream failure on malformed private input and release gates.

## Execution through Zig admission

Each cell is a median of 31 wall times in milliseconds. Speedup divides the
native median by the linked median. Two Rayon threads, CPUs 2–7, shared
Xeon Platinum 8573C, warm filesystem cache. Neither table includes proving.
The 200 and 4096 variants increase the Pedersen loop count and update the
stop pointer. They have 1,764 and 32,932 rows respectively.

| Fresh processes | Linked | Rust | Speedup | C stream |
| --- | ---: | ---: | ---: | ---: |
| proof_output | 2.370 | 3.058 | 1.29× | 3.367 |
| proof_stwo | 3.138 | 3.912 | 1.25× | 4.627 |
| proof_no_ecop | 3.383 | 3.470 | 1.03× | 5.162 |
| proof_stwo_200 | 8.034 | 7.679 | 0.96× | — |
| proof_stwo_4096 | 107.152 | 63.716 | 0.59× | — |

Fresh includes launch and exit of the producer and a separate Zig reader
on each side. Python file staging and comparisons are outside the clocks.
Order alternates. The stream control separately sums exporter, converter
and Zig reader wall times per sample using the current adapter and reader.
Summing the first three medians gives 8.89 ms linked, 10.44 ms native and
13.16 ms streamed. Linking removes 32% of the stream time. This comparison
uses the same build settings on both paths.

| Resident workers | Linked | Rust | Speedup | Public cache |
| --- | ---: | ---: | ---: | ---: |
| proof_output | 0.054 | 0.104 | 1.93× | 0.053 |
| proof_stwo | 0.499 | 0.956 | 1.91× | 0.509 |
| proof_no_ecop | 0.671 | 0.600 | 0.89× | 0.275 |
| proof_stwo_200 | 1.459 | 3.710 | 2.54× | 1.056 |
| proof_stwo_4096 | 32.132 | 55.025 | 1.71× | 17.651 |

Both sides retain the decoded program and run a fresh trace for each
request. C also reuses VM allocations. The original Rust runner and
parallel adapter remain the baseline. Order rotates. All responses go
through the same validation, canonical rewrite and byte comparison in Zig.
Three warmups per worker include any deferred table creation. The public
cache column reuses matching builtin outputs for repeated public operands
and is excluded from the speedup. These are repeated executions of one
program per worker. They cannot predict mixed private workloads.

With one Rayon thread, ratios on the first three fixtures combined were
1.09× fresh and 0.88× resident, versus 1.17× and 1.36× with two threads.
The 4096 variant measured 0.60× fresh and 1.70× resident with one thread.
Timings depend on thread scheduling and process costs.

## Where the time goes

Fresh stage medians in microseconds, two threads. Stage clocks omit process
overheads and are independent. The C clock includes execution, finalization
and checked typed import. Memory and trace still cross the FFI boundary.
The dense fresh regression is concentrated in this stage. The adapter
alone cannot recover that gap.

| Stage | Output | Stwo | No EC op | 200 | 4096 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Decode program | 111.0 | 425.8 | 394.3 | 514.5 | 413.0 |
| C setup | 27.4 | 32.8 | 30.0 | 43.7 | 39.0 |
| C run and import | 17.8 | 298.5 | 369.9 | 3256.5 | 84227.2 |
| Builtin padding | 4.4 | 9.2 | 10.2 | 24.5 | 35.2 |
| Relocation | 2.8 | 38.3 | 38.4 | 131.1 | 2199.6 |
| Check reservations | 0.1 | 0.1 | 0.1 | 0.1 | 0.2 |
| Memory builder | 35.6 | 109.2 | 109.3 | 317.7 | 5746.5 |
| Group and finish | 5.4 | 32.7 | 31.3 | 128.2 | 2696.0 |
| Compact write | 6.0 | 20.3 | 20.7 | 71.1 | 1211.6 |
| Zig process | 532.2 | 512.2 | 594.7 | 854.3 | 4522.3 |
| Native execution | 43.7 | 286.6 | 192.2 | 2456.9 | 41732.7 |
| Native adaptation | 341.4 | 526.9 | 506.8 | 1062.4 | 11340.6 |

## Verification

The linked rerun passed 19 full native comparisons, 11 compact round trips
and seven scaled comparisons including the sequential cutoff. The Lean
projection checked 4,541 relocated addresses and rejected both changed
observations. The shim was also exercised under UBSan and bounds checks.
The linked upstream prover verified all three fixtures after JSON decoding
and binding checks. Their proof bytes matched the initial stream run exactly.
All three changed output words failed verification. The Zig CPU CLI verified
the linked inputs with zero VM execution and rejected the changed private
operand before publication. The upstream malformed private stream failure
described in RESULTS.md remains unresolved. Only trusted inputs are in scope.

| Linked upstream run | Prove s | Round trip and bind ms | Verify ms |
| --- | ---: | ---: | ---: |
| proof_output | 21.627 | 20.19 | 9.16 |
| proof_stwo | 20.285 | 40.95 | 25.78 |
| proof_no_ecop | 23.258 | 58.59 | 27.11 |

Use the Makefile pins with GCC 14.2 -O3, Zig 0.15.2 ReleaseSafe for admission
and nightly-2026-11-30 Rust release with LTO off and 32 codegen units.
The separate Rust proof build retained the low optimization overrides,
256-unit exceptions and stack settings in RESULTS.md. The Zig CPU proof
binary retained its diagnostic ReleaseSmall build with generated C writers
at -O0. No production proof timing or cross-verifier claim follows.

## End to end through verified proof publication

Each route starts from the compiler artifact, launches the VM, stages compact
bytes, runs the same Zig CPU CLI with verification enabled and waits for
exit. Three paired runs per fixture, alternating first producer, two Rayon
threads and CPUs 2–7. One prover invocation exited without a diagnostic after
the first fixture. It had no complete pair and contributed no timing. The
other two fixtures ran again under the same settings. The interruption
remains unexplained.

| Fixture | Linked s | Native s | Speedup | Native preparation ms | Native proving s |
| --- | ---: | ---: | ---: | ---: | ---: |
| proof_output | 5.005 | 4.753 | 0.950× | 3.50 | 4.687 |
| proof_stwo | 5.994 | 5.744 | 0.958× | 7.90 | 5.610 |
| proof_no_ecop | 6.538 | 6.650 | 1.017× | 8.46 | 6.516 |

All nine pairs matched compact bytes, verified public data and proof SHA-256.
The first linked Zig proof per fixture also matched the upstream Rust
proof's public data, including the full program and output.

Summing the fixture medians gives 17.536 s linked and 17.147 s native
(0.978×). Variation within a fixture exceeded the observed difference.
There is no demonstrated proof-inclusive speedup. Native preparation through
compact staging summed to 19.86 ms, about 0.12% of the total. Even removing
this stage completely would leave over 17 s in this sample. Reaching 10×
would require changes to the shared prover, which accounts for roughly 98%
of the native total, and new qualification on representative workloads.

Two additional Zig regression attempts were killed by signal 9 during
proof_stwo. After moving scratch data off tmpfs, a full replay passed all
three proofs, the negative checks and dense comparisons. The signal alone
does not establish its cause. Keep peak memory qualification open.
