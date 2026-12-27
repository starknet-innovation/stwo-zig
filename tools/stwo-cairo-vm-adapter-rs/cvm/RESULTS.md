# Initial stream qualification record

For the linked execution path, see [the follow-up benchmark](BENCHMARK.md).

The reference is starknet-innovation/stwo-zig at 98a1d626598796a51f50ee7f51bde892068d25e7
(merged #535). Cairo VM C at 60f9987 includes #29 and #31. The program files
come from its bench directory and identify cairo-lang 0.14.0.1. No recompilation
was needed. The comparison uses proving 27d1eff8 and its locked cairo-vm 4.0.2.
The installed product still pins stwo-cairo 82f21252, cairo-vm 3.2.0 and
execution runner 5a7c5ede. The local patch leaves those dependencies in place.

## Checks performed

Both layouts passed for proof, proof_exact, proof_sparse, proof_offsets,
proof_output, proof_elsewhere, proof_blake, proof_qm31 and proof_no_ecop.
Only all_cairo_stwo accepts proof_stwo, as expected. This gives 19 successful
native Rust comparisons, including the fully adapted inputs. The first four
programs lack an output builtin. Eight compact exports therefore fail closed.
All 11 remaining exports match native bytes and round-trip through the Zig
frontend. The lightweight Lean projection matched 4,541 address calculations
and rejected both altered observations. No full Mathlib build was performed.

The upstream Rust prover used CanonicalSmall and Blake2s. The verifier
accepted the JSON round trips after program, output and commitment checks.
The public words in check.py are fixed from Rust-matched fixture runs.
All three changed public outputs failed verification with ProofOfWork.
Times below are single diagnostic runs in seconds or milliseconds as labeled.

| Fixture | Layout | Proof bytes | Prove s | JSON and binding ms | Verify ms |
| --- | --- | ---: | ---: | ---: | ---: |
| proof_output | all_cairo_stwo | 2,085,012 | 19.412 | 17.66 | 8.61 |
| proof_stwo | all_cairo_stwo | 6,282,081 | 18.016 | 38.00 | 27.22 |
| proof_no_ecop | stwo_no_ecop | 5,068,077 | 22.483 | 31.74 | 19.98 |

The suite checks explicit failures and empty output for truncated or extended
streams, oversized counts, noncanonical words, bad pointers, wrong reservations,
modified trace, program or public data and partial builtin instances. The
native comparison detects a changed Pedersen result, a private operand and an
output word. The original digest catches the modified private operand before
adaptation. In a separate diagnostic, passing the malformed operand through
with its own matching digest terminated the prover process with SIGSEGV even
with a 64 MiB stack. This remains unresolved. It is neither a clean constraint
error nor verifier rejection. Never use this path for untrusted inputs.
The all-builtin valid proof originally overflowed an 8 MiB stack under the
low-optimization build. The proof target now sets the larger stack.

## Stage medians

15 pairs per fixture, alternating process order, shared warm filesystem caches.
Values are microseconds unless marked otherwise. The trace measurement
includes VM execution, capture and finalization. Rust uses secure execution.
The C path separately decodes the reference program for validation. Both
paths use identical compact writing and the same Zig read and re-encode check.

| Stage | proof_output | proof_stwo | proof_no_ecop |
| --- | ---: | ---: | ---: |
| Rows | 9 | 300 | 269 |
| C setup | 106.57 | 258.92 | 300.51 |
| C traced run and finish | 12.16 | 202.95 | 254.49 |
| C public addresses and export | 18.41 | 69.98 | 63.53 |
| Raw bytes | 1,725 | 30,719 | 26,649 |
| Bridge program load | 92.37 | 404.03 | 678.33 |
| Witness import | 22.91 | 65.14 | 60.40 |
| Builtin padding | 3.29 | 7.46 | 7.27 |
| Relocation | 3.71 | 43.27 | 64.24 |
| Size comparison | 0.18 | 0.20 | 0.21 |
| Memory builder | 29.69 | 109.96 | 175.65 |
| Opcode grouping and memory finish | 288.55 | 316.07 | 319.57 |
| Bridge compact write | 6.99 | 28.51 | 64.36 |
| Native program load | 90.93 | 384.54 | 502.33 |
| Native traced run and finish | 41.44 | 297.31 | 173.78 |
| Native adaptation | 362.53 | 530.52 | 654.42 |
| Native compact write | 8.72 | 27.38 | 50.20 |
| Compact bytes | 1,100 | 13,664 | 13,200 |
| Zig process wall | 827.06 | 1,876.46 | 2,062.46 |
| C path through Zig, ms | 5.062 | 8.197 | 8.862 |
| Native path through Zig, ms | 3.671 | 5.265 | 6.065 |

Totals are medians of per-pair sums of fresh child wall times. They include
process launch and teardown, excluding Python file staging between processes.
One Zig check per identical byte pair is shared by both sums. C executes
faster on two fixtures. The extra process, serialization and program decoding
leave the complete C path slower on all three. Per-child wait4 peak RSS
medians of 12,160 to 12,416 KiB reflect the launcher footprint. They cannot
isolate incremental memory. No true cold-cache, persistent-worker, trace-only
or allocator peak measurements were made.

Linux x86-64, shared Xeon Platinum 8573C, 9 visible CPUs, two Rayon threads,
GCC 14.2 -O3, Zig 0.15.2 ReleaseSmall -fno-llvm for admission, Rust nightly
2026-11-30 (2be539647). The local release build disabled LTO and used 16
codegen units. To limit compiler memory, stwo-cairo-prover used opt-level 0,
cvm-bridge used 1, both with 256 units and -Zfewer-names=yes -Ztime-passes
-Zmir-opt-level=0 -Zshare-generics=no. The Makefile defaults to ordinary
locked release settings. Proof runs used a 64 MiB stack, 16 MiB worker stack
setting, CPUs 4 through 8 and shared host resources. No production timing claim.

## Stwo-zig CPU verification

The original manifests rejected the installed topology with AssetDigestMismatch.
The reader, vector index and actual file independently agree on 763e2ad6.
Both profiles still named 366c12c9. The patch corrects the references and
updates the affected manifest entries. No asset or validation rule changed.

The CPU CLI proved and verified all three compact inputs. Its reports record
zero execution time, verification requested and Zig verification true. With a
changed private multiplication operand, the Zig proving path returned
InvalidMultiplicityKey and published no proof. This occurred before verification.
The Rust and Zig proof formats and protocol revisions differ.

| Fixture | Proof bytes | Prove s | Verify ms |
| --- | ---: | ---: | ---: |
| proof_output | 1,687,455 | 7.885 | 11.95 |
| proof_stwo | 4,966,267 | 7.498 | 31.67 |
| proof_no_ecop | 4,068,811 | 7.853 | 26.00 |

The diagnostic CLI used ReleaseSmall on CPUs 0 through 3 with the generated C
witness writers compiled at -O0 locally to bound compilation. The published
patch retains -O3. The full installation target failed because the offline
Cargo cache lacked cairo-program-runner-lib at 5a7c5ede. Its independently
built CPU executable consumed compact input directly. No sidecar or VM rerun
was involved. These timings do not compare equivalent prover configurations.

## Remaining gates

Pending work includes Cairo 1 and hints, executable wrappers, SNOS and Virtual
OS, bootloader PIEs, aggregation and recursion, independent OxCairo comparison,
full source-level correspondence, qualified host and GPU checks, upstream
review and the repository release gates. The parent issue remains open.

Both profile variants passed CPU inspection after the manifest update.
All three pairs of serialized proofs have identical claim.public_data,
including the safe call, segments, program, output, initial and final states.
The focused source-conformance, vector ownership, Cairo benchmark and topology
unit tests passed (48 total). The repository-wide formatting check flags the
unchanged native_recursion_recipe.zig. Source conformance reports expired and
undeclared STWO flags. The RV64 release gate was not run.
