# FPGA feasibility of a Stwo FRI pair

A PCIe sidecar for one fold is a poor first performance target. A resident
fold-and-commit worker is worth timing on hardware. The experiment implements
the arithmetic boundary for both fields and asks how fast a board would have
to run to beat the existing worker. No board or GPU time was used.

## What executes

At base `383eb84068c753c605ab70d8a82b6bee9b8eb735`,
[RV64 PCS](../../../src/backends/cuda/native/rv64/pcs.cu) consumes eight
coordinate-major OM31 planes and fuses up to four fold levels. The
[quartic CUDA fold](../../../src/backends/cuda/native/fri/fold.cu) also has
fused paths. Both evaluate (a+b) + alpha*t*(a-b) for one pair.
The RTL accepts two field elements, the challenge and an externally selected
inverse twiddle per accepted cycle. Width 4 implements QM31; width 8 implements
OM31 with v²=u. The two register stages stall together. Column addressing,
circle twiddle selection, optional previous-output accumulation, multi-level
scheduling, Merkle commitment and transcript feedback belong to the enclosing
engine. Existing CUDA already avoids writing intermediate fused levels to HBM.

The multiplier uses a 31×31 product, Mersenne reduction and three variable
products per quadratic tower step. A pair requires 4+9 or 8+27 variable base
products. For canonical operands, a nonzero product cannot be a multiple of
the prime. After adding the upper and lower halves, an end-around carry
therefore gives the canonical residue. The compile-time comparison variant
uses the usual conditional subtraction. Both variants accept the same inputs.

## Reproduce

Run from the repository root with Verilator 5, a C++20 compiler and Python 3:

```sh
python3 scripts/dev_test.py tests/fpga/fri/fold_pair.sv
python3 tests/fpga/fri/replay.py
```

Each width replays 432 pinned Rust line-fold pairs from
`vectors/waist/fields.json` (embedded in the quartic subfield for OM31)
and 3,664 deterministic synthetic pairs, including full-width basis products
and near-modulus operands. An independent schoolbook tower using integer
remainder supplies synthetic answers. The scoreboard checks bubbles, stalls,
word order and output validity. The experiment consumed all 4,096 pairs per
width with both reducer variants. Verilator wheel 5.48.0, GCC on x86-64.
For the baseline repeat the Verilator build with `-DFRI_COMPARE_REDUCER`.

Technology map with Yosys/Slang (pyosys 0.71.post40) from this directory.
Use W=4 or W=8 and add `-DFRI_COMPARE_REDUCER` to read_slang for the baseline:

```text
read_slang --top fold_pair -G W=8 fold_pair.sv
synth_xilinx -family xcup -top fold_pair -noiopad
stat
```

| One pair lane | DSP48E2 | Flip-flops | Estimated logic cells, conditional subtract | Estimated logic cells, end-around carry |
|---|---:|---:|---:|---:|
| Cairo QM31 | 52 | 498 | 2,726 | 2,381 (−12.7%) |
| RV64 OM31 | 140 | 994 | 8,064 | 7,185 (−10.9%) |

These are mapped resources per lane before board placement, routing, shell,
HBM controllers or replicated-lane congestion. The extension multiply has a
long combinational path. An initiation interval of one in RTL specifies no
achievable clock frequency.

## Copy roofline and decision

For N input rows, W coordinates and k fused line levels, M=N/2^k. A host-staged
job moves 4W(N+M) bytes assuming resident twiddles. Compulsory column traffic
on the board is the same volume; a streaming design reading one 4-byte twiddle
per pair adds 4(N-M). A cached/generator design can change twiddle traffic.
Ignore alignment, padding, alpha setup, packing, protocol and hash traffic here.
N=2^20 below is a sensitivity point. The repository's RV64 FRI fixture includes
degree 17 + blowup 2 (2^19 rows), which halves these byte counts.

| Field | Fused levels | Host payload MiB | Board stream MiB | Serial host DMA at 16 GB/s | Board stream at 200 GB/s |
|---|---:|---:|---:|---:|---:|
| Cairo QM31 | 1 | 24 | 26 | 1.573 ms | 0.136 ms |
| RV64 OM31 | 1 | 48 | 50 | 3.146 ms | 0.262 ms |
| Cairo QM31 | 4 | 17 | 20.75 | 1.114 ms | 0.109 ms |
| RV64 OM31 | 4 | 34 | 37.75 | 2.228 ms | 0.198 ms |

Both bandwidths are assumptions, in decimal GB/s. Host DMA assumes sequential
upload and download; overlapping tiles need separate directional timings.
At an assumed 250 MHz and one pair per cycle, one lane takes 2.097 ms to do
one level, or 3.932 ms for four levels. With eight ideal lanes these fall to
0.262 and 0.492 ms. The resident lower bound is the larger of compute and
stream time. Even in this optimistic example arithmetic matters at four levels.
The model assumes continuous transfers and excludes packet overhead. A 32 MiB
prefaulted host memmove on a Xeon Platinum 8573C took 2.949 ms (median of 11).
That exercises the copy control and says nothing about F2 PCIe throughput.

The [RV64 transfer census](../../../design/riscv/rv64-m9-io-streaming.md)
reports 28.39 GB H2D and 167.5 GB D2D for warm block 24628607 across two
5090s. D2D is already resident. Summed copy durations are not recoverable
wall time. The [Cairo service campaign](https://github.com/starknet-innovation/proving-service/blob/main/docs/H200_512_CAMPAIGN_REPORT.md)
includes ingress and recursive wrapping. Neither profile supplies an isolated,
nonoverlapping FRI share for a current full job. If that share is f, speeding
it up by s gives at most 1/(1-f+f/s) before new transfer costs. At 10× kernel
speed, a 2× whole-job gain needs at least 55.6% eligible critical-path time.

**Board acceptance.** Time empty dispatch and pinned H2D/D2H individually,
then resident HBM copy and this fold using identical coordinate-major slabs.
Sweep 2^14–2^20 rows, both widths and real strides; record cold/warm clocks,
resource use, achieved timing and medians/p95. Compare GPU-resident and
host-to-host times separately. Replay an accepted RV64 PCS fixture and a
Starknet PIE through the service verifier, including root and public output.
Profile whole-job critical-path share on both before extending the design.
If a staged fold loses, test keeping columns on the board through fold,
BLAKE2s leaf hashing and tree commitment; release the root for the next
transcript challenge. Select on verified wall time and cost per proof.

## Run a proof with the experimental backend

On Linux with Zig 0.15.2, Verilator 5, make and a C++20 toolchain:

```sh
bash tests/fpga/fri/prove.sh
```

The command links the normal Zig prover to Verilated instances of the fold and
BLAKE2s peripherals. It checks CPU proof and transcript equality, fresh verifier
acceptance and rejection of altered openings for nonconstant, 1,024-row FRI
inputs. The Cairo test proves and verifies the repository's 32,768-row
Fibonacci register trace. Set `STWO_FPGA_TRACE` to select another binary trace.

| Verified workload | RTL butterflies | Fold payload bytes | Fold cycles | Hash leaves | Hash parents | Single-lane hash cycles | Four-lane subtree cycles |
|---|---:|---:|---:|---:|---:|---:|---:|
| QM31, step 1 | 1,022 | 53,600 | 1,870 | 2,044 | 2,035 | 45,786 | 12,473 |
| QM31, step 4 | 1,022 | 39,584 | 1,627 | 276 | 273 | 6,171 | 1,719 |
| OM31, step 1 | 1,022 | 103,168 | 1,809 | 2,044 | 2,035 | 45,786 | 12,473 |
| OM31, step 4 | 1,022 | 75,136 | 1,560 | 276 | 273 | 9,155 | 2,482 |
| Cairo register trace, QM31 | 65,534 | 3,424,352 | 118,798 | 262,140 | 262,123 | 5,877,594 | 1,579,288 |

The harness also reconstructs native RV64 FRI oracle case 1 from
`src/integrations/riscv_cuda/rv64_fri_fixture_main.zig` using the same seed,
channel tag, degree log 12, blowup log 2, fold step 4 and 256 queries. The
16,384-row proof retired 16,380 butterflies in 24,727 fold cycles and
4,368 leaves plus 4,365 parents in 38,561 hash cycles. It matched the CPU
proof and transcript and rejected an altered opening.

Bytes count accepted fold-port payload including padded beats and challenge headers.
The previous two-input-beat protocol used 163,520 bytes in each small FRI case.
Cycles are per-engine simulation counts under deterministic backpressure. Hash
batches and fold batches execute separately. Counts exclude construction and
teardown of the simulator, host packing and twiddles, PCIe, HBM and verifier time.

**Fold interface.** For W=4 or 8, input beats contain 2W little-endian 32-bit
word lanes, output beats contain W. The host supplies canonical M31 limbs.
The first header carries W challenge limbs followed by the pair count (bits
0–7) and number of levels (bits 8–10). Each level receives packed twiddles,
then only the first level receives adjacent input row pairs. Later headers
carry the new challenge and zero geometry. TLAST closes the last input beat.
The output is the final folded tile. Even and odd banks retain intermediate
rows across up to four levels and 128 initial pairs. Invalid geometry or
TLAST latches a fault until reset. Tests exercise stalls, dropped or premature
TLAST, reset with a pending output, and successive requests.

**Commitment interface.** The `merkle_tile` command specifies the log row count
(0–7), words per row (1–32), prefix mode and two seeds. The host packs each
row into one or two zero-padded 64-byte beats. Four BLAKE2s lanes process
consecutive rows in round-robin order. The controller derives block lengths
and finalization, retires digests in order, and reads pairs of child digests
from even and odd local banks for subsequent levels. A tile returns every
digest level by level, ending with its root. Host opening storage receives all
digests. For trees above 128 leaves the host submits pairs of tile roots as
input to the next group. Unsupported profiles, mixed heights and wider rows
go through the original committer.

In the Cairo trace run 261,097 of 262,123 parents took both children directly
from the tile. This eliminated 16,710,208 bytes of 64-byte hash-input beats.
263,166 external input beats and 524,263 output digests still crossed the
simulated hash ports. These figures exclude command and sideband signals.
The current model still transfers folded values via host memory before hashing.

The tests compare every tree layer to the CPU, including the 64-byte hash
boundary, trees spanning multiple tiles and unsupported shapes. Raw protocol
tests reset a stalled output, recover from malformed commands and run successive
commands. A full 128-leaf single-block tile has a regression limit of four
cycles per retired digest, including deterministic port stalls.

**Hardware experiment.** Map `fold_stream` plus `fold_pair.sv` and
`merkle_tile.sv` plus `blake_stream.sv` into a board shell. Measure DMA and dispatch first, then
compare host-mediated commitments against feeding resident fold output directly
into hash lanes and retaining tree levels in device memory. Record routed
clock, hash throughput, bytes crossing PCIe and verified end-to-end wall time.
The current harness covers RV64's OM31 FRI and the generic Cairo trace AIR.
Full RV64 guest proofs and official Cairo AIR/PIE service proofs require
separate qualification.

Independent UltraScale+ technology maps (Yosys/Slang, no placement or shell):

| Top | Estimated logic cells | Flip-flops | DSP48E2 | Distributed RAM primitives |
|---|---:|---:|---:|---|
| Fold tile W=4 | 2,589 | 666 | 52 | 18 RAM32M16 + 36 RAM64M8 |
| Fold tile W=8 | 7,544 | 1,285 | 140 | 36 RAM32M16 + 72 RAM64M8 |
| BLAKE2s lane | 5,068 | 1,287 | 0 | 0 |
| Four-lane Merkle tile | 21,541 | 7,789 | 0 | 74 RAM64M8 |

The twiddle buffer writes one aligned packed beat per address. Before packing,
the same controller inferred 7,453 and 11,550 estimated logic cells for W=4
and W=8. To reproduce, use the kernel synthesis commands above with top
`fold_stream` and both fold source files, or top `blake_stream` and its single
source file with no W override. For the complete hash tile, read
`blake_stream.sv merkle_tile.sv` and select top `merkle_tile` in both passes.
