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
The model covers fused scheduling; the RTL implements one pair. A 32 MiB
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

The command builds two Verilated AXI4-Stream peripherals and links them to
the normal Zig FRI prover through its existing backend hooks. The host owns
the transcript, Merkle trees, twiddle generation and openings. The backend
packs at most 128 pairs per call, clocks the selected RTL peripheral and uses
its returned coordinates in the next prover layer. A missing transport or
incomplete packet fails the run. Source and destination widths are fixed at
512 and 256 bits respectively; the supported host supplies canonical limbs.
Two input beats and one output beat per pair mean **160 bytes of stream payload
per pair** in this first implementation, including repeated challenges and
padding. This exceeds the earlier ideal column traffic model. The stream
accepts at most one pair every two cycles. These are reasons to try retaining
the challenge, and then whole columns, when optimizing a board implementation.

Two experiments run by default:

- Full FRI commit/open/verify for 1,024-row nonconstant polynomials in the
  four- and eight-coordinate fields, with fold steps 1 and 4. Every run checks
  exactly 1,022 completed RTL pairs, compares all proof fields and the final
  transcript with the CPU reference, then verifies with a fresh verifier.
  Changing a queried value must produce the expected commitment rejection.
  The OM31 case exercises the field and FRI prover used by RV64. A complete
  RV64 guest or block proof is a subsequent integration target.
- The repository's generic Cairo register-trace prover reads `fib.trace`,
  proves the 32,768-row trace through the PCS with 65,534 simulated RTL pairs
  and verifies the resulting STARK. Set `STWO_FPGA_TRACE` to an absolute
  binary Cairo VM trace path to try another input. The trace AIR exercises
  pc/ap/fp commitments; qualification against the official Cairo AIR and
  Starknet PIE service requires a separate run. The test parameters are for
  functional parity.

For a physical build, the synthesizable top is `fold_stream` plus
`fold_pair.sv`. Instantiate W=4 or W=8, attach clock/reset and streaming
DMA in the board shell, and replace the Verilator transport with that DMA
driver. The stream handshake and packet order are implemented and exercised
under output backpressure. This PR has no AWS AFI, board measurements or
physical deployment. Simulator wall time is not a board-speed estimate.
