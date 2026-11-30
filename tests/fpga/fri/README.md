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

| Verified workload | Fold payload bytes | Fold cycles | Prior four-lane hash cycles | Resident commit cycles |
|---|---:|---:|---:|---:|
| QM31, 1,024 rows, step 1 | 53,600 | 1,870 | 12,473 | 5,606 |
| QM31, 1,024 rows, step 4 | 23,392 | 1,066 | 1,719 | 939 |
| OM31, 1,024 rows, step 1 | 103,168 | 1,809 | 12,473 | 5,606 |
| OM31, 1,024 rows, step 4 | 42,752 | 990 | 2,482 | 1,276 |
| Cairo register trace, 32,768 rows | 3,424,352 | 118,798 | 1,579,288 | 456,939 |
| RV64 FRI case 1, 16,384 rows | 677,312 | 15,639 | 38,561 | 15,238 |
| RV64 FRI case 5, 524,288 rows | 21,670,912 | 500,266 | 1,232,232 | 478,155 |

The native RV64 oracle cases use the same coefficient seed, channel tag,
degree, blowup, fold step and 256 queries as
`src/integrations/riscv_cuda/rv64_fri_fixture_main.zig`. Both cases matched
the CPU proof and transcript, passed verification and rejected a changed
opening. The four-lane reference for case 5 was replayed with the same inputs
using the tile and host adapter from commit `5b2445fb`.

Bytes count accepted fold-port payload including padded beats and challenge headers.
The previous two-input-beat protocol used 163,520 bytes in each small FRI case.
Cycles are per-engine simulation counts under deterministic backpressure. Hash
batches and fold batches execute separately. Counts exclude construction and
teardown of the simulator, host packing and twiddles, PCIe, HBM and verifier time.

**Fold interface.** For W=4 or 8, input beats contain 2W little-endian 32-bit
word lanes, output beats contain W. The host supplies canonical M31 limbs.
The first header carries W challenge limbs followed by the pair count (bits
0–7) and number of levels (bits 8–10). Send the header and packed twiddles
for **all levels first**, then the source row pairs. Later headers have zero
geometry. TLAST belongs to the final source row. Use the matching transport
and RTL from the same commit when loading an image.

The first lane folds adjacent inputs. The second remembers one output and folds
it with the next, using the independent challenge and twiddle for that level.
Three- and four-level transactions keep only the two-level result in local
banks and drain a second pass. Both lanes stall together. A geometry or framing
fault stays latched until reset. The tests interrupt a two-level packet with
nonzero results held and check subsequent jobs for stale output.

For first-layer steps 2–4 the normal prover draws one transcript challenge,
uses the circle y-coordinate for the first butterfly and the line x-coordinates
for its successors, and returns the whole group's final rows. The remaining
layers use the existing commitment and opening schedule. Audited runs use
the separate fold route and retain their existing completeness semantics.
Twiddle generation walks the bit-reversed tile's strided coset; one batch
inverse covers all levels in a tile. Coordinate and inverse scratch each have
capacity 255 field words, independent of the proof size.

| RV64 fixture 5 configuration | Fold bytes | Simulated fold cycles | DSPs per OM31 tile |
|---|---:|---:|---:|
| Previous split first fold | 38,251,520 | 791,015 | 140 |
| Fused first fold, original lane | 21,670,912 | 646,631 | 140 |
| Fused first fold, two lanes | 21,670,912 | 500,266 | 280 |

The software fusion alone removes 16,580,608 fold-port bytes. The second
lane reduces latency at the cost of 140 more DSPs in OM31. The generic Cairo
fixture uses step 1 and retires the same work in the same cycle count. Compare
one-job latency, parallel jobs per device, and energy on the chosen board.

**Commitment interface.** The command supplies log row count (0–10), words
per row (1–32), prefix mode, aligned tree-relative heap base and two seeds. Each 64-byte beat is zero-padded.
For a two-block row the sender supplies block zero of every row first, then
block one of every row. Twenty registered BLAKE2s half-rounds apply fixed
message permutations. The pipeline accepts one block per unstalled clock.
Registered reads from two child banks supply either the saved first-block
chaining value or the next pair of child digests. Sibling digests retire together into a 512-bit device store. Each tree owns
a one-based binary heap. The final singleton uses a lane mask to preserve
its neighbor. Each tile returns one root after the final store handshake.
Trees larger than 1,024 leaves submit the returned roots for upper merges.
The shell must order accepted writes before subsequent reads of the tree.

For openings, `merkle_gather` accepts a layer and 32-bit indices in query
order. A 16-entry tag queue decouples requests from ordered memory responses.
Consecutive requests to the same word reuse its response, including duplicates
and siblings in either order. The Verilator memory model uses eight clocks of
read latency and independently stalls the index, memory and result ports.

Exactly uniform trees need one leaf compression sequence and one parent hash
per level. The host checks every field word until the first mismatch, computes
each distinct digest in RTL and retains one result per height for all openings. The
Cairo trace reused 131,054 digests. Both nonconstant RV64 cases reused zero.
Physical counts appear in `leaves` and `parents`, with `reused` reported
separately. Unsupported profiles, mixed heights and wider rows still delegate
to the host. Fold-to-hash handoff still uses host memory.

Tests compare every tree layer, reject invalid inputs, cover both hash profiles,
flip the final word of a uniform candidate, stall the output and reset in
flight. The raw stream test requires 128 consecutive leaf issues and 64
paired writes at two-clock intervals on the unstalled port. The 1,024-leaf test allows at
most 1.5 clocks per digest across the whole tree, including deterministic stalls.

**Replay packed evaluations from device memory.** The experimental
`Backend(S).commitFri` entry point runs the normal prover and scopes capture
to its first tree. It enables replay for nonconstant packed QM31 and OM31
inputs at fold steps 2–4. The commitment engine writes each accepted 64-byte
input beat to a tile-relative memory address. For two-block OM31 leaves the
addresses interleave the two passes into evaluation order. Root delivery waits
for the final accepted capture and digest writes. The board shell must make
those writes visible before the fold reads. A one-beat skid buffer absorbs
short memory stalls. Uniform inputs keep the existing one-digest-per-height
path. The normal PCS entry point used by the Cairo trace remains host-fed.

After the root enters the transcript, the fold command supplies a pair address
and count. Hardware issues an ordered read burst while loading the challenge
and inverse twiddles. The model charges eight clocks from request acceptance
to the first available beat and applies backpressure. The replay port carries
one pair per beat (32 bytes for QM31, 64 for OM31). In a physical shell, split
requests at the memory controller's burst and page boundaries, and quiesce
outstanding reads before resetting. Source storage lives until the first fold
finishes and is released on both successful and failed submissions.

**Compare with CUDA.** Build the repository's `rv64-fri-fixtures` executable
and `tests/cuda/rv64/fri_smoke.cu` against the same revision of the RV64 CUDA
runtime. On the GPU host run:

```sh
rv64-fri-fixtures export fixtures
fri-smoke fixtures readbacks
rv64-fri-fixtures verify fixtures readbacks
```

For honest cases the smoke test emits `resident_tree_us`, `resident_fold_us`,
GPU name and row count. Timing events bracket each tree/fold call on its
compute stream. Upload, transcript, terminal checks, openings, readback and
verification are outside those two intervals. Retain the independent verify
result. Repeat the same fixtures on a routed board and report cold times and
warm median/p95 for each scope. For a full-prover claim also measure verified
job wall time, peak power and cost per proof on both hosts.

On the same fixtures the previous pipeline exported every physical digest.
The new host payload counts fold traffic, 64-byte commitment input beats,
32-byte tile roots, 4-byte indices and 32-byte opening replies. It excludes
command metadata, bus framing and host work. Device memory traffic is separate.

| Workload | Export all digests | Resident digests | Resident digests and input replay | Opening digests / reads |
|---|---:|---:|---:|---:|
| RV64 case 1 | 1,516,000 B | 1,349,376 B | 825,088 B | 3,128 / 1,564 |
| RV64 case 5 | 48,519,264 B | 39,913,248 B | 23,136,032 B | 9,376 / 4,688 |
| Cairo register trace | 28,596,864 B | 16,145,224 B | 16,145,224 B | 3,442 / 1,721 |

On case 5, replay removes a 16 MiB upload and adds a 16 MiB local write
and a 16 MiB local read. The aggregate payload on the arithmetic core stays
the same. A serialized bandwidth-only model breaks even when effective local
memory bandwidth exceeds twice the effective host upload bandwidth. Board
measurements must also capture burst efficiency, contention with Merkle
stores, and overlap. Replay leaves inner-layer handoffs host-mediated.

Case 5 commits in 478,155 hash clocks versus 519,403 previously. Its device
digest archive accepts 139,884 store beats and supplies 4,688 read beats,
in addition to the replay traffic above. The two
serial fold and commit stages take 978,421 clocks. For a measured CUDA
tree-plus-fold time of T microseconds, their break-even clock is 978,421/T
MHz before transfer and host work. At a hypothetical 250 MHz these stages
take 3.91 ms. Gather takes another 12,682 simulated clocks. Actual memory
latency, clock rate and overlap require measurements in the board shell.

**Hardware experiment.** Connect the fold, commitment and gather RTL to
a board shell with masked writes, ordered memory responses and DMA. Measure
dispatch, host transfers, memory traffic and independent proof acceptance.
Of the 23,136,032 remaining host bytes on case 5, 16 MiB is the initial
packed input itself. A resident upstream producer would remove that upload.
Compare this separately from keeping subsequent folded layers on device.
The current harness covers RV64's OM31 FRI and the generic Cairo trace AIR.
Full RV64 guest proofs and official Cairo AIR/PIE service proofs require
separate qualification.

To test routing before renting board time, run Vivado batch with the actual
installed part and desired clock period in ns. Each run writes a checkpoint,
utilization, route status and timing reports to a fresh directory. For example:

```sh
vivado -mode batch -source tests/fpga/fri/route.tcl -tclargs fold_stream 8 xcvu9p-flgb2104-2-i 4.0 route-fold8
vivado -mode batch -source tests/fpga/fri/route.tcl -tclargs merkle_tile - xcvu9p-flgb2104-2-i 4.0 route-hash
vivado -mode batch -source tests/fpga/fri/route.tcl -tclargs merkle_gather - xcvu9p-flgb2104-2-i 4.0 route-gather
```

The acceptance message requires completed routing and nonnegative internal
clock-to-clock setup and hold slack on the chosen part. Inspect unconstrained
I/O in the timing report. The board shell supplies external delays, DMA and
clock integration. This script's control flow was exercised offline; a Vivado
route and hardware run remain outstanding.

Independent UltraScale+ technology maps (Yosys/Slang, no placement or shell):

| Top | Estimated logic cells | Flip-flops | DSP48E2 | Tile RAM primitives |
|---|---:|---:|---:|---|
| Prior single-lane fold W=4 | 2,589 | 666 | 52 | 18 RAM32M16 + 36 RAM64M8 |
| Prior single-lane fold W=8 | 7,544 | 1,285 | 140 | 36 RAM32M16 + 72 RAM64M8 |
| Paired fold W=4 | 5,320 | 1,177 | 104 | 108 RAM32M16 |
| Paired fold W=8 | 15,387 | 2,787 | 280 | 180 RAM32M16 |
| Paired fold with replay W=4 | 5,454 | 1,211 | 104 | 108 RAM32M16 |
| Paired fold with replay W=8 | 15,576 | 2,821 | 280 | 180 RAM32M16 |
| Prior iterative BLAKE2s lane | 5,068 | 1,287 | 0 | 0 |
| Prior four-lane Merkle tile | 21,541 | 7,789 | 0 | 74 RAM64M8 |
| Prior pipelined Merkle tile | 14,974 | 16,290 | 0 | 8 RAMB36E2 |
| Resident Merkle tile | 15,307 | 17,382 | 0 | 8 RAMB36E2 |
| Resident Merkle tile with capture | 14,811 | 17,907 | 0 | 8 RAMB36E2 |
| Opening reader | 951 | 659 | 0 | 1 RAM32M16 |

The pipeline trades flip-flops and eight block RAMs for throughput and a
larger tile. Its delayed message/seed paths also map to 1,504 SRL16E and 256
SRLC32E shift registers. Estimated logic cells alone do not determine the
number of tiles that fit or the routed clock.

The twiddle buffer writes one aligned packed beat per address. Before packing,
the same controller inferred 7,453 and 11,550 estimated logic cells for W=4
and W=8. To reproduce, use the kernel synthesis commands above with top
`fold_stream` and both fold source files, or top `blake_stream` and its single
source file with no W override. For the complete hash tile, read
`blake_stream.sv merkle_tile.sv` and select top `merkle_tile` in both passes.
