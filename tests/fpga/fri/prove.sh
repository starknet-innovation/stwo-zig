#!/usr/bin/env bash
# Run the software prover with both simulated RTL fold engines. Requires Linux.
set -euo pipefail
cd "$(dirname "$0")/../../.."
src="$PWD/tests/fpga/fri"
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
verilator=$(command -v verilator || command -v verilator-cli)
if [[ ${1:-} == --check ]]; then
    zig fmt --check "$src/backend.zig" "$src/proof.zig" "$src/merkle.zig"
    for w in 4 8; do
        "$verilator" --lint-only --top-module fold_stream "-GW=$w" "$src/fold_pair.sv" "$src/fold_stream.sv"
    done
    "$verilator" --lint-only --top-module merkle_tile "$src/blake_stream.sv" "$src/merkle_tile.sv"
    "$verilator" --lint-only "$src/merkle_gather.sv"
    exit 0
fi
for w in 4 8; do
    "$verilator" --cc --build --exe --output-split 0 --top-module fold_stream --prefix "Vfold$w" \
        "-GW=$w" --Mdir "$build/obj$w" -CFLAGS "-fPIC -DFIELD_WORDS=$w" \
        -LDFLAGS "-shared" -o "$build/libfold$w.so" "$src/fold_pair.sv" \
        "$src/fold_stream.sv" "$src/stream_transport.cpp"
done
"$verilator" --cc --build --exe --output-split 0 --top-module merkle_tile --Mdir "$build/hash" \
    -CFLAGS "-fPIC" -LDFLAGS "-shared" -o "$build/libfrihash.so" "$src/blake_stream.sv" "$src/merkle_tile.sv" "$src/hash_transport.cpp"
"$verilator" --cc --build --exe --output-split 0 --top-module merkle_gather --Mdir "$build/gather" \
    -CFLAGS "-fPIC" -LDFLAGS "-shared" -o "$build/libfrigather.so" "$src/merkle_gather.sv" "$src/gather_transport.cpp"
zig test -lfrigather -lfrihash -OReleaseSafe -lc -L"$build" -rpath "$build" -lfold4 -lfold8 \
    --dep stwo_core --dep stwo_prover_engine --dep stwo_backend_contracts --dep cairo_trace -Mroot="$src/proof.zig" \
    --dep stwo_core --dep stwo_prover_engine --dep stwo_backend_contracts -Mcairo_trace=src/frontends/cairo/prove_trace.zig \
    --dep stwo_core --dep stwo_backend_contracts --dep stwo_prover_api \
    -Mstwo_prover_engine=src/engine/prover/mod.zig -Mstwo_core=src/waist/core/mod.zig \
    --dep stwo_core -Mstwo_backend_contracts=src/waist/backend/mod.zig \
    --dep stwo_core -Mstwo_prover_api=src/waist/prover_api/mod.zig
