# Isolate the new upstream pin. Never edit either supplied Git checkout.
SHELL := /bin/bash
HERE := $(abspath .)
ROOT := $(abspath ../../..)
OUT ?= $(HERE)/target
P := 27d1eff8e5cb5bc122382062a49d119fbee8e148
C := 60f998799388efde91d53a284fa9e6e3a8f2f85d
export RAYON_NUM_THREADS ?= 2
export CARGO_BUILD_JOBS ?= 1
export CARGO_TARGET_DIR := $(OUT)/cargo
export CVM_LIB_DIR := $(OUT)/c/build
BUILD := cargo build --locked --release -p cvm-bridge
.PHONY: all check proof
all: $(OUT)/export $(OUT)/admit $(OUT)/cvm-bridge

$(OUT)/c/.ready:
	mkdir -p $(@D)
	set -o pipefail; git -C "$(CVM)" archive $(C) | tar -x -C $(@D)
	touch $@
$(CVM_LIB_DIR)/libcvm.a: $(OUT)/c/.ready
	$(MAKE) -C $(OUT)/c build/libcvm.a
$(CVM_LIB_DIR)/libsession.a: session.c $(CVM_LIB_DIR)/libcvm.a
	$(CC) -std=c11 -O3 -Wall -Wextra -Werror -I$(OUT)/c/include -c $< -o $(OUT)/session.o
	$(AR) rcs $@ $(OUT)/session.o
$(OUT)/export: export.c $(CVM_LIB_DIR)/libcvm.a
	$(CC) -std=c11 -O3 -Wall -Wextra -Werror -I$(OUT)/c/include -I$(OUT)/c/tools \
	    $< $(OUT)/c/tools/compiler.c $(OUT)/c/build/libcvm.a -o $@

$(OUT)/admit: admit.zig Makefile
	mkdir -p $(OUT)
	zig build-exe -OReleaseSafe -femit-bin=$@ --dep cairo -Mroot=$< \
	    --dep stwo_core -Mcairo=$(ROOT)/src/frontends/cairo/mod.zig -Mstwo_core=$(ROOT)/src/waist/core/mod.zig

$(OUT)/p/.ready: adapter.patch
	mkdir -p $(@D)
	set -o pipefail; git -C "$(PROVING)" archive $(P) | tar -x -C $(@D)
	cd $(@D) && patch -p1 --fuzz=0 < $(HERE)/adapter.patch
	touch $@

$(OUT)/p/crates/cvm/compact.rs: $(OUT)/p/.ready Cargo.toml.in main.rs raw.rs proof.rs build.rs session.rs ../src/compact.rs
	mkdir -p $(@D)
	cp Cargo.toml.in $(@D)/Cargo.toml
	cp *.rs $(@D)
	# The new adapter rejects generic instructions. Keep the frozen empty slot.
	grep -qx '        &states.generic_opcode,' ../src/compact.rs
	sed 's/\&states.generic_opcode,/\&Vec::new(),/' ../src/compact.rs > $@

$(OUT)/cvm-bridge: $(OUT)/p/crates/cvm/compact.rs $(CVM_LIB_DIR)/libsession.a
	cd $(OUT)/p && $(BUILD)
	cp $(CARGO_TARGET_DIR)/release/cvm-bridge $@
check: all
	python3 check.py $(OUT)/c/bench $(OUT)
proof: $(OUT)/export $(OUT)/admit $(OUT)/p/crates/cvm/compact.rs $(CVM_LIB_DIR)/libsession.a
	cd $(OUT)/p && $(BUILD) --features proof
	cp $(CARGO_TARGET_DIR)/release/cvm-bridge $(OUT)/cvm-bridge
	ulimit -s 65536 && RUST_MIN_STACK=16777216 PROVE=1 python3 check.py $(OUT)/c/bench $(OUT)

# Minimal replay without building Mathlib. Use the exact executable definitions
# from Cairo VM Lean, including its original Contracts and canonical felt check.
L := 2cf42ed9cf2fddffc67ff3e4f91beff8c219d25e
.PHONY: correspondence
correspondence: all
	mkdir -p $(OUT)/lean/CairoVM/Memory
	set -o pipefail; git -C "$(CAIRO_LEAN)" archive $(L) CairoVM/Contracts.lean \
	    CairoVM/Field.lean CairoVM/Memory/Relocation.lean | tar -x -C $(OUT)/lean
	cd $(OUT)/lean && { echo 'import Std'; cat CairoVM/Contracts.lean; \
	    echo 'namespace CairoVM.Felt'; \
	    sed -n '/^def ofCanonical? /,/^\/-- Mathlib/{ /^\/-- Mathlib/!p; }' CairoVM/Field.lean; \
	    echo 'end CairoVM.Felt'; \
	    sed -n '/^namespace CairoVM.Relocation/,/^private def unpack /{ /^private def unpack /!p; }' CairoVM/Memory/Relocation.lean; \
	    echo 'end CairoVM.Relocation'; } > projection.lean
	cd $(OUT)/lean && mv projection.lean CairoVM/Memory/Relocation.lean && \
	    lean -o CairoVM/Memory/Relocation.olean CairoVM/Memory/Relocation.lean
	LEAN_PATH=$(OUT)/lean LEAN_CHECK=$(HERE)/Check.lean python3 check.py $(OUT)/c/bench $(OUT)
