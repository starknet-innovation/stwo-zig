# The executable links only C dependencies. Tests need Python 3.
CVM ?= ../../../../cairo-vm-c
PIN := 5b2aa726409871adc9d6fcc09175d640b5119dfb
OUT ?= build
VM := $(OUT)/vm
CFLAGS ?= -O3
PKGS := libarchive json-c libcrypto
.PHONY: all check FORCE
all: $(OUT)/snos-c

$(VM)/.ready: Makefile
	mkdir -p "$(VM)"
	git -C "$(CVM)" archive -o "$(abspath $(OUT))/cvm.tar" $(PIN)
	tar xf "$(OUT)/cvm.tar" -C "$(VM)"
	touch $@

$(OUT)/snos-c: snos.c $(VM)/.ready FORCE
	$(MAKE) -C "$(VM)" build/libcvm.a CFLAGS="$(CFLAGS)"
	$(CC) -std=c11 -Wall -Wextra -Werror $(CFLAGS) -I$(VM)/include $$(pkg-config --cflags $(PKGS)) $< $(VM)/build/libcvm.a $$(pkg-config --libs $(PKGS)) -o "$@"

check: all
	python3 check.py "$(OUT)/snos-c" $(CASES)
