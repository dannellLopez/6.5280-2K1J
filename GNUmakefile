CC ?= cc
MGBA_PREFIX ?= /usr
CPPFLAGS += -I$(MGBA_PREFIX)/include
CFLAGS ?= -O2 -Wall -Wextra
LDFLAGS += -L$(MGBA_PREFIX)/lib -Wl,-rpath,$(MGBA_PREFIX)/lib

build/emulayer-worker: native/worker.c
	mkdir -p build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(LDFLAGS) -lmgba -o $@

test: build/emulayer-worker
	python3 -m pytest
.PHONY: test
