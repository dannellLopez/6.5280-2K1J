CC ?= cc
MGBA_PREFIX ?= /usr
CPPFLAGS += -I$(MGBA_PREFIX)/include
CFLAGS ?= -O2 -Wall -Wextra
LDFLAGS += -L$(MGBA_PREFIX)/lib -Wl,-rpath,$(MGBA_PREFIX)/lib

build/emulayer-worker: native/worker.c
	mkdir -p build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(LDFLAGS) -lmgba -o $@

test: build/emulayer-worker codec
	python3 -m pytest
.PHONY: test

ifeq ($(shell uname -s),Darwin)
CODEC_LIB = native/libintra.dylib
else
CODEC_LIB = native/libintra.so
endif

codec: $(CODEC_LIB)

$(CODEC_LIB): native/intra.cpp native/intra.h
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -O3 -shared -fPIC -std=c++17 -DINTRA_BUILD $< -o $@ -lz -pthread

.PHONY: codec
