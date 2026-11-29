.PHONY: all engine bench verify install clean

all:
	$(MAKE) -C src/roccoro/csrc all

engine:
	$(MAKE) -C src/roccoro/csrc roccoro-engine

bench:
	$(MAKE) -C src/roccoro/csrc kokoro_bench_hip

verify:
	$(MAKE) -C src/roccoro/csrc verify_fixture

install:
	$(MAKE) -C src/roccoro/csrc install

clean:
	$(MAKE) -C src/roccoro/csrc clean
