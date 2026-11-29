ROCM_PATH ?= /opt/rocm
HIPCC ?= $(ROCM_PATH)/bin/hipcc
DETECTED_ARCH := $(shell $(ROCM_PATH)/bin/rocminfo 2>/dev/null | grep -oE 'gfx[0-9a-f]+' | grep -v 'gfx000' | head -n 1)
ARCH ?= $(if $(DETECTED_ARCH),$(DETECTED_ARCH),gfx1151)
INSTALL_DIR ?= $(HOME)/.cache/roccoro

HIPFLAGS := -O3 -std=c++17 --offload-arch=$(ARCH) -I$(ROCM_PATH)/include
CXXFLAGS := -O3 -std=c++17 -D__HIP_PLATFORM_AMD__ -I$(ROCM_PATH)/include
LDFLAGS := -L$(ROCM_PATH)/lib -lamdhip64 -lrocblas -Wl,-rpath,$(ROCM_PATH)/lib

.PHONY: all install clean

all: roccoro-engine verify_fixture kokoro_bench_hip

kokoro_kernels.o: kokoro_kernels.hip kokoro_kernels.h
	$(HIPCC) $(HIPFLAGS) -c kokoro_kernels.hip -o kokoro_kernels.o

kokoro_engine.o: kokoro_engine.cpp kokoro_engine.h kokoro_kernels.h khip_loader.h
	g++ $(CXXFLAGS) -c kokoro_engine.cpp -o kokoro_engine.o

verify_fixture.o: verify_fixture.cpp kokoro_engine.h khip_loader.h
	g++ $(CXXFLAGS) -c verify_fixture.cpp -o verify_fixture.o

kokoro_bench_hip.o: kokoro_bench_hip.cpp kokoro_engine.h
	g++ $(CXXFLAGS) -c kokoro_bench_hip.cpp -o kokoro_bench_hip.o

kokoro_hip_cli.o: kokoro_hip_cli.cpp kokoro_engine.h
	g++ $(CXXFLAGS) -c kokoro_hip_cli.cpp -o kokoro_hip_cli.o

verify_fixture: verify_fixture.o kokoro_engine.o kokoro_kernels.o
	$(HIPCC) --offload-arch=$(ARCH) verify_fixture.o kokoro_engine.o kokoro_kernels.o $(LDFLAGS) -o verify_fixture

kokoro_bench_hip: kokoro_bench_hip.o kokoro_engine.o kokoro_kernels.o
	$(HIPCC) --offload-arch=$(ARCH) kokoro_bench_hip.o kokoro_engine.o kokoro_kernels.o $(LDFLAGS) -o kokoro_bench_hip

roccoro-engine: kokoro_hip_cli.o kokoro_engine.o kokoro_kernels.o
	$(HIPCC) --offload-arch=$(ARCH) kokoro_hip_cli.o kokoro_engine.o kokoro_kernels.o $(LDFLAGS) -o roccoro-engine

kokoro_hip_cli: roccoro-engine
	cp -f roccoro-engine kokoro_hip_cli

install: roccoro-engine
	mkdir -p "$(INSTALL_DIR)"
	install -m 0755 roccoro-engine "$(INSTALL_DIR)/roccoro-engine"
	@echo "Installed roccoro-engine (ARCH=$(ARCH)) -> $(INSTALL_DIR)/roccoro-engine"

clean:
	rm -f *.o roccoro-engine kokoro_hip_cli verify_fixture kokoro_bench_hip
