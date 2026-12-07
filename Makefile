# Barnes-Hut N-body simulation
#
#   make                      build ./bh (single precision, seq + omp backends)
#   make PRECISION=double     build ./bh_double
#   make ARCH=native          add -march=native (only if every node has the same CPU)
#   make CUDA=1               also compile src/cuda/*.cu and enable --backend cuda
#   make CUDA=1 CUDA_ARCH=sm_XX   target another GPU architecture (default: the GPU of this
#                                 machine, read from nvidia-smi)
#   make CUDA=1 CUDA_FMAD=false   no fused multiply-add on the GPU: ./bh_nofmad, whose results
#                                 match the sequential backend digit for digit
#   make test-cuda            build ./bh_nofmad, then test the GPU primitives (prefix sum, radix
#                             sort) and run the validation tests on the cuda backend
#   make test                 build, then run the validation tests
#   make bench                build the measurement programs in bench/
#   make clean

CXX       ?= g++
NVCC      ?= nvcc
PYTHON    ?= python3
CUDA_HOME ?= /usr/local/cuda
PRECISION ?= float
ARCH      ?=
CUDA      ?= 0
CUDA_ARCH ?= native
CUDA_FMAD ?= true

CXXFLAGS  ?= -O3 -std=c++17 -Wall -Wextra
CXXFLAGS  += -fopenmp
CPPFLAGS  += -Iinclude
LDFLAGS   += -fopenmp
NVCCFLAGS ?= -O3 -std=c++17 -arch=$(GPU_ARCH) -fmad=$(CUDA_FMAD)

ifneq ($(ARCH),)
CXXFLAGS += -march=$(ARCH)
endif

BIN   := bh
BUILD := build/$(PRECISION)
ifeq ($(PRECISION),double)
CPPFLAGS += -DBH_DOUBLE
BIN      := bh_double
endif

SRCS := $(wildcard src/*.cpp) $(wildcard src/cpu/*.cpp)

ifeq ($(CUDA),1)
# native is resolved here rather than by nvcc, which without a GPU warns and
# builds for an old default the program cannot run on. The resolved name also
# goes in the build directory, so on a disk shared by machines with different
# GPUs each gets its own objects.
GPU_ARCH := $(CUDA_ARCH)
ifeq ($(GPU_ARCH),native)
GPU_ARCH := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | sort -u | sed 's/\.//; s/^/sm_/')
ifneq ($(words $(GPU_ARCH)),1)
$(error CUDA_ARCH=native needs nvidia-smi to report one GPU architecture (got '$(GPU_ARCH)'): pass CUDA_ARCH=sm_XX)
endif
endif
# The GPU architecture is part of the directory, so changing CUDA_ARCH
# recompiles the objects instead of reusing ones built for another GPU.
BUILD    := $(BUILD)-cuda-$(GPU_ARCH)
CPPFLAGS += -DBH_CUDA
CU_SRCS  := $(wildcard src/cuda/*.cu)
LDLIBS   += -L$(CUDA_HOME)/lib64 -lcudart
ifeq ($(CUDA_FMAD),false)
BUILD    := $(BUILD)-nofmad
BIN      := $(BIN)_nofmad
endif
# Unit tests of the GPU prefix sum and radix sort.
PRIM_TEST := $(BUILD)/tests/test_cuda_primitives
endif

OBJS := $(SRCS:%.cpp=$(BUILD)/%.o) $(CU_SRCS:%.cu=$(BUILD)/%.o)
DEPS := $(OBJS:.o=.d)

# ./bh is the name of both the CPU and the CUDA build, whose objects live in
# different directories: after `make CUDA=1`, `make`, `make CUDA=1` the
# binary would be newer than the CUDA objects and not be relinked. The stamp
# records the build directory the binary was last linked from and changes
# (so the binary is relinked) when that directory does.
MODE_STAMP := build/$(BIN).mode
$(shell mkdir -p build; [ "$$(cat $(MODE_STAMP) 2>/dev/null)" = "$(BUILD)" ] || echo "$(BUILD)" > $(MODE_STAMP))

.PHONY: all test test-cuda test-parallel test-cli bench-radix clean
all: $(BIN)

$(BIN): $(OBJS) $(MODE_STAMP)
	$(CXX) $(LDFLAGS) $(OBJS) $(LDLIBS) -o $@

$(BUILD)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

$(BUILD)/%.o: %.cu
	@mkdir -p $(dir $@)
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -MMD -MP -c $< -o $@

$(PRIM_TEST): $(BUILD)/tests/test_cuda_primitives.o $(BUILD)/src/cuda/primitives.o
	$(CXX) $(LDFLAGS) $^ $(LDLIBS) -o $@

.PHONY: primitives-test
primitives-test: $(PRIM_TEST)
	./$(PRIM_TEST)

test: $(BIN) test-parallel
	BH=./$(BIN) bash tests/run_tests.sh

# The comparison with the sequential backend is exact, so it needs CUDA_FMAD=false.
test-cuda:
	$(MAKE) CUDA=1 CUDA_FMAD=false PRECISION=$(PRECISION) all primitives-test
	BH=./$(BIN)_nofmad CONFIGS="--backend cuda;--backend cuda --build lock;--backend cuda --force sort;--backend cuda --force warp;--backend cuda --force sort+warp;--backend cuda --build gpu;--backend cuda --build gpu --force sort;--backend cuda --build gpu --force warp;--backend cuda --build gpu --force sort+warp" bash tests/run_tests.sh

$(BUILD)/test_parallel: tests/test_parallel.cpp $(filter-out $(BUILD)/src/main.o,$(OBJS))
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ $(LDFLAGS) $(LDLIBS) -o $@

test-parallel: $(BUILD)/test_parallel
	./$(BUILD)/test_parallel

test-cli: $(BIN)
	BH=./$(BIN) $(PYTHON) tests/test_cli.py

$(BUILD)/bench_radix: bench/radix_sort.cpp $(BUILD)/src/cpu/parallel.o $(BUILD)/src/generator.o $(BUILD)/src/cpu/regular_stages.o
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

bench-radix: $(BUILD)/bench_radix
	./$(BUILD)/bench_radix

.PHONY: bench
bench: $(BUILD)/com_levels

$(BUILD)/com_levels: bench/com_levels.cpp $(filter-out $(BUILD)/src/main.o,$(OBJS))
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ $(LDFLAGS) $(LDLIBS) -o $@

clean:
	rm -rf build bh bh_double bh_nofmad bh_double_nofmad

-include $(DEPS) $(PRIM_TEST).d
