# FEMultiFrontal: standalone C++20 multifrontal sparse direct solver.
# Build: make -j4
# Tests: make -j4 check
# OpenMP: make -j4 WITH_OPENMP=1 all check
CXX      ?= g++
CPPFLAGS += -Isrc
CXXFLAGS ?= -O3 -march=native -DNDEBUG -std=c++20 -Wall -Wextra -Wpedantic
LDFLAGS  ?=
LDLIBS   ?=

# Keep serial and OpenMP objects separate so configuration changes never mix.
WITH_OPENMP ?= 0
VARIANT     := native
ifeq ($(WITH_OPENMP),1)
VARIANT  := $(VARIANT)-omp
CXXFLAGS += -fopenmp
LDFLAGS  += -fopenmp
endif
BUILD_DIR := build/$(VARIANT)

LIB_SOURCES := $(filter-out src/main.cpp,$(wildcard src/*.cpp))
LIB_OBJECTS := $(LIB_SOURCES:src/%.cpp=$(BUILD_DIR)/%.o)
TEST_OBJECTS := $(BUILD_DIR)/tests/check.o $(BUILD_DIR)/tests/robustness.o $(BUILD_DIR)/tests/pivot_update.o $(BUILD_DIR)/tests/ldlt_schur.o $(BUILD_DIR)/tests/ldlt_extend_add.o
OBJECTS := $(LIB_OBJECTS) $(BUILD_DIR)/main.o $(TEST_OBJECTS)

.PHONY: all check test clean microbench
all: $(BUILD_DIR)/mfsolve

microbench: $(BUILD_DIR)/ldlt_kernels

FULL_TILE_OBJECTS := $(BUILD_DIR)/benchmarks/full_4x8.o $(BUILD_DIR)/benchmarks/full_4x8_u2.o $(BUILD_DIR)/benchmarks/full_4x8_u4.o $(BUILD_DIR)/benchmarks/full_4x8_fixed.o $(BUILD_DIR)/benchmarks/full_8x4.o $(BUILD_DIR)/benchmarks/full_2x16.o

$(BUILD_DIR)/ldlt_kernels: $(LIB_OBJECTS) $(BUILD_DIR)/benchmarks/ldlt_kernels.o $(BUILD_DIR)/benchmarks/ldlt_holes.o $(FULL_TILE_OBJECTS)
	$(CXX) $^ $(LDFLAGS) $(LDLIBS) -o $@

$(BUILD_DIR)/benchmarks/%.o: benchmarks/%.cpp
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

-include $(BUILD_DIR)/benchmarks/ldlt_kernels.d $(BUILD_DIR)/benchmarks/ldlt_holes.d $(FULL_TILE_OBJECTS:.o=.d)

$(BUILD_DIR)/mfsolve: $(LIB_OBJECTS) $(BUILD_DIR)/main.o
	$(CXX) $^ $(LDFLAGS) $(LDLIBS) -o $@

$(BUILD_DIR)/tests/check: $(LIB_OBJECTS) $(BUILD_DIR)/tests/check.o
	$(CXX) $^ $(LDFLAGS) $(LDLIBS) -o $@

$(BUILD_DIR)/tests/ldlt_schur: $(LIB_OBJECTS) $(BUILD_DIR)/tests/ldlt_schur.o
	$(CXX) $^ $(LDFLAGS) $(LDLIBS) -o $@

$(BUILD_DIR)/tests/ldlt_extend_add: $(LIB_OBJECTS) $(BUILD_DIR)/tests/ldlt_extend_add.o
	$(CXX) $^ $(LDFLAGS) $(LDLIBS) -o $@

$(BUILD_DIR)/tests/robustness: $(LIB_OBJECTS) $(BUILD_DIR)/tests/robustness.o
	$(CXX) $^ $(LDFLAGS) $(LDLIBS) -o $@

$(BUILD_DIR)/tests/pivot_update: $(LIB_OBJECTS) $(BUILD_DIR)/tests/pivot_update.o
	$(CXX) $^ $(LDFLAGS) $(LDLIBS) -o $@

$(BUILD_DIR)/%.o: src/%.cpp
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

$(BUILD_DIR)/tests/%.o: tests/%.cpp
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

check: $(BUILD_DIR)/tests/check $(BUILD_DIR)/tests/robustness $(BUILD_DIR)/tests/pivot_update $(BUILD_DIR)/tests/ldlt_schur $(BUILD_DIR)/tests/ldlt_extend_add
	./$(BUILD_DIR)/tests/check
	./$(BUILD_DIR)/tests/robustness
	./$(BUILD_DIR)/tests/pivot_update
	./$(BUILD_DIR)/tests/ldlt_schur
	./$(BUILD_DIR)/tests/ldlt_extend_add

test: check

clean:
	$(RM) -r build

-include $(OBJECTS:.o=.d)
