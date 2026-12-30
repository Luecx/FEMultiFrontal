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

LIB_SOURCES := $(filter-out src/main.cpp,$(wildcard src/*.cpp src/ldlt/*.cpp src/kernel/*/*.cpp))
LIB_OBJECTS := $(LIB_SOURCES:src/%.cpp=$(BUILD_DIR)/%.o) $(BUILD_DIR)/third_party/colamd/colamd.o $(BUILD_DIR)/third_party/ccolamd/ccolamd.o
TEST_OBJECTS := $(BUILD_DIR)/tests/math.o $(BUILD_DIR)/tests/check.o $(BUILD_DIR)/tests/robustness.o $(BUILD_DIR)/tests/pivot_update.o $(BUILD_DIR)/tests/blas12.o $(BUILD_DIR)/tests/blas3.o $(BUILD_DIR)/tests/pivot_candidates.o $(BUILD_DIR)/tests/assembly.o $(BUILD_DIR)/tests/parallel_solve.o $(BUILD_DIR)/tests/qr.o
OBJECTS := $(LIB_OBJECTS) $(BUILD_DIR)/main.o $(TEST_OBJECTS)

.PHONY: all check test clean
all: $(BUILD_DIR)/mfsolve

$(BUILD_DIR)/mfsolve: $(LIB_OBJECTS) $(BUILD_DIR)/main.o
	$(CXX) $^ $(LDFLAGS) $(LDLIBS) -o $@

$(BUILD_DIR)/tests/math: $(BUILD_DIR)/tests/math.o
	$(CXX) $^ $(LDFLAGS) $(LDLIBS) -o $@

$(BUILD_DIR)/tests/check: $(LIB_OBJECTS) $(BUILD_DIR)/tests/check.o
	$(CXX) $^ $(LDFLAGS) $(LDLIBS) -o $@

$(BUILD_DIR)/tests/blas12: $(LIB_OBJECTS) $(BUILD_DIR)/tests/blas12.o
	$(CXX) $^ $(LDFLAGS) $(LDLIBS) -o $@

$(BUILD_DIR)/tests/blas3: $(LIB_OBJECTS) $(BUILD_DIR)/tests/blas3.o
	$(CXX) $^ $(LDFLAGS) $(LDLIBS) -o $@

$(BUILD_DIR)/tests/pivot_candidates: $(LIB_OBJECTS) $(BUILD_DIR)/tests/pivot_candidates.o
	$(CXX) $^ $(LDFLAGS) $(LDLIBS) -o $@

$(BUILD_DIR)/tests/assembly: $(LIB_OBJECTS) $(BUILD_DIR)/tests/assembly.o
	$(CXX) $^ $(LDFLAGS) $(LDLIBS) -o $@

$(BUILD_DIR)/tests/parallel_solve: $(LIB_OBJECTS) $(BUILD_DIR)/tests/parallel_solve.o
	$(CXX) $^ $(LDFLAGS) $(LDLIBS) -o $@

$(BUILD_DIR)/tests/qr: $(LIB_OBJECTS) $(BUILD_DIR)/tests/qr.o
	$(CXX) $^ $(LDFLAGS) $(LDLIBS) -o $@

$(BUILD_DIR)/tests/robustness: $(LIB_OBJECTS) $(BUILD_DIR)/tests/robustness.o
	$(CXX) $^ $(LDFLAGS) $(LDLIBS) -o $@

$(BUILD_DIR)/tests/pivot_update: $(LIB_OBJECTS) $(BUILD_DIR)/tests/pivot_update.o
	$(CXX) $^ $(LDFLAGS) $(LDLIBS) -o $@

# Vendored QR-only ordering, compiled as C using the selected GCC toolchain.
# No external COLAMD/SuiteSparse headers or libraries are needed.
$(BUILD_DIR)/third_party/colamd/colamd.o: src/third_party/colamd/colamd.c
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(filter-out -std=%,$(CXXFLAGS)) -x c -std=c11 -DDLONG -MMD -MP -c $< -o $@

$(BUILD_DIR)/third_party/ccolamd/ccolamd.o: src/third_party/ccolamd/ccolamd.c
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(filter-out -std=%,$(CXXFLAGS)) -x c -std=c11 -DDLONG -MMD -MP -c $< -o $@

$(BUILD_DIR)/%.o: src/%.cpp
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

$(BUILD_DIR)/tests/%.o: tests/%.cpp
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

check: $(BUILD_DIR)/tests/math $(BUILD_DIR)/tests/check $(BUILD_DIR)/tests/robustness $(BUILD_DIR)/tests/pivot_update $(BUILD_DIR)/tests/blas12 $(BUILD_DIR)/tests/blas3 $(BUILD_DIR)/tests/pivot_candidates $(BUILD_DIR)/tests/assembly $(BUILD_DIR)/tests/parallel_solve $(BUILD_DIR)/tests/qr
	./$(BUILD_DIR)/tests/math
	./$(BUILD_DIR)/tests/check
	./$(BUILD_DIR)/tests/robustness
	./$(BUILD_DIR)/tests/pivot_update
	./$(BUILD_DIR)/tests/blas12
	./$(BUILD_DIR)/tests/blas3
	./$(BUILD_DIR)/tests/pivot_candidates
	./$(BUILD_DIR)/tests/assembly
	./$(BUILD_DIR)/tests/parallel_solve
	./$(BUILD_DIR)/tests/qr

test: check

clean:
	$(RM) -r build

-include $(OBJECTS:.o=.d)
