CC ?= clang
CXX ?= clang++
AR ?= ar

ROOT := ..
APRILTAG_DIR := $(ROOT)/third_party/apriltag
INCLUDE_DIR := $(ROOT)/include
TESTS_DIR := $(ROOT)/tests
BENCH_DIR := .
BUILD_DIR := build

LIB_GPU_APRILTAGS ?= $(ROOT)/build/libgpu_apriltags.a

CFLAGS := -O3 -DNDEBUG -std=c99 -fPIC -I$(APRILTAG_DIR)
CXXFLAGS := -O3 -DNDEBUG -std=c++17 -Wall -Wextra -Wpedantic -I$(APRILTAG_DIR) -I$(TESTS_DIR) -I$(BENCH_DIR)
CXXFLAGS_GPU := -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Wpedantic -I$(INCLUDE_DIR) -I$(APRILTAG_DIR) -I$(TESTS_DIR) -I$(BENCH_DIR)
LDFLAGS := -lpthread -lm
LDFLAGS_GPU := -framework Metal -framework Foundation -lpthread -lm

APRILTAG_CORE_SRCS := \
	$(APRILTAG_DIR)/apriltag.c \
	$(APRILTAG_DIR)/apriltag_pose.c \
	$(APRILTAG_DIR)/apriltag_quad_thresh.c \
	$(APRILTAG_DIR)/tag16h5.c \
	$(APRILTAG_DIR)/tag25h9.c \
	$(APRILTAG_DIR)/tag36h11.c \
	$(APRILTAG_DIR)/tagStandard41h12.c \
	$(wildcard $(APRILTAG_DIR)/common/*.c)

APRILTAG_OBJS := $(patsubst $(APRILTAG_DIR)/%.c,$(BUILD_DIR)/apriltag/%.o,$(APRILTAG_CORE_SRCS))
SCENE_GEN_OBJ := $(BUILD_DIR)/scene_generator.o
GPU_TEST_OBJ := $(BUILD_DIR)/test_gpu_apriltag.o
GPU_BENCH_OBJ := $(BUILD_DIR)/bench_gpu_apriltag.o

LIB_APRILTAG := $(BUILD_DIR)/libapriltag.a
BIN_TEST := $(BUILD_DIR)/test_cpu_reference
BIN_BENCH := $(BUILD_DIR)/bench_cpu_apriltag
BIN_GPU_TEST := $(BUILD_DIR)/test_gpu_apriltag
BIN_GPU_BENCH := $(BUILD_DIR)/bench_gpu_apriltag

.PHONY: all gpu gpu-objs test test-gpu bench bench-gpu clean

all: $(BIN_TEST) $(BIN_BENCH)

gpu-objs: $(GPU_TEST_OBJ) $(GPU_BENCH_OBJ)

gpu: $(BIN_GPU_TEST) $(BIN_GPU_BENCH)

$(BUILD_DIR)/apriltag/%.o: $(APRILTAG_DIR)/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(LIB_APRILTAG): $(APRILTAG_OBJS)
	@mkdir -p $(dir $@)
	$(AR) rcs $@ $^

$(SCENE_GEN_OBJ): $(TESTS_DIR)/scene_generator.cpp $(TESTS_DIR)/scene_generator.hpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BIN_TEST): $(TESTS_DIR)/test_cpu_reference.cpp $(TESTS_DIR)/verify_metrics.hpp $(SCENE_GEN_OBJ) $(LIB_APRILTAG)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(SCENE_GEN_OBJ) $(LIB_APRILTAG) -o $@ $(LDFLAGS)

$(BIN_BENCH): $(BENCH_DIR)/bench_cpu_apriltag.cpp $(BENCH_DIR)/bench_common.hpp $(TESTS_DIR)/verify_metrics.hpp $(SCENE_GEN_OBJ) $(LIB_APRILTAG)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(SCENE_GEN_OBJ) $(LIB_APRILTAG) -o $@ $(LDFLAGS)

$(GPU_TEST_OBJ): $(TESTS_DIR)/test_gpu_apriltag.cpp $(TESTS_DIR)/verify_metrics.hpp $(TESTS_DIR)/scene_generator.hpp $(wildcard $(INCLUDE_DIR)/gpu_apriltags/*.hpp $(INCLUDE_DIR)/gpu_apriltags/*.h)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS_GPU) -c $< -o $@

$(GPU_BENCH_OBJ): $(BENCH_DIR)/bench_gpu_apriltag.cpp $(BENCH_DIR)/bench_common.hpp $(TESTS_DIR)/verify_metrics.hpp $(TESTS_DIR)/scene_generator.hpp $(wildcard $(INCLUDE_DIR)/gpu_apriltags/*.hpp $(INCLUDE_DIR)/gpu_apriltags/*.h)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS_GPU) -c $< -o $@

$(BIN_GPU_TEST): $(GPU_TEST_OBJ) $(SCENE_GEN_OBJ) $(LIB_APRILTAG) $(LIB_GPU_APRILTAGS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS_GPU) $(GPU_TEST_OBJ) $(SCENE_GEN_OBJ) $(LIB_GPU_APRILTAGS) $(LIB_APRILTAG) -o $@ $(LDFLAGS_GPU)

$(BIN_GPU_BENCH): $(GPU_BENCH_OBJ) $(SCENE_GEN_OBJ) $(LIB_APRILTAG) $(LIB_GPU_APRILTAGS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS_GPU) $(GPU_BENCH_OBJ) $(SCENE_GEN_OBJ) $(LIB_GPU_APRILTAGS) $(LIB_APRILTAG) -o $@ $(LDFLAGS_GPU)

test: $(BIN_TEST)
	$(BIN_TEST)

test-gpu: $(BIN_GPU_TEST)
	$(BIN_GPU_TEST)

bench: $(BIN_BENCH)
	$(BIN_BENCH)

bench-gpu: $(BIN_GPU_BENCH)
	$(BIN_GPU_BENCH)

clean:
	rm -rf $(BUILD_DIR)
