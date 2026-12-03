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
POSE_TEST_OBJ := $(BUILD_DIR)/test_pose_estimator.o
REALWORLD_TEST_OBJ := $(BUILD_DIR)/test_realworld.o
REALWORLD_BENCH_OBJ := $(BUILD_DIR)/bench_realworld.o

LIB_APRILTAG := $(BUILD_DIR)/libapriltag.a
BIN_TEST := $(BUILD_DIR)/test_cpu_reference
BIN_BENCH := $(BUILD_DIR)/bench_cpu_apriltag
BIN_GPU_TEST := $(BUILD_DIR)/test_gpu_apriltag
BIN_GPU_BENCH := $(BUILD_DIR)/bench_gpu_apriltag
BIN_POSE_TEST := $(BUILD_DIR)/test_pose_estimator
BIN_REALWORLD_TEST := $(BUILD_DIR)/test_realworld
BIN_REALWORLD_BENCH := $(BUILD_DIR)/bench_realworld

# NAPA comparison (GPL-3.0-only source, fetched into the git-ignored build dir)
NAPA_DIR ?= $(BUILD_DIR)/napa
NAPA_NATIVE := $(NAPA_DIR)/src/napa_vision/_native
NAPA_OBJ := $(BUILD_DIR)/napa_core.o
BIN_NAPA_BENCH := $(BUILD_DIR)/bench_vs_napa
BIN_STAGE_DUMP := $(BUILD_DIR)/stage_dump
BIN_MEDIA_DUMP := $(BUILD_DIR)/dump_vs_napa_media

.PHONY: all gpu gpu-objs test test-gpu test-pose test-realworld test-all bench bench-gpu bench-realworld bench-napa clean

all: $(BIN_TEST) $(BIN_BENCH)

gpu-objs: $(GPU_TEST_OBJ) $(GPU_BENCH_OBJ) $(POSE_TEST_OBJ) $(REALWORLD_TEST_OBJ) $(REALWORLD_BENCH_OBJ)

gpu: $(BIN_GPU_TEST) $(BIN_GPU_BENCH) $(BIN_POSE_TEST) $(BIN_REALWORLD_TEST) $(BIN_REALWORLD_BENCH)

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

$(POSE_TEST_OBJ): $(TESTS_DIR)/test_pose_estimator.cpp $(wildcard $(INCLUDE_DIR)/gpu_apriltags/*.hpp $(INCLUDE_DIR)/gpu_apriltags/*.h)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS_GPU) -c $< -o $@

$(BIN_POSE_TEST): $(POSE_TEST_OBJ) $(LIB_GPU_APRILTAGS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS_GPU) $(POSE_TEST_OBJ) $(LIB_GPU_APRILTAGS) -o $@ $(LDFLAGS)

$(REALWORLD_TEST_OBJ): $(TESTS_DIR)/test_realworld.cpp $(TESTS_DIR)/realworld_scene_generator.hpp $(wildcard $(INCLUDE_DIR)/gpu_apriltags/*.hpp $(INCLUDE_DIR)/gpu_apriltags/*.h)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS_GPU) -DREALWORLD_WITH_POSE -c $< -o $@

$(BIN_REALWORLD_TEST): $(REALWORLD_TEST_OBJ) $(LIB_GPU_APRILTAGS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS_GPU) $(REALWORLD_TEST_OBJ) $(LIB_GPU_APRILTAGS) -o $@ $(LDFLAGS_GPU)

$(REALWORLD_BENCH_OBJ): $(BENCH_DIR)/bench_realworld.cpp $(TESTS_DIR)/realworld_scene_generator.hpp $(wildcard $(INCLUDE_DIR)/gpu_apriltags/*.hpp $(INCLUDE_DIR)/gpu_apriltags/*.h)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS_GPU) -DREALWORLD_WITH_POSE -c $< -o $@

$(BIN_REALWORLD_BENCH): $(REALWORLD_BENCH_OBJ) $(LIB_GPU_APRILTAGS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS_GPU) $(REALWORLD_BENCH_OBJ) $(LIB_GPU_APRILTAGS) -o $@ $(LDFLAGS_GPU)

$(NAPA_NATIVE)/napa_core.c:
	cd $(ROOT) && scripts/fetch_napa.sh benchmarks/$(NAPA_DIR)

# Same flags NAPA's own setup.py uses for its released wheels.
$(NAPA_OBJ): $(NAPA_NATIVE)/napa_core.c
	@mkdir -p $(dir $@)
	$(CC) -O3 -DNDEBUG -std=c99 -fvisibility=hidden -fno-wrapv -pthread -I$(NAPA_NATIVE) -c $< -o $@

$(BIN_NAPA_BENCH): $(BENCH_DIR)/bench_vs_napa.cpp $(BENCH_DIR)/bench_common.hpp $(TESTS_DIR)/verify_metrics.hpp $(NAPA_OBJ) $(SCENE_GEN_OBJ) $(LIB_APRILTAG) $(LIB_GPU_APRILTAGS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS_GPU) -I$(NAPA_NATIVE) $< $(NAPA_OBJ) $(SCENE_GEN_OBJ) $(LIB_GPU_APRILTAGS) $(LIB_APRILTAG) -o $@ $(LDFLAGS_GPU)

# Per-stage buffer + timing dump for scripts/render_pipeline_video.py
$(BIN_STAGE_DUMP): $(BENCH_DIR)/stage_dump.cpp $(NAPA_OBJ) $(SCENE_GEN_OBJ) $(LIB_APRILTAG) $(LIB_GPU_APRILTAGS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS_GPU) -DHAVE_NAPA -I$(NAPA_NATIVE) $< $(NAPA_OBJ) $(SCENE_GEN_OBJ) $(LIB_GPU_APRILTAGS) $(LIB_APRILTAG) -o $@ $(LDFLAGS_GPU)

# Real-data media dump for scripts/render_vs_napa_video.py
$(BIN_MEDIA_DUMP): $(BENCH_DIR)/dump_vs_napa_media.cpp $(BENCH_DIR)/bench_common.hpp $(TESTS_DIR)/realworld_scene_generator.hpp $(NAPA_OBJ) $(SCENE_GEN_OBJ) $(LIB_APRILTAG) $(LIB_GPU_APRILTAGS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS_GPU) -I$(NAPA_NATIVE) $< $(NAPA_OBJ) $(SCENE_GEN_OBJ) $(LIB_GPU_APRILTAGS) $(LIB_APRILTAG) -o $@ $(LDFLAGS_GPU)

test: $(BIN_TEST)
	$(BIN_TEST)

test-gpu: $(BIN_GPU_TEST)
	$(BIN_GPU_TEST)

test-pose: $(BIN_POSE_TEST)
	$(BIN_POSE_TEST)

test-realworld: $(BIN_REALWORLD_TEST)
	$(BIN_REALWORLD_TEST)

test-all: test test-gpu test-pose test-realworld

bench: $(BIN_BENCH)
	$(BIN_BENCH)

bench-gpu: $(BIN_GPU_BENCH)
	$(BIN_GPU_BENCH)

bench-realworld: $(BIN_REALWORLD_BENCH)
	$(BIN_REALWORLD_BENCH)

bench-napa: $(BIN_NAPA_BENCH)
	$(BIN_NAPA_BENCH)

clean:
	rm -rf $(BUILD_DIR)
