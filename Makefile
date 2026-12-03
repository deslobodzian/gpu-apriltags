# Zero-dependency macOS Makefile for gpu-apriltags (Apple Clang + Python 3)
# Produces build/libgpu_apriltags.a linking cleanly with -framework Metal -framework Foundation

CXX       ?= clang++
PYTHON3   ?= python3
AR        ?= ar

BUILD_DIR := build
GEN_DIR   := $(BUILD_DIR)/generated
OBJ_DIR   := $(BUILD_DIR)/obj
LIB_OUT       := $(BUILD_DIR)/libgpu_apriltags.a
EX_BIN        := $(BUILD_DIR)/basic_detect
POSE_TEST_BIN := $(BUILD_DIR)/test_pose_estimator
RW_TEST_BIN   := $(BUILD_DIR)/test_realworld

CXXFLAGS_BASE := -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Wpedantic \
                 -Iinclude -Isrc -I$(GEN_DIR)
OBJCXXFLAGS   := $(CXXFLAGS_BASE) -ObjC++ -fobjc-arc
METAL_LDFLAGS := -framework Metal -framework Foundation

EMBED_HEADER  := $(GEN_DIR)/embedded_shaders.hpp
SHADER_FILES  := $(wildcard shaders/*.metal)
ABI_HEADER    := include/gpu_apriltags/gpu_types.h
PUBLIC_HDRS   := $(wildcard include/gpu_apriltags/*.hpp include/gpu_apriltags/*.h)

CXX_OBJS := $(OBJ_DIR)/tag_families.o \
            $(OBJ_DIR)/pose_estimator.o
MM_OBJS  := $(OBJ_DIR)/metal_context.o \
            $(OBJ_DIR)/gpu_workspace.o \
            $(OBJ_DIR)/detector_metal.o

.PHONY: all lib shaders example tests test-pose test-realworld test-all clean

all: lib

lib: $(LIB_OUT)

shaders: $(EMBED_HEADER)

example: $(EX_BIN)

tests: $(POSE_TEST_BIN) $(RW_TEST_BIN)

$(EX_BIN): examples/basic_detect.cpp $(LIB_OUT) $(PUBLIC_HDRS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Wpedantic -Iinclude $< $(LIB_OUT) $(METAL_LDFLAGS) -o $@

$(POSE_TEST_BIN): tests/test_pose_estimator.cpp $(LIB_OUT) $(PUBLIC_HDRS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Wpedantic -Iinclude $< $(LIB_OUT) -o $@

$(RW_TEST_BIN): tests/test_realworld.cpp tests/realworld_scene_generator.hpp $(LIB_OUT) $(PUBLIC_HDRS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Wpedantic -DREALWORLD_WITH_POSE -Iinclude -Itests $< $(LIB_OUT) $(METAL_LDFLAGS) -o $@

$(EMBED_HEADER): scripts/embed_shaders.py $(ABI_HEADER) $(SHADER_FILES)
	@mkdir -p $(GEN_DIR)
	$(PYTHON3) scripts/embed_shaders.py --root . --out $(EMBED_HEADER) --allow-missing

$(OBJ_DIR)/tag_families.o: src/tag_families.cpp $(PUBLIC_HDRS)
	@mkdir -p $(OBJ_DIR)
	$(CXX) $(CXXFLAGS_BASE) -c $< -o $@

$(OBJ_DIR)/pose_estimator.o: src/pose_estimator.cpp $(PUBLIC_HDRS)
	@mkdir -p $(OBJ_DIR)
	$(CXX) $(CXXFLAGS_BASE) -c $< -o $@

$(OBJ_DIR)/metal_context.o: src/metal_context.mm src/metal_context.hpp $(EMBED_HEADER) $(PUBLIC_HDRS)
	@mkdir -p $(OBJ_DIR)
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@

$(OBJ_DIR)/gpu_workspace.o: src/gpu_workspace.mm src/gpu_workspace.hpp $(PUBLIC_HDRS)
	@mkdir -p $(OBJ_DIR)
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@

$(OBJ_DIR)/detector_metal.o: src/detector_metal.mm src/metal_context.hpp src/gpu_workspace.hpp $(PUBLIC_HDRS)
	@mkdir -p $(OBJ_DIR)
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@

$(LIB_OUT): $(CXX_OBJS) $(MM_OBJS)
	@mkdir -p $(BUILD_DIR)
	$(AR) rcs $@ $^

test-pose: $(POSE_TEST_BIN)
	$(POSE_TEST_BIN)

test-realworld: $(RW_TEST_BIN)
	$(RW_TEST_BIN)

test-all: lib test-pose test-realworld
	$(MAKE) -C benchmarks test test-gpu

clean:
	rm -rf $(BUILD_DIR)
