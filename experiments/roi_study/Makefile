CXX = clang++
CXXFLAGS = -ObjC++ -std=c++20 -O3 -Wall -Wextra -Wno-unused-parameter -fobjc-arc
FRAMEWORKS = -framework Metal -framework Foundation

TARGET = roi_bench

all: $(TARGET)

$(TARGET): roi_bench.mm scene_gen.hpp roi_shaders.metal
	$(CXX) $(CXXFLAGS) roi_bench.mm $(FRAMEWORKS) -o $(TARGET)

run: $(TARGET)
	./$(TARGET) roi_shaders.metal

clean:
	rm -f $(TARGET)
