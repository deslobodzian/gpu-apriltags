#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace bench {

enum class SceneType {
    Sparse,       // 1-4 tags occupying 1-10% of frame over cluttered/gradient background
    Dense,        // 10-20 tags across frame at varying scales, rotations, perspective warps
    Challenging,  // Low contrast, uneven illumination, Gaussian noise, blur, steep tilt, small 24-40px tags
    Empty,        // 0 tags, high-frequency noise/edges/distractors (FP & ROI rejection test)
};

inline const char* scene_type_name(SceneType type) {
    switch (type) {
        case SceneType::Sparse:      return "sparse";
        case SceneType::Dense:       return "dense";
        case SceneType::Challenging: return "challenging";
        case SceneType::Empty:       return "empty";
    }
    return "unknown";
}

struct GroundTruthTag {
    int id = 0;
    // Exact subpixel corners of the black border [-1, 1]^2 in official AprilTag CCW order:
    // p[0] = H(-1, +1), p[1] = H(+1, +1), p[2] = H(+1, -1), p[3] = H(-1, -1)
    // Pixel (ix, iy) has continuous center at (ix + 0.5, iy + 0.5).
    std::array<std::array<double, 2>, 4> corners{};
    std::array<double, 2> center{};
    double nominal_size_px = 0.0;
    double tilt_deg = 0.0;
    double roll_deg = 0.0;
    double area_px2 = 0.0;
};

struct TagPlacement {
    int id = 0;
    double cx = 0.0;
    double cy = 0.0;
    double size_px = 80.0;
    double roll_deg = 0.0;
    double pitch_deg = 0.0;
    double yaw_deg = 0.0;
    double black_level = 20.0;
    double white_level = 235.0;
};

struct SceneOptions {
    int width = 1280;
    int height = 720;
    SceneType type = SceneType::Sparse;
    uint32_t seed = 42;
};

struct TestScene {
    std::string name;
    SceneType type = SceneType::Sparse;
    int width = 0;
    int height = 0;
    uint32_t seed = 0;
    // Contiguous 8-bit grayscale image (stride == width)
    std::vector<uint8_t> image;
    std::vector<GroundTruthTag> ground_truth;
    double tag_area_fraction = 0.0;
    std::string description;
};

// Generate a single clean synthetic tag scene (tag36h11, for unit accuracy verification).
TestScene generate_single_tag_scene(
    int width,
    int height,
    const TagPlacement& placement,
    double bg_level = 128.0,
    double noise_sigma = 0.0,
    double blur_sigma = 0.0,
    uint32_t seed = 100);

// Generate a single clean synthetic tag scene for any built-in AprilTag family:
// "tag36h11", "tag25h9", "tag16h5", or "tagStandard41h12".
TestScene generate_family_tag_scene(
    const std::string& family_name,
    int width,
    int height,
    const TagPlacement& placement,
    double bg_level = 128.0,
    double noise_sigma = 0.0,
    double blur_sigma = 0.0,
    uint32_t seed = 100);

// Generate a smooth multi-frame sparse robotics video stream (3 moving tags over
// a cluttered background) for benchmarking TemporalTracking ROI mode.
std::vector<TestScene> generate_temporal_stream(
    int width,
    int height,
    int num_frames = 30,
    uint32_t seed = 9001);

// Generate one of the four standard benchmark scenes at any resolution.
TestScene generate_benchmark_scene(const SceneOptions& opts);

// Generate the full standard 16-scene matrix (4 resolutions x 4 scene types).
std::vector<TestScene> generate_standard_suite(uint32_t base_seed = 20250101);

// Save a test scene as PGM grayscale image + JSON ground truth sidecar.
bool save_scene_pgm_and_json(const TestScene& scene, const std::string& output_prefix);

// Load a PGM grayscale image into a TestScene's image buffer (for tooling/interop).
bool load_pgm(const std::string& path, int& width, int& height, std::vector<uint8_t>& data);

}  // namespace bench
