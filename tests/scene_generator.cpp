#include "scene_generator.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>

extern "C" {
#include "apriltag.h"
#include "tag16h5.h"
#include "tag25h9.h"
#include "tag36h11.h"
#include "tagStandard41h12.h"
}

namespace bench {

namespace {

constexpr double kPi = 3.14159265358979323846;

struct Mat3 {
    double m[3][3];
};

Mat3 mat3_mul(const Mat3& A, const Mat3& B) {
    Mat3 C{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double s = 0.0;
            for (int k = 0; k < 3; ++k) s += A.m[i][k] * B.m[k][j];
            C.m[i][j] = s;
        }
    }
    return C;
}

bool mat3_inv(const Mat3& A, Mat3& out) {
    const double a = A.m[0][0], b = A.m[0][1], c = A.m[0][2];
    const double d = A.m[1][0], e = A.m[1][1], f = A.m[1][2];
    const double g = A.m[2][0], h = A.m[2][1], i = A.m[2][2];

    const double A00 = (e * i - f * h);
    const double A01 = -(d * i - f * g);
    const double A02 = (d * h - e * g);
    const double A10 = -(b * i - c * h);
    const double A11 = (a * i - c * g);
    const double A12 = -(a * h - b * g);
    const double A20 = (b * f - c * e);
    const double A21 = -(a * f - c * d);
    const double A22 = (a * e - b * d);

    const double det = a * A00 + b * A01 + c * A02;
    if (std::fabs(det) < 1e-12) return false;
    const double inv_det = 1.0 / det;

    out.m[0][0] = A00 * inv_det; out.m[0][1] = A10 * inv_det; out.m[0][2] = A20 * inv_det;
    out.m[1][0] = A01 * inv_det; out.m[1][1] = A11 * inv_det; out.m[1][2] = A21 * inv_det;
    out.m[2][0] = A02 * inv_det; out.m[2][1] = A12 * inv_det; out.m[2][2] = A22 * inv_det;
    return true;
}

std::array<double, 2> project_pt(const Mat3& H, double u, double v) {
    const double x = H.m[0][0] * u + H.m[0][1] * v + H.m[0][2];
    const double y = H.m[1][0] * u + H.m[1][1] * v + H.m[1][2];
    const double w = H.m[2][0] * u + H.m[2][1] * v + H.m[2][2];
    return {x / w, y / w};
}

Mat3 build_tag_homography(const TagPlacement& p, int img_w, int img_h) {
    const double roll = p.roll_deg * kPi / 180.0;
    const double pitch = p.pitch_deg * kPi / 180.0;
    const double yaw = p.yaw_deg * kPi / 180.0;

    const double cr = std::cos(roll), sr = std::sin(roll);
    const double cp = std::cos(pitch), sp = std::sin(pitch);
    const double cy = std::cos(yaw), sy = std::sin(yaw);

    const Mat3 Rz{{{cr, -sr, 0}, {sr, cr, 0}, {0, 0, 1}}};
    const Mat3 Ry{{{cy, 0, sy}, {0, 1, 0}, {-sy, 0, cy}}};
    const Mat3 Rx{{{1, 0, 0}, {0, cp, -sp}, {0, sp, cp}}};
    const Mat3 R = mat3_mul(Rz, mat3_mul(Ry, Rx));

    // Virtual pinhole camera focal length proportional to image diagonal
    const double f = 1.2 * std::max(img_w, img_h);
    const double Z0 = f;
    const double s = 0.5 * p.size_px;

    // P(u,v) = R * [s*u, s*v, 0]^T + [0, 0, Z0]^T
    // px = cx + f * P.x / P.z
    // py = cy + f * P.y / P.z
    Mat3 H{};
    H.m[0][0] = (f * R.m[0][0] + p.cx * R.m[2][0]) * s;
    H.m[0][1] = (f * R.m[0][1] + p.cx * R.m[2][1]) * s;
    H.m[0][2] = p.cx * Z0;

    H.m[1][0] = (f * R.m[1][0] + p.cy * R.m[2][0]) * s;
    H.m[1][1] = (f * R.m[1][1] + p.cy * R.m[2][1]) * s;
    H.m[1][2] = p.cy * Z0;

    H.m[2][0] = R.m[2][0] * s;
    H.m[2][1] = R.m[2][1] * s;
    H.m[2][2] = Z0;
    return H;
}

double quad_area(const std::array<std::array<double, 2>, 4>& pts) {
    double a = 0.0;
    for (int i = 0; i < 4; ++i) {
        const int j = (i + 1) & 3;
        a += pts[i][0] * pts[j][1] - pts[j][0] * pts[i][1];
    }
    return 0.5 * std::fabs(a);
}

// Fast deterministic integer hash for procedural textures
inline float hash2d(int x, int y, uint32_t seed) {
    uint32_t h = static_cast<uint32_t>(x) * 374761393u +
                 static_cast<uint32_t>(y) * 668265263u +
                 seed * 1442695041u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= (h >> 16);
    return static_cast<float>(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

// Bilinear interpolated value noise at arbitrary grid cell size
inline float value_noise_2d(float x, float y, uint32_t seed) {
    const int ix = static_cast<int>(std::floor(x));
    const int iy = static_cast<int>(std::floor(y));
    const float fx = x - static_cast<float>(ix);
    const float fy = y - static_cast<float>(iy);
    const float ux = fx * fx * (3.0f - 2.0f * fx);
    const float uy = fy * fy * (3.0f - 2.0f * fy);

    const float v00 = hash2d(ix, iy, seed);
    const float v10 = hash2d(ix + 1, iy, seed);
    const float v01 = hash2d(ix, iy + 1, seed);
    const float v11 = hash2d(ix + 1, iy + 1, seed);

    const float vx0 = v00 + (v10 - v00) * ux;
    const float vx1 = v01 + (v11 - v01) * ux;
    return vx0 + (vx1 - vx0) * uy;
}

// Generate realistic indoor robotics background (wall/floor gradients, textures, geometric clutter)
void fill_realistic_background(
    std::vector<float>& buf,
    int width,
    int height,
    uint32_t seed,
    bool high_clutter) {
    buf.assign(static_cast<size_t>(width) * static_cast<size_t>(height), 0.0f);
    std::mt19937 rng(seed);

    const float inv_w = 1.0f / static_cast<float>(width);
    const float inv_h = 1.0f / static_cast<float>(height);
    const float scale = static_cast<float>(std::min(width, height)) / 720.0f;
    const float inv_coarse = 1.0f / (64.0f * scale);
    const float inv_med = 1.0f / (16.0f * scale);
    const float inv_fine = 1.0f / (4.0f * scale);

    // Base smooth wall/floor illumination gradient + multi-octave texture
    for (int y = 0; y < height; ++y) {
        const float ny = static_cast<float>(y) * inv_h;
        float* row = buf.data() + static_cast<size_t>(y) * width;
        for (int x = 0; x < width; ++x) {
            const float nx = static_cast<float>(x) * inv_w;
            float base = 95.0f + 55.0f * nx + 35.0f * (1.0f - ny);
            // Subtle architectural floor horizon line
            if (ny > 0.62f) {
                base -= 18.0f * (ny - 0.62f) / 0.38f;
            }
            const float n1 = value_noise_2d(x * inv_coarse, y * inv_coarse, seed + 11) - 0.5f;
            const float n2 = value_noise_2d(x * inv_med, y * inv_med, seed + 29) - 0.5f;
            const float n3 = value_noise_2d(x * inv_fine, y * inv_fine, seed + 47) - 0.5f;
            const float amp = high_clutter ? 55.0f : 32.0f;
            float v = base + amp * (0.55f * n1 + 0.30f * n2 + 0.15f * n3);
            if (high_clutter) {
                // High-frequency texture ripples
                const float stripe = std::sin(0.28f * x + 0.17f * y) * std::cos(0.11f * x - 0.23f * y);
                v += 22.0f * stripe;
            }
            row[x] = std::clamp(v, 10.0f, 245.0f);
        }
    }

    // Add realistic geometric clutter (shelving bars, panels, tiles, circles, angled boards)
    const int n_rects = high_clutter ? 45 : 18;
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    for (int i = 0; i < n_rects; ++i) {
        const int rx = static_cast<int>(u01(rng) * width * 0.9f);
        const int ry = static_cast<int>(u01(rng) * height * 0.9f);
        const int rw = std::max(8, static_cast<int>((0.02f + 0.14f * u01(rng)) * width));
        const int rh = std::max(8, static_cast<int>((0.02f + 0.14f * u01(rng)) * height));
        const float val = 25.0f + 205.0f * u01(rng);
        const float alpha = high_clutter ? (0.45f + 0.45f * u01(rng)) : (0.20f + 0.35f * u01(rng));
        const int x1 = std::min(width, rx + rw);
        const int y1 = std::min(height, ry + rh);
        for (int y = ry; y < y1; ++y) {
            float* row = buf.data() + static_cast<size_t>(y) * width;
            for (int x = rx; x < x1; ++x) {
                row[x] = row[x] * (1.0f - alpha) + val * alpha;
            }
        }
    }

    // Add high-contrast edges/distractors (especially for empty scene stress testing)
    if (high_clutter) {
        // Checkerboard patches & fake non-AprilTag nested squares to test false-positive rejection
        const int n_patches = 12;
        for (int p = 0; p < n_patches; ++p) {
            const int px = static_cast<int>(u01(rng) * width * 0.85f);
            const int py = static_cast<int>(u01(rng) * height * 0.85f);
            const int cell = std::max(4, static_cast<int>((5.0f + 12.0f * u01(rng)) * scale));
            const int cells_x = 4 + (p % 4);
            const int cells_y = 4 + ((p + 1) % 4);
            const int x1 = std::min(width, px + cell * cells_x);
            const int y1 = std::min(height, py + cell * cells_y);
            for (int y = py; y < y1; ++y) {
                float* row = buf.data() + static_cast<size_t>(y) * width;
                const int cy = (y - py) / cell;
                for (int x = px; x < x1; ++x) {
                    const int cx = (x - px) / cell;
                    row[x] = ((cx + cy) & 1) ? 230.0f : 25.0f;
                }
            }
        }

        // Thin high-contrast diagonal lines / wires
        for (int l = 0; l < 24; ++l) {
            const float x0 = u01(rng) * width;
            const float y0 = u01(rng) * height;
            const float ang = u01(rng) * static_cast<float>(kPi);
            const float len = (0.15f + 0.45f * u01(rng)) * std::min(width, height);
            const float dx = std::cos(ang), dy = std::sin(ang);
            const float val = (l & 1) ? 240.0f : 15.0f;
            const int steps = static_cast<int>(len);
            for (int s = 0; s < steps; ++s) {
                const int ix = static_cast<int>(x0 + dx * s);
                const int iy = static_cast<int>(y0 + dy * s);
                for (int oy = -1; oy <= 1; ++oy) {
                    const int yy = iy + oy;
                    if (yy < 0 || yy >= height) continue;
                    for (int ox = -1; ox <= 1; ++ox) {
                        const int xx = ix + ox;
                        if (xx < 0 || xx >= width) continue;
                        buf[static_cast<size_t>(yy) * width + xx] = val;
                    }
                }
            }
        }

        // High-frequency salt/pepper-like sensor texture
        std::normal_distribution<float> hf_noise(0.0f, 18.0f);
        for (float& v : buf) {
            v = std::clamp(v + hf_noise(rng), 0.0f, 255.0f);
        }
    }
}

void apply_uneven_illumination(std::vector<float>& buf, int width, int height) {
    const float inv_w = 1.0f / static_cast<float>(width);
    const float inv_h = 1.0f / static_cast<float>(height);
    for (int y = 0; y < height; ++y) {
        const float ny = static_cast<float>(y) * inv_h;
        const float dy = ny - 0.5f;
        float* row = buf.data() + static_cast<size_t>(y) * width;
        for (int x = 0; x < width; ++x) {
            const float nx = static_cast<float>(x) * inv_w;
            const float dx = nx - 0.5f;
            // Directional lighting gradient + lens vignetting (range ~0.62 to 1.15)
            const float grad = 0.72f + 0.42f * nx + 0.14f * (1.0f - ny);
            const float vig = 1.0f - 0.35f * (dx * dx + dy * dy);
            row[x] = std::clamp(row[x] * grad * vig, 0.0f, 255.0f);
        }
    }
}

void apply_gaussian_blur(std::vector<float>& buf, int width, int height, double sigma) {
    if (sigma <= 1e-3) return;
    const int radius = std::max(1, static_cast<int>(std::ceil(3.0 * sigma)));
    std::vector<float> kernel(static_cast<size_t>(2 * radius + 1));
    double sum = 0.0;
    for (int i = -radius; i <= radius; ++i) {
        const double v = std::exp(-0.5 * (i * i) / (sigma * sigma));
        kernel[static_cast<size_t>(i + radius)] = static_cast<float>(v);
        sum += v;
    }
    for (float& k : kernel) k = static_cast<float>(k / sum);

    std::vector<float> tmp(buf.size(), 0.0f);
    // Horizontal pass
    for (int y = 0; y < height; ++y) {
        const float* src = buf.data() + static_cast<size_t>(y) * width;
        float* dst = tmp.data() + static_cast<size_t>(y) * width;
        for (int x = 0; x < width; ++x) {
            float acc = 0.0f;
            for (int k = -radius; k <= radius; ++k) {
                const int sx = std::clamp(x + k, 0, width - 1);
                acc += src[sx] * kernel[static_cast<size_t>(k + radius)];
            }
            dst[x] = acc;
        }
    }
    // Vertical pass
    for (int y = 0; y < height; ++y) {
        float* dst = buf.data() + static_cast<size_t>(y) * width;
        for (int x = 0; x < width; ++x) {
            float acc = 0.0f;
            for (int k = -radius; k <= radius; ++k) {
                const int sy = std::clamp(y + k, 0, height - 1);
                acc += tmp[static_cast<size_t>(sy) * width + x] * kernel[static_cast<size_t>(k + radius)];
            }
            dst[x] = acc;
        }
    }
}

void apply_gaussian_noise(std::vector<float>& buf, double sigma, uint32_t seed) {
    if (sigma <= 1e-3) return;
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, static_cast<float>(sigma));
    for (float& v : buf) {
        v = std::clamp(v + dist(rng), 0.0f, 255.0f);
    }
}

struct BBox {
    double min_x, min_y, max_x, max_y;
};

BBox tag_outer_bbox(const Mat3& H, double quiet_extent = 1.32) {
    BBox bb{1e18, 1e18, -1e18, -1e18};
    const double coords[2] = {-quiet_extent, quiet_extent};
    for (double u : coords) {
        for (double v : coords) {
            auto pt = project_pt(H, u, v);
            bb.min_x = std::min(bb.min_x, pt[0]);
            bb.min_y = std::min(bb.min_y, pt[1]);
            bb.max_x = std::max(bb.max_x, pt[0]);
            bb.max_y = std::max(bb.max_y, pt[1]);
        }
    }
    return bb;
}

bool bbox_overlaps(const BBox& a, const BBox& b, double pad) {
    return !(a.max_x + pad < b.min_x || b.max_x + pad < a.min_x ||
             a.max_y + pad < b.min_y || b.max_y + pad < a.min_y);
}

// Render any AprilTag family onto float image using 4x4 stratified supersampling and exact homography
GroundTruthTag render_tag(
    apriltag_family_t* fam,
    std::vector<float>& img,
    int width,
    int height,
    const TagPlacement& placement) {
    const Mat3 H = build_tag_homography(placement, width, height);
    Mat3 Hinv{};
    mat3_inv(H, Hinv);

    image_u8_t* tag_im = apriltag_to_image(fam, static_cast<uint32_t>(placement.id));
    const int tw = tag_im->width;   // total_width
    const int th = tag_im->height;  // total_width
    const double half_total = 0.5 * static_cast<double>(fam->total_width);
    const double half_border = 0.5 * static_cast<double>(fam->width_at_border);
    const double tag_extent = static_cast<double>(fam->total_width) / static_cast<double>(fam->width_at_border);
    // Add thin outer white paper margin for standard black-border families;
    // for reversed-border exterior-bit families (e.g. tagStandard41h12), stop at tag_extent.
    const double quiet_extent = fam->reversed_border ? tag_extent : (tag_extent + 0.05);
    const BBox bb = tag_outer_bbox(H, quiet_extent + 0.04);

    const int x0 = std::max(0, static_cast<int>(std::floor(bb.min_x)) - 1);
    const int y0 = std::max(0, static_cast<int>(std::floor(bb.min_y)) - 1);
    const int x1 = std::min(width - 1, static_cast<int>(std::ceil(bb.max_x)) + 1);
    const int y1 = std::min(height - 1, static_cast<int>(std::ceil(bb.max_y)) + 1);

    constexpr int kSS = 4;
    constexpr double kInvSS = 1.0 / kSS;
    constexpr double kInvTotalSS = 1.0 / (kSS * kSS);

    for (int iy = y0; iy <= y1; ++iy) {
        float* row = img.data() + static_cast<size_t>(iy) * width;
        for (int ix = x0; ix <= x1; ++ix) {
            const float bg = row[ix];
            double acc = 0.0;
            bool touched = false;
            for (int sy = 0; sy < kSS; ++sy) {
                const double py = static_cast<double>(iy) + (sy + 0.5) * kInvSS;
                for (int sx = 0; sx < kSS; ++sx) {
                    const double px = static_cast<double>(ix) + (sx + 0.5) * kInvSS;
                    const double w = Hinv.m[2][0] * px + Hinv.m[2][1] * py + Hinv.m[2][2];
                    const double u = (Hinv.m[0][0] * px + Hinv.m[0][1] * py + Hinv.m[0][2]) / w;
                    const double v = (Hinv.m[1][0] * px + Hinv.m[1][1] * py + Hinv.m[1][2]) / w;

                    if (std::fabs(u) <= quiet_extent && std::fabs(v) <= quiet_extent) {
                        touched = true;
                        if (std::fabs(u) <= tag_extent && std::fabs(v) <= tag_extent) {
                            int gx = static_cast<int>(std::floor(half_total + half_border * u));
                            int gy = static_cast<int>(std::floor(half_total + half_border * v));
                            gx = std::clamp(gx, 0, tw - 1);
                            gy = std::clamp(gy, 0, th - 1);
                            const uint8_t cell = tag_im->buf[gy * tag_im->stride + gx];
                            acc += (cell > 127) ? placement.white_level : placement.black_level;
                        } else {
                            acc += placement.white_level;
                        }
                    } else {
                        acc += bg;
                    }
                }
            }
            if (touched) {
                row[ix] = static_cast<float>(acc * kInvTotalSS);
            }
        }
    }

    image_u8_destroy(tag_im);

    GroundTruthTag gt{};
    gt.id = placement.id;
    // Official AprilTag CCW corner ordering (see apriltag.c lines 998-1012):
    // p[0] = (-1, +1), p[1] = (+1, +1), p[2] = (+1, -1), p[3] = (-1, -1)
    gt.corners[0] = project_pt(H, -1.0,  1.0);
    gt.corners[1] = project_pt(H,  1.0,  1.0);
    gt.corners[2] = project_pt(H,  1.0, -1.0);
    gt.corners[3] = project_pt(H, -1.0, -1.0);
    gt.center = project_pt(H, 0.0, 0.0);
    gt.nominal_size_px = placement.size_px;
    gt.roll_deg = placement.roll_deg;
    gt.tilt_deg = std::hypot(placement.pitch_deg, placement.yaw_deg);
    gt.area_px2 = quad_area(gt.corners);
    return gt;
}

std::vector<uint8_t> quantize_u8(const std::vector<float>& buf) {
    std::vector<uint8_t> out(buf.size());
    for (size_t i = 0; i < buf.size(); ++i) {
        const int v = static_cast<int>(std::lround(std::clamp(buf[i], 0.0f, 255.0f)));
        out[i] = static_cast<uint8_t>(v);
    }
    return out;
}

bool fits_inside_frame(const BBox& bb, int width, int height, double margin) {
    return bb.min_x >= margin && bb.min_y >= margin &&
           bb.max_x <= width - margin && bb.max_y <= height - margin;
}

}  // namespace

TestScene generate_single_tag_scene(
    int width,
    int height,
    const TagPlacement& placement,
    double bg_level,
    double noise_sigma,
    double blur_sigma,
    uint32_t seed) {
    return generate_family_tag_scene(
        "tag36h11", width, height, placement, bg_level, noise_sigma, blur_sigma, seed);
}

TestScene generate_family_tag_scene(
    const std::string& family_name,
    int width,
    int height,
    const TagPlacement& placement,
    double bg_level,
    double noise_sigma,
    double blur_sigma,
    uint32_t seed) {
    TestScene scene{};
    scene.name = family_name + "_" + std::to_string(width) + "x" + std::to_string(height);
    scene.type = SceneType::Sparse;
    scene.width = width;
    scene.height = height;
    scene.seed = seed;
    scene.description = "Clean single tag accuracy test (" + family_name + ")";

    std::vector<float> buf(static_cast<size_t>(width) * height, static_cast<float>(bg_level));

    apriltag_family_t* fam = nullptr;
    if (family_name == "tag36h11") {
        fam = tag36h11_create();
    } else if (family_name == "tag25h9") {
        fam = tag25h9_create();
    } else if (family_name == "tag16h5") {
        fam = tag16h5_create();
    } else if (family_name == "tagStandard41h12") {
        fam = tagStandard41h12_create();
    } else {
        fam = tag36h11_create();
    }

    GroundTruthTag gt = render_tag(fam, buf, width, height, placement);

    if (family_name == "tag36h11") {
        tag36h11_destroy(fam);
    } else if (family_name == "tag25h9") {
        tag25h9_destroy(fam);
    } else if (family_name == "tag16h5") {
        tag16h5_destroy(fam);
    } else if (family_name == "tagStandard41h12") {
        tagStandard41h12_destroy(fam);
    } else {
        tag36h11_destroy(fam);
    }

    if (blur_sigma > 0.0) apply_gaussian_blur(buf, width, height, blur_sigma);
    if (noise_sigma > 0.0) apply_gaussian_noise(buf, noise_sigma, seed + 999);

    scene.image = quantize_u8(buf);
    scene.ground_truth.push_back(gt);
    scene.tag_area_fraction = gt.area_px2 / (static_cast<double>(width) * height);
    return scene;
}

std::vector<TestScene> generate_temporal_stream(
    int width,
    int height,
    int num_frames,
    uint32_t seed) {
    std::vector<TestScene> frames;
    frames.reserve(static_cast<size_t>(num_frames));

    // Shared static background so motion represents a real robot camera tracking moving tags
    std::vector<float> base_bg;
    fill_realistic_background(base_bg, width, height, seed + 17, false);

    const double frame_area = static_cast<double>(width) * height;
    const double base_side = std::sqrt(0.014 * frame_area);
    const double rel_sizes[3] = {0.80, 1.00, 1.15};
    const double start_x[3] = {0.22, 0.72, 0.45};
    const double start_y[3] = {0.28, 0.32, 0.70};
    const double vel_x[3] = {0.0025, -0.0020, 0.0018};
    const double vel_y[3] = {0.0015, 0.0022, -0.0018};
    const int tag_ids[3] = {7, 42, 128};

    apriltag_family_t* fam = tag36h11_create();
    for (int f = 0; f < num_frames; ++f) {
        TestScene sc{};
        sc.name = "temporal_f" + std::to_string(f) + "_" +
                  std::to_string(width) + "x" + std::to_string(height);
        sc.type = SceneType::Sparse;
        sc.width = width;
        sc.height = height;
        sc.seed = seed + static_cast<uint32_t>(f) * 31u;
        sc.description = "Multi-frame sparse robotics stream for TemporalTracking ROI";

        std::vector<float> buf = base_bg;
        double total_area = 0.0;
        for (int i = 0; i < 3; ++i) {
            TagPlacement p{};
            p.id = tag_ids[i];
            p.size_px = base_side * rel_sizes[i];
            // Smooth sinusoidal-bounded motion (~3-5 px/frame at 1080p)
            const double t = static_cast<double>(f);
            p.cx = (start_x[i] + vel_x[i] * t) * width;
            p.cy = (start_y[i] + vel_y[i] * t) * height;
            p.roll_deg = -15.0 + 1.5 * t + 20.0 * i;
            p.pitch_deg = 12.0 * std::sin(0.12 * t + i);
            p.yaw_deg = 14.0 * std::cos(0.10 * t + i);
            p.black_level = 18.0;
            p.white_level = 236.0;
            GroundTruthTag gt = render_tag(fam, buf, width, height, p);
            total_area += gt.area_px2;
            sc.ground_truth.push_back(gt);
        }
        apply_gaussian_noise(buf, 2.5, sc.seed + 555);
        sc.image = quantize_u8(buf);
        sc.tag_area_fraction = total_area / frame_area;
        frames.push_back(std::move(sc));
    }
    tag36h11_destroy(fam);
    return frames;
}

TestScene generate_benchmark_scene(const SceneOptions& opts) {
    TestScene scene{};
    scene.type = opts.type;
    scene.width = opts.width;
    scene.height = opts.height;
    scene.seed = opts.seed;
    scene.name = std::string(scene_type_name(opts.type)) + "_" +
                 std::to_string(opts.width) + "x" + std::to_string(opts.height);

    const int W = opts.width;
    const int H = opts.height;
    const double frame_area = static_cast<double>(W) * H;
    std::mt19937 rng(opts.seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    std::vector<float> buf;
    const bool high_clutter = (opts.type == SceneType::Empty);
    fill_realistic_background(buf, W, H, opts.seed + 101, high_clutter);

    std::vector<TagPlacement> placements;
    std::vector<BBox> used_boxes;

    auto try_add = [&](const TagPlacement& p, double border_margin, double box_pad) -> bool {
        const Mat3 Hom = build_tag_homography(p, W, H);
        const BBox bb = tag_outer_bbox(Hom, 1.32);
        if (!fits_inside_frame(bb, W, H, border_margin)) return false;
        for (const auto& ub : used_boxes) {
            if (bbox_overlaps(bb, ub, box_pad)) return false;
        }
        placements.push_back(p);
        used_boxes.push_back(bb);
        return true;
    };

    if (opts.type == SceneType::Sparse) {
        // 3 tags occupying ~3-5% of total frame area over cluttered gradient background
        scene.description = "3 sparse tags (~3-5% frame area) over textured/gradient robotics background";
        const int n_tags = 3;
        // Target ~4.2% total area across 3 tags => ~1.4% per tag => side ~ sqrt(0.014 * W * H)
        const double base_side = std::sqrt(0.014 * frame_area);
        const double rel_sizes[3] = {0.75, 1.00, 1.20};
        const double anchor_x[3] = {0.20, 0.76, 0.48};
        const double anchor_y[3] = {0.26, 0.30, 0.74};
        const int tag_ids[3] = {7, 42, 128};

        for (int i = 0; i < n_tags; ++i) {
            for (int attempt = 0; attempt < 50; ++attempt) {
                TagPlacement p{};
                p.id = tag_ids[i];
                p.size_px = base_side * rel_sizes[i];
                p.cx = (anchor_x[i] + (u01(rng) - 0.5) * 0.10) * W;
                p.cy = (anchor_y[i] + (u01(rng) - 0.5) * 0.10) * H;
                p.roll_deg = (u01(rng) - 0.5) * 90.0;
                p.pitch_deg = (u01(rng) - 0.5) * 32.0;
                p.yaw_deg = (u01(rng) - 0.5) * 32.0;
                p.black_level = 18.0;
                p.white_level = 236.0;
                if (try_add(p, 12.0, 12.0)) break;
            }
        }
    } else if (opts.type == SceneType::Dense) {
        // 16 tags across a 4x4 jittered grid at varied scales, full 360 rotations, and perspective warps
        scene.description = "16 tags across frame at varying scales, rotations, and perspective warps";
        const int cols = 4, rows = 4;
        const double cell_w = static_cast<double>(W) / cols;
        const double cell_h = static_cast<double>(H) / rows;
        const double min_cell = std::min(cell_w, cell_h);

        int next_id = 10;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const double scale_frac = 0.28 + 0.24 * ((r * 3 + c * 5) % 7) / 6.0;
                const double side = std::max(36.0, min_cell * scale_frac);
                for (int attempt = 0; attempt < 60; ++attempt) {
                    TagPlacement p{};
                    p.id = next_id;
                    p.size_px = side;
                    p.cx = (c + 0.5 + (u01(rng) - 0.5) * 0.30) * cell_w;
                    p.cy = (r + 0.5 + (u01(rng) - 0.5) * 0.30) * cell_h;
                    p.roll_deg = u01(rng) * 360.0;
                    p.pitch_deg = (u01(rng) - 0.5) * 52.0;
                    p.yaw_deg = (u01(rng) - 0.5) * 52.0;
                    p.black_level = 20.0;
                    p.white_level = 235.0;
                    if (try_add(p, 8.0, 6.0)) {
                        next_id += 17;
                        break;
                    }
                }
            }
        }
    } else if (opts.type == SceneType::Challenging) {
        // 8 challenging tags: small 24-40px tags + steep perspective tilt + low contrast + uneven lighting + noise + blur
        scene.description = "8 challenging tags: small (24-40px), steep tilt (35-48 deg), low contrast, uneven lighting, blur (0.75px), Gaussian noise (sigma=7.5)";
        struct Spec {
            int id;
            double ax, ay;
            double size_px;
            double roll, pitch, yaw;
            double blk, wht;
        };
        const double res_scale = static_cast<double>(H) / 720.0;
        // First 4 tags are explicitly small (26-40px absolute pixels even at 4K!),
        // next 4 test steep perspective tilt & low contrast at moderate sizes.
        const Spec specs[8] = {
            {101, 0.16, 0.22, 26.0,  15.0,  12.0, -10.0, 72.0, 182.0},
            {102, 0.38, 0.24, 32.0, -35.0, -18.0,  14.0, 75.0, 180.0},
            {103, 0.62, 0.22, 38.0,  62.0,  22.0, -16.0, 78.0, 178.0},
            {104, 0.84, 0.26, 40.0, 128.0, -24.0,  20.0, 74.0, 184.0},
            {201, 0.18, 0.72, std::max(54.0, 68.0 * res_scale),  22.0,  42.0, -18.0, 78.0, 176.0},
            {202, 0.42, 0.74, std::max(60.0, 80.0 * res_scale), -48.0, -38.0,  26.0, 80.0, 174.0},
            {203, 0.66, 0.70, std::max(56.0, 74.0 * res_scale),  85.0,  34.0,  32.0, 76.0, 178.0},
            {204, 0.85, 0.72, std::max(64.0, 86.0 * res_scale), 160.0, -45.0, -14.0, 82.0, 172.0},
        };
        for (const auto& s : specs) {
            TagPlacement p{};
            p.id = s.id;
            p.cx = s.ax * W;
            p.cy = s.ay * H;
            p.size_px = s.size_px;
            p.roll_deg = s.roll;
            p.pitch_deg = s.pitch;
            p.yaw_deg = s.yaw;
            p.black_level = s.blk;
            p.white_level = s.wht;
            try_add(p, 8.0, 6.0);
        }
    } else {
        scene.description = "0 tags, high-frequency noise, checkerboards, edges & distractors (FP & ROI rejection)";
    }

    apriltag_family_t* fam = tag36h11_create();
    double total_tag_area = 0.0;
    for (const auto& p : placements) {
        GroundTruthTag gt = render_tag(fam, buf, W, H, p);
        total_tag_area += gt.area_px2;
        scene.ground_truth.push_back(gt);
    }
    tag36h11_destroy(fam);

    if (opts.type == SceneType::Challenging) {
        apply_uneven_illumination(buf, W, H);
        apply_gaussian_blur(buf, W, H, 0.75);
        apply_gaussian_noise(buf, 7.5, opts.seed + 777);
    } else if (opts.type == SceneType::Sparse || opts.type == SceneType::Dense) {
        // Subtle realistic camera sensor noise
        apply_gaussian_noise(buf, 2.5, opts.seed + 555);
    }

    scene.image = quantize_u8(buf);
    scene.tag_area_fraction = total_tag_area / frame_area;
    return scene;
}

std::vector<TestScene> generate_standard_suite(uint32_t base_seed) {
    struct Res { int w; int h; };
    const Res resolutions[4] = {
        {640, 480},
        {1280, 720},
        {1920, 1080},
        {3840, 2160},
    };
    const SceneType types[4] = {
        SceneType::Sparse,
        SceneType::Dense,
        SceneType::Challenging,
        SceneType::Empty,
    };

    std::vector<TestScene> suite;
    suite.reserve(16);
    uint32_t idx = 0;
    for (const auto& r : resolutions) {
        for (const auto t : types) {
            SceneOptions opts{};
            opts.width = r.w;
            opts.height = r.h;
            opts.type = t;
            opts.seed = base_seed + idx * 1009u;
            suite.push_back(generate_benchmark_scene(opts));
            ++idx;
        }
    }
    return suite;
}

bool save_scene_pgm_and_json(const TestScene& scene, const std::string& output_prefix) {
    // Write binary P5 PGM
    {
        std::ofstream pgm(output_prefix + ".pgm", std::ios::binary);
        if (!pgm) return false;
        pgm << "P5\n" << scene.width << " " << scene.height << "\n255\n";
        pgm.write(reinterpret_cast<const char*>(scene.image.data()),
                  static_cast<std::streamsize>(scene.image.size()));
        if (!pgm) return false;
    }

    // Write ground truth JSON sidecar
    {
        std::ofstream js(output_prefix + ".json");
        if (!js) return false;
        js << std::fixed << std::setprecision(4);
        js << "{\n";
        js << "  \"name\": \"" << scene.name << "\",\n";
        js << "  \"type\": \"" << scene_type_name(scene.type) << "\",\n";
        js << "  \"width\": " << scene.width << ",\n";
        js << "  \"height\": " << scene.height << ",\n";
        js << "  \"seed\": " << scene.seed << ",\n";
        js << "  \"tag_area_fraction\": " << scene.tag_area_fraction << ",\n";
        js << "  \"description\": \"" << scene.description << "\",\n";
        js << "  \"ground_truth\": [\n";
        for (size_t i = 0; i < scene.ground_truth.size(); ++i) {
            const auto& gt = scene.ground_truth[i];
            js << "    {\n";
            js << "      \"id\": " << gt.id << ",\n";
            js << "      \"center\": [" << gt.center[0] << ", " << gt.center[1] << "],\n";
            js << "      \"corners\": [";
            for (int c = 0; c < 4; ++c) {
                js << "[" << gt.corners[c][0] << ", " << gt.corners[c][1] << "]";
                if (c < 3) js << ", ";
            }
            js << "],\n";
            js << "      \"nominal_size_px\": " << gt.nominal_size_px << ",\n";
            js << "      \"tilt_deg\": " << gt.tilt_deg << ",\n";
            js << "      \"roll_deg\": " << gt.roll_deg << ",\n";
            js << "      \"area_px2\": " << gt.area_px2 << "\n";
            js << "    }" << (i + 1 < scene.ground_truth.size() ? "," : "") << "\n";
        }
        js << "  ]\n";
        js << "}\n";
        if (!js) return false;
    }
    return true;
}

bool load_pgm(const std::string& path, int& width, int& height, std::vector<uint8_t>& data) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::string magic;
    f >> magic;
    if (magic != "P5") return false;

    auto skip_ws_and_comments = [&]() {
        while (f) {
            int ch = f.peek();
            if (ch == '#') {
                std::string dummy;
                std::getline(f, dummy);
            } else if (std::isspace(ch)) {
                f.get();
            } else {
                break;
            }
        }
    };

    skip_ws_and_comments();
    f >> width;
    skip_ws_and_comments();
    f >> height;
    skip_ws_and_comments();
    int maxval = 0;
    f >> maxval;
    if (!f || maxval != 255 || width <= 0 || height <= 0) return false;
    f.get();  // consume single whitespace byte after maxval

    data.resize(static_cast<size_t>(width) * static_cast<size_t>(height));
    f.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()));
    return static_cast<bool>(f);
}

}  // namespace bench
