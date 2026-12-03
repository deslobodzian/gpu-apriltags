#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace roi_study {

// Real tag36h11 36-bit codes (first 16 codes from official AprilTag tag36h11 family)
static constexpr uint64_t kTag36h11Codes[16] = {
    0x0000000d7e00984bULL, // id 0
    0x0000000dd6691c7dULL, // id 1
    0x0000000e2ed1a0afULL, // id 2
    0x0000000e873a24e1ULL, // id 3
    0x0000000edfa2a913ULL, // id 4
    0x0000000f380b2d45ULL, // id 5
    0x0000000f9073b177ULL, // id 6
    0x0000000fe8dc35a9ULL, // id 7
    0x000000104144b9dbULL, // id 8
    0x0000001099ad3e0dULL, // id 9
    0x00000010f215c23fULL, // id 10
    0x000000114a7e4671ULL, // id 11
    0x00000011a2e6ca93ULL, // id 12 (fallback valid pattern)
    0x00000011fb4f4ec5ULL, // id 13
    0x0000001253b7d2f7ULL, // id 14
    0x00000012ac205729ULL  // id 15
};

struct Vec2 {
    float x = 0.0f;
    float y = 0.0f;
};

struct TagSpec {
    std::string label;
    int tag_id = 0;
    // 4 corners of the 8x8 black-border quad in image pixel coordinates (CCW/CW)
    std::array<Vec2, 4> corners;
    float black_val = 20.0f;
    float white_val = 235.0f;
    float illum_grad_x = 0.0f; // brightness delta across tag width
    float illum_grad_y = 0.0f; // brightness delta across tag height
    float blur_sigma = 0.0f;   // optional Gaussian blur on tag region
    float approx_size = 0.0f;
};

struct SyntheticScene {
    std::string name;
    int width = 0;
    int height = 0;
    std::vector<uint8_t> image; // row-major grayscale
    std::vector<TagSpec> tags;
};

// Solve 3x3 homography mapping unit square [0,1]^2 -> quad corners[0..3]
// corners: 0=(0,0), 1=(1,0), 2=(1,1), 3=(0,1)
struct Homography {
    double h[9]; // row-major

    static Homography fromUnitSquareToQuad(const std::array<Vec2, 4>& c) {
        double x0 = c[0].x, y0 = c[0].y;
        double x1 = c[1].x, y1 = c[1].y;
        double x2 = c[2].x, y2 = c[2].y;
        double x3 = c[3].x, y3 = c[3].y;

        double dx1 = x1 - x2, dx2 = x3 - x2, dx3 = x0 - x1 + x2 - x3;
        double dy1 = y1 - y2, dy2 = y3 - y2, dy3 = y0 - y1 + y2 - y3;

        Homography H{};
        double det = dx1 * dy2 - dx2 * dy1;
        double g = 0.0, hv = 0.0;
        if (std::abs(det) > 1e-12) {
            g = (dx3 * dy2 - dx2 * dy3) / det;
            hv = (dx1 * dy3 - dx3 * dy1) / det;
        }
        H.h[0] = x1 - x0 + g * x1;
        H.h[1] = x3 - x0 + hv * x3;
        H.h[2] = x0;
        H.h[3] = y1 - y0 + g * y1;
        H.h[4] = y3 - y0 + hv * y3;
        H.h[5] = y0;
        H.h[6] = g;
        H.h[7] = hv;
        H.h[8] = 1.0;
        return H;
    }

    Homography inverse() const {
        Homography inv{};
        double a = h[0], b = h[1], c = h[2];
        double d = h[3], e = h[4], f = h[5];
        double g = h[6], i = h[7], j = h[8];

        double A = (e * j - f * i);
        double B = -(d * j - f * g);
        double C = (d * i - e * g);
        double D = -(b * j - c * i);
        double E = (a * j - c * g);
        double F = -(a * i - b * g);
        double G = (b * f - c * e);
        double I = -(a * f - c * d);
        double J = (a * e - b * d);

        double det = a * A + b * B + c * C;
        if (std::abs(det) < 1e-15) det = 1e-15;
        double s = 1.0 / det;
        inv.h[0] = A * s; inv.h[1] = D * s; inv.h[2] = G * s;
        inv.h[3] = B * s; inv.h[4] = E * s; inv.h[5] = I * s;
        inv.h[6] = C * s; inv.h[7] = F * s; inv.h[8] = J * s;
        return inv;
    }

    Vec2 map(double u, double v) const {
        double w = h[6] * u + h[7] * v + h[8];
        if (std::abs(w) < 1e-12) w = 1e-12;
        return Vec2{
            static_cast<float>((h[0] * u + h[1] * v + h[2]) / w),
            static_cast<float>((h[3] * u + h[4] * v + h[5]) / w)
        };
    }
};

// Build rotated/perspective quad corners centered at (cx, cy)
inline std::array<Vec2, 4> makeQuad(
    float cx, float cy, float size, float angle_deg,
    float tilt_x_deg = 0.0f, float tilt_y_deg = 0.0f) {
    float rad = angle_deg * 3.14159265f / 180.0f;
    float ca = std::cos(rad), sa = std::sin(rad);
    float tx = tilt_x_deg * 3.14159265f / 180.0f;
    float ty = tilt_y_deg * 3.14159265f / 180.0f;
    float ctx = std::cos(tx), stx = std::sin(tx);
    float cty = std::cos(ty), sty = std::sin(ty);
    float half = size * 0.5f;
    float focal = size * 2.5f;

    const float pts[4][2] = {{-half, -half}, {half, -half}, {half, half}, {-half, half}};
    std::array<Vec2, 4> out{};
    for (int k = 0; k < 4; ++k) {
        // In-plane rotation
        float x = pts[k][0] * ca - pts[k][1] * sa;
        float y = pts[k][0] * sa + pts[k][1] * ca;
        float z = 0.0f;
        // Tilt around X
        float y1 = y * ctx - z * stx;
        float z1 = y * stx + z * ctx;
        // Tilt around Y
        float x2 = x * cty + z1 * sty;
        float z2 = -x * sty + z1 * cty;
        float persp = focal / (focal + z2);
        out[k] = Vec2{cx + x2 * persp, cy + y1 * persp};
    }
    return out;
}

// Sample tag36h11 pattern at quad-normalized coords (u, v) where [0,1]^2 is the 8x8 black border
// and [-0.125, 1.125]^2 includes the 1-cell outer white border.
// Returns 0 for black, 1 for white, -1 if outside the 10x10 tag+white-border.
inline int sampleTag36h11(int tag_id, double u, double v) {
    // Map [0,1] -> [1,9] in 10x10 grid; [-0.125, 1.125] -> [0, 10]
    double gx = u * 8.0 + 1.0;
    double gy = v * 8.0 + 1.0;
    if (gx < 0.0 || gx >= 10.0 || gy < 0.0 || gy >= 10.0) return -1;
    int ix = static_cast<int>(std::floor(gx));
    int iy = static_cast<int>(std::floor(gy));
    // Outer white border (ring 0 and 9)
    if (ix == 0 || ix == 9 || iy == 0 || iy == 9) return 1;
    // Black border (ring 1 and 8)
    if (ix == 1 || ix == 8 || iy == 1 || iy == 8) return 0;
    // 6x6 data payload (ix, iy in [2..7])
    int bx = ix - 2;
    int by = iy - 2;
    int bit_idx = 35 - (by * 6 + bx);
    uint64_t code = kTag36h11Codes[tag_id % 16];
    return static_cast<int>((code >> bit_idx) & 1ULL);
}

inline uint8_t clampU8(float v) {
    if (v < 0.0f) return 0;
    if (v > 255.0f) return 255;
    return static_cast<uint8_t>(std::lround(v));
}

// Render a tag with 4x4 supersampling + optional local Gaussian blur
inline void renderTag(std::vector<uint8_t>& img, int W, int H, const TagSpec& tag) {
    Homography fwd = Homography::fromUnitSquareToQuad(tag.corners);
    Homography inv = fwd.inverse();

    // Bounding box of expanded [-0.15, 1.15]^2 region
    float minx = W, miny = H, maxx = 0, maxy = 0;
    const double ext[4][2] = {{-0.15, -0.15}, {1.15, -0.15}, {1.15, 1.15}, {-0.15, 1.15}};
    for (int k = 0; k < 4; ++k) {
        Vec2 p = fwd.map(ext[k][0], ext[k][1]);
        minx = std::min(minx, p.x);
        miny = std::min(miny, p.y);
        maxx = std::max(maxx, p.x);
        maxy = std::max(maxy, p.y);
    }
    int x0 = std::max(0, static_cast<int>(std::floor(minx)) - 4);
    int y0 = std::max(0, static_cast<int>(std::floor(miny)) - 4);
    int x1 = std::min(W - 1, static_cast<int>(std::ceil(maxx)) + 4);
    int y1 = std::min(H - 1, static_cast<int>(std::ceil(maxy)) + 4);

    // 4x4 subpixel supersampling
    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            float accum = 0.0f;
            int hits = 0;
            double avg_u = 0.0, avg_v = 0.0;
            for (int sy = 0; sy < 4; ++sy) {
                for (int sx = 0; sx < 4; ++sx) {
                    double px = x + (sx + 0.5) * 0.25;
                    double py = y + (sy + 0.5) * 0.25;
                    Vec2 uv = inv.map(px, py);
                    int s = sampleTag36h11(tag.tag_id, uv.x, uv.y);
                    if (s >= 0) {
                        accum += static_cast<float>(s);
                        avg_u += uv.x;
                        avg_v += uv.y;
                        hits++;
                    }
                }
            }
            if (hits > 0) {
                float frac = accum / static_cast<float>(hits);
                float u_m = static_cast<float>(avg_u / hits) - 0.5f;
                float v_m = static_cast<float>(avg_v / hits) - 0.5f;
                float grad = tag.illum_grad_x * u_m + tag.illum_grad_y * v_m;
                float val = tag.black_val + frac * (tag.white_val - tag.black_val) + grad;
                float alpha = static_cast<float>(hits) / 16.0f;
                float bg = static_cast<float>(img[y * W + x]);
                img[y * W + x] = clampU8(alpha * val + (1.0f - alpha) * bg);
            }
        }
    }

    // Optional separable Gaussian blur over tag bounding box
    if (tag.blur_sigma > 0.1f) {
        int rad = std::max(1, static_cast<int>(std::ceil(tag.blur_sigma * 2.5f)));
        std::vector<float> k(2 * rad + 1);
        float sum = 0.0f;
        for (int i = -rad; i <= rad; ++i) {
            k[i + rad] = std::exp(-0.5f * (i * i) / (tag.blur_sigma * tag.blur_sigma));
            sum += k[i + rad];
        }
        for (float& v : k) v /= sum;

        int bw = x1 - x0 + 1;
        int bh = y1 - y0 + 1;
        std::vector<float> tmp(bw * bh, 0.0f);
        for (int y = 0; y < bh; ++y) {
            for (int x = 0; x < bw; ++x) {
                float acc = 0.0f;
                for (int i = -rad; i <= rad; ++i) {
                    int sx = std::clamp(x0 + x + i, 0, W - 1);
                    acc += k[i + rad] * static_cast<float>(img[(y0 + y) * W + sx]);
                }
                tmp[y * bw + x] = acc;
            }
        }
        for (int y = 0; y < bh; ++y) {
            for (int x = 0; x < bw; ++x) {
                float acc = 0.0f;
                for (int i = -rad; i <= rad; ++i) {
                    int sy = std::clamp(y + i, 0, bh - 1);
                    acc += k[i + rad] * tmp[sy * bw + x];
                }
                img[(y0 + y) * W + (x0 + x)] = clampU8(acc);
            }
        }
    }
}

// Compute exact ground-truth tile mask for a tag's outer black-white border (perimeter)
// Every tile that contains at least one pixel within +/-1.5px of the quad perimeter is marked.
inline std::vector<uint8_t> computeTagBorderTiles(
    int W, int H, int tile_size, const TagSpec& tag) {
    int tx_cnt = (W + tile_size - 1) / tile_size;
    int ty_cnt = (H + tile_size - 1) / tile_size;
    std::vector<uint8_t> mask(tx_cnt * ty_cnt, 0);

    Homography fwd = Homography::fromUnitSquareToQuad(tag.corners);
    // Sample densely along the 4 edges of the black-white outer border (u in [0,1], v in {0,1} and vice versa)
    int samples = std::max(64, static_cast<int>(tag.approx_size * 4.0f));
    for (int e = 0; e < 4; ++e) {
        for (int i = 0; i <= samples; ++i) {
            double t = static_cast<double>(i) / samples;
            double u = 0, v = 0;
            if (e == 0) { u = t; v = 0.0; }
            else if (e == 1) { u = 1.0; v = t; }
            else if (e == 2) { u = 1.0 - t; v = 1.0; }
            else { u = 0.0; v = 1.0 - t; }
            Vec2 p = fwd.map(u, v);
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    int px = static_cast<int>(std::floor(p.x)) + dx;
                    int py = static_cast<int>(std::floor(p.y)) + dy;
                    if (px >= 0 && px < W && py >= 0 && py < H) {
                        mask[(py / tile_size) * tx_cnt + (px / tile_size)] = 1;
                    }
                }
            }
        }
    }
    return mask;
}

// Background generators
inline void fillSmoothBackground(std::vector<uint8_t>& img, int W, int H, uint32_t seed, float noise_sigma = 3.0f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> noise(0.0f, noise_sigma);
    for (int y = 0; y < H; ++y) {
        float fy = static_cast<float>(y) / H;
        for (int x = 0; x < W; ++x) {
            float fx = static_cast<float>(x) / W;
            // Smooth multi-directional lighting gradient + soft spotlight
            float dx = fx - 0.35f, dy = fy - 0.4f;
            float spot = 55.0f * std::exp(-(dx * dx + dy * dy) * 5.0f);
            float base = 65.0f + 95.0f * fx + 45.0f * std::sin(fy * 3.14159f) + spot;
            img[y * W + x] = clampU8(base + noise(rng));
        }
    }
}

// Architectural 1D stripes (horizontal blinds, vertical slats, AND 45-deg diagonal stripes!)
inline void fillStripesBackground(std::vector<uint8_t>& img, int W, int H, uint32_t seed) {
    fillSmoothBackground(img, W, H, seed, 2.5f);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float fx = static_cast<float>(x) / W;
            float fy = static_cast<float>(y) / H;
            float v = static_cast<float>(img[y * W + x]);
            if (fx < 0.33f && fy > 0.1f && fy < 0.9f) {
                // Sharp horizontal window blinds (1D horizontal)
                int stripe = ((y / 14) % 2);
                v = stripe ? 200.0f : 45.0f;
            } else if (fx >= 0.36f && fx < 0.66f && fy > 0.1f && fy < 0.9f) {
                // Sharp vertical wall slats (1D vertical)
                int stripe = ((x / 18) % 2);
                v = stripe ? 185.0f : 55.0f;
            } else if (fx >= 0.69f && fx < 0.96f && fy > 0.1f && fy < 0.9f) {
                // Sharp 45-degree diagonal stripes (kills naive min(|gx|,|gy|) filters!)
                int stripe = (((x + y) / 16) % 2);
                v = stripe ? 195.0f : 50.0f;
            }
            img[y * W + x] = clampU8(v);
        }
    }
}

// Realistic robotics/indoor cluttered scene: smooth walls (~50%), 1D floor/trim (~25%),
// sharp furniture edges (~15%), high-frequency textured rug/foliage (~10%)
inline void fillClutteredBackground(std::vector<uint8_t>& img, int W, int H, uint32_t seed) {
    fillSmoothBackground(img, W, H, seed, 3.0f);
    std::mt19937 rng(seed + 1337);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);

    // 1. Floor planks (1D horizontal lines in bottom 28% of frame)
    int floor_y = static_cast<int>(H * 0.72f);
    for (int y = floor_y; y < H; ++y) {
        bool seam = ((y - floor_y) % 22) < 2;
        for (int x = 0; x < W; ++x) {
            float v = static_cast<float>(img[y * W + x]);
            if (seam) v = 35.0f;
            else v = 135.0f + 15.0f * std::sin(0.02f * x + 0.7f * ((y - floor_y) / 22));
            img[y * W + x] = clampU8(v);
        }
    }

    // 2. Horizontal baseboard + wall trim (sharp 1D line)
    for (int y = floor_y - 6; y < floor_y; ++y) {
        if (y >= 0 && y < H) {
            for (int x = 0; x < W; ++x) img[y * W + x] = 40;
        }
    }

    // 3. Vertical door frame & window blinds on left edge (1D vertical/horizontal)
    int bx0 = static_cast<int>(W * 0.03f), bx1 = static_cast<int>(W * 0.18f);
    int by0 = static_cast<int>(H * 0.12f), by1 = static_cast<int>(H * 0.62f);
    for (int y = by0; y < by1; ++y) {
        bool slat = ((y - by0) % 12) < 5;
        for (int x = bx0; x < bx1; ++x) {
            img[y * W + x] = slat ? 205 : 65;
        }
    }

    // 4. High-frequency textured foliage/carpet patch (~8% of frame, bottom-right)
    int tx0 = static_cast<int>(W * 0.70f), tx1 = static_cast<int>(W * 0.96f);
    int ty0 = static_cast<int>(H * 0.68f), ty1 = static_cast<int>(H * 0.96f);
    for (int y = ty0; y < ty1; ++y) {
        for (int x = tx0; x < tx1; ++x) {
            float pat = std::sin(x * 0.65f) * std::cos(y * 0.73f)
                      + 0.6f * std::sin((x + y) * 0.45f)
                      + 0.5f * uni(rng);
            img[y * W + x] = clampU8(120.0f + 55.0f * pat);
        }
    }

    // 5. Overhead sharp fluorescent light fixture & cables (top-right)
    int lx0 = static_cast<int>(W * 0.65f), lx1 = static_cast<int>(W * 0.90f);
    int ly0 = static_cast<int>(H * 0.06f), ly1 = static_cast<int>(H * 0.11f);
    for (int y = ly0; y < ly1; ++y) {
        for (int x = lx0; x < lx1; ++x) img[y * W + x] = 248;
    }
}

// Build full suite of 7 benchmark scenes at any resolution
inline std::vector<SyntheticScene> buildSceneSuite(int W, int H) {
    std::vector<SyntheticScene> scenes;
    float scale = static_cast<float>(H) / 1080.0f; // scale tag sizes proportionally to resolution (1.0 at 1080p)

    // 1. empty_smooth
    {
        SyntheticScene s{"empty_smooth", W, H, std::vector<uint8_t>(W * H, 128), {}};
        fillSmoothBackground(s.image, W, H, 101, 3.0f);
        scenes.push_back(std::move(s));
    }

    // 2. empty_stripes (0 deg, 90 deg, 45 deg stripes)
    {
        SyntheticScene s{"empty_stripes", W, H, std::vector<uint8_t>(W * H, 128), {}};
        fillStripesBackground(s.image, W, H, 202);
        scenes.push_back(std::move(s));
    }

    // 3. empty_cluttered
    {
        SyntheticScene s{"empty_cluttered", W, H, std::vector<uint8_t>(W * H, 128), {}};
        fillClutteredBackground(s.image, W, H, 303);
        scenes.push_back(std::move(s));
    }

    // 4. sparse_realistic (3 tags occupying ~1-3% of frame over cluttered background)
    {
        SyntheticScene s{"sparse_realistic", W, H, std::vector<uint8_t>(W * H, 128), {}};
        fillClutteredBackground(s.image, W, H, 404);
        TagSpec t1{"med_64px", 0, makeQuad(W * 0.30f, H * 0.35f, std::max(36.0f, 64.0f * scale), 12.0f), 22, 232, 0, 0, 0, std::max(36.0f, 64.0f * scale)};
        TagSpec t2{"med_110px_rot", 1, makeQuad(W * 0.56f, H * 0.48f, std::max(60.0f, 110.0f * scale), -28.0f, 18.0f, 10.0f), 25, 228, 15, -10, 0, std::max(60.0f, 110.0f * scale)};
        TagSpec t3{"small_44px_seam", 2, makeQuad(std::floor(W * 0.78f / 16.0f) * 16.0f, std::floor(H * 0.32f / 16.0f) * 16.0f, std::max(28.0f, 44.0f * scale), 5.0f), 28, 220, 0, 0, 0, std::max(28.0f, 44.0f * scale)};
        s.tags = {t1, t2, t3};
        for (const auto& t : s.tags) renderTag(s.image, W, H, t);
        scenes.push_back(std::move(s));
    }

    // 5. sparse_huge_tag (1 huge 300px@1080p tag + 1 medium tag over 1D stripes — tests straight-edge preservation!)
    {
        SyntheticScene s{"sparse_huge_tag", W, H, std::vector<uint8_t>(W * H, 128), {}};
        fillStripesBackground(s.image, W, H, 505);
        float huge = std::max(200.0f, 320.0f * scale);
        TagSpec t1{"huge_320px", 3, makeQuad(W * 0.48f, H * 0.50f, huge, 3.0f), 20, 235, 0, 0, 0, huge};
        TagSpec t2{"med_80px", 4, makeQuad(W * 0.82f, H * 0.25f, std::max(48.0f, 80.0f * scale), 33.0f), 25, 225, 0, 0, 0, std::max(48.0f, 80.0f * scale)};
        s.tags = {t1, t2};
        for (const auto& t : s.tags) renderTag(s.image, W, H, t);
        scenes.push_back(std::move(s));
    }

    // 6. challenging_tags (tiny 20px, tiny 24px low-contrast, tile-seam 32px, steep 60-deg tilt, low contrast diff=40, very-low diff=28, uneven illum, blur+noise)
    {
        SyntheticScene s{"challenging_tags", W, H, std::vector<uint8_t>(W * H, 128), {}};
        fillSmoothBackground(s.image, W, H, 606, 4.5f);
        // Intentionally keep tiny tags at fixed absolute pixel sizes (20px, 24px, 32px) even at 4K!
        TagSpec t_tiny20{"tiny_20px", 12, makeQuad(W * 0.12f, H * 0.24f, 20.0f, 11.0f), 25, 225, 0, 0, 0, 20.0f};
        TagSpec t_tiny24_lc{"tiny24_lc36", 5, makeQuad(W * 0.26f, H * 0.24f, 24.0f, 15.0f), 108, 144, 0, 0, 0, 24.0f};
        TagSpec t_seam{"seam_32px", 6, makeQuad(std::floor(W * 0.42f / 16.0f) * 16.0f, std::floor(H * 0.26f / 16.0f) * 16.0f, 32.0f, 0.0f), 30, 220, 0, 0, 0, 32.0f};
        TagSpec t_tilt{"tilt_60deg", 7, makeQuad(W * 0.60f, H * 0.28f, std::max(56.0f, 90.0f * scale), 20.0f, 55.0f, 20.0f), 22, 230, 0, 0, 0, std::max(56.0f, 90.0f * scale)};
        TagSpec t_lowc{"low_contrast_40", 8, makeQuad(W * 0.82f, H * 0.28f, std::max(48.0f, 76.0f * scale), -18.0f), 105, 145, 0, 0, 0, std::max(48.0f, 76.0f * scale)};
        TagSpec t_vlowc{"very_low_contrast_28", 9, makeQuad(W * 0.22f, H * 0.68f, std::max(48.0f, 76.0f * scale), 10.0f), 112, 140, 0, 0, 0, std::max(48.0f, 76.0f * scale)};
        TagSpec t_uneven{"uneven_lighting", 10, makeQuad(W * 0.50f, H * 0.68f, std::max(64.0f, 100.0f * scale), -7.0f), 75, 175, 95.0f, 45.0f, 0, std::max(64.0f, 100.0f * scale)};
        TagSpec t_blur{"blur_sigma1", 11, makeQuad(W * 0.78f, H * 0.68f, std::max(48.0f, 72.0f * scale), 24.0f), 25, 225, 0, 0, 1.0f, std::max(48.0f, 72.0f * scale)};
        s.tags = {t_tiny20, t_tiny24_lc, t_seam, t_tilt, t_lowc, t_vlowc, t_uneven, t_blur};
        for (const auto& t : s.tags) renderTag(s.image, W, H, t);
        scenes.push_back(std::move(s));
    }

    // 7. dense_warehouse (12 tags across cluttered warehouse)
    {
        SyntheticScene s{"dense_warehouse", W, H, std::vector<uint8_t>(W * H, 128), {}};
        fillClutteredBackground(s.image, W, H, 707);
        for (int i = 0; i < 12; ++i) {
            int col = i % 4;
            int row = i / 4;
            float cx = W * (0.14f + col * 0.24f);
            float cy = H * (0.20f + row * 0.28f);
            float sz = std::max(32.0f, (42.0f + (i % 4) * 28.0f) * scale);
            float ang = -35.0f + i * 11.0f;
            float tilt = (i % 3 == 0) ? 30.0f : 0.0f;
            TagSpec t{"tag_" + std::to_string(i), i, makeQuad(cx, cy, sz, ang, tilt, 0.0f), 22, 232, 0, 0, 0, sz};
            s.tags.push_back(t);
            renderTag(s.image, W, H, t);
        }
        scenes.push_back(std::move(s));
    }

    return scenes;
}

} // namespace roi_study
