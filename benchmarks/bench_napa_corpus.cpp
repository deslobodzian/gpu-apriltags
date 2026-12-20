// Benchmark harness for the public Hugging Face NAPA AprilTag Synthetic Benchmark:
//   https://huggingface.co/datasets/zwatx/napa-apriltag-benchmark (v1.1.0, GPL-3.0-only)
//
// Evaluates gpu_apriltags (Apple Metal: SparseMegakernel & DenseAprilTag3),
// optional NAPA (when compiled with -DHAVE_NAPA), and optional CPU AprilTag 3
// on the exact canonical PNGs and metadata.jsonl ground truth from the corpus.
//
// Key protocol details matching zwatx/napa-apriltag-benchmark:
//   - Evaluation groups (main, stress, range) are always reported separately.
//   - Decoded 8-bit grayscale pixel bytes are verified against `image_sha256`
//     (disable with --no-verify-sha256).
//   - Ground-truth corners use pixel-centre coordinates where (0, 0) is the
//     centre of the top-left pixel. Detectors using pixel-corner coordinates
//     (gpu-apriltags and upstream AprilTag 3) are shifted by (-0.5, -0.5);
//     NAPA already reports pixel-centre coordinates (0.0 shift).
//   - Corner localization error is evaluated per matched tag across all 8
//     dihedral symmetries (4 cyclic shifts x 2 reflections), reporting both
//     worst-corner distance (NAPA's primary metric) and 4-corner RMS.
//   - Common-tag corner comparisons are reported alongside per-backend metrics.
//   - Notes the documented corpus caveat on `decoys-640x480-042` (random decoy
//     payload within Hamming distance 2 of tag36h11 ID 323).
//
// Fetch the dataset first (into git-ignored benchmarks/build/napa_benchmark):
//   ./scripts/fetch_napa_benchmark.sh
// Optionally fetch NAPA source for head-to-head comparison:
//   ./scripts/fetch_napa.sh
// Run:
//   bazel run //benchmarks:bench_napa_corpus -- --splits range
//   bazel run //benchmarks:bench_napa_corpus -- --reps 10

#include <CommonCrypto/CommonDigest.h>
#include <zlib.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

extern "C" {
#include "apriltag.h"
#include "tag36h11.h"
}

#ifdef HAVE_NAPA
#include "napa_core.h"
#endif

#include "bench_common.hpp"
#include "gpu_apriltags/detector.hpp"
#include "gpu_apriltags/types.hpp"

namespace fs = std::filesystem;

namespace {

using Clock = std::chrono::steady_clock;

// ---------------------------------------------------------------------------
// Minimal RFC 8259 JSON parser (zero external dependencies)
// ---------------------------------------------------------------------------
struct JsonValue {
    using Array = std::vector<JsonValue>;
    using Object = std::map<std::string, JsonValue>;
    std::variant<std::nullptr_t, bool, double, std::string, Array, Object> data{nullptr};

    bool is_null() const noexcept { return std::holds_alternative<std::nullptr_t>(data); }
    bool is_bool() const noexcept { return std::holds_alternative<bool>(data); }
    bool is_number() const noexcept { return std::holds_alternative<double>(data); }
    bool is_string() const noexcept { return std::holds_alternative<std::string>(data); }
    bool is_array() const noexcept { return std::holds_alternative<Array>(data); }
    bool is_object() const noexcept { return std::holds_alternative<Object>(data); }

    double as_number() const { return std::get<double>(data); }
    int as_int() const { return static_cast<int>(std::llround(std::get<double>(data))); }
    const std::string& as_string() const { return std::get<std::string>(data); }
    const Array& as_array() const { return std::get<Array>(data); }
    const Object& as_object() const { return std::get<Object>(data); }

    const JsonValue* find(const std::string& key) const {
        if (!is_object()) return nullptr;
        const auto& obj = as_object();
        const auto it = obj.find(key);
        return (it == obj.end()) ? nullptr : &it->second;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& src) : s_(src) {}

    JsonValue parse() {
        skip_ws();
        JsonValue v = parse_value();
        skip_ws();
        if (pos_ != s_.size()) {
            throw std::runtime_error("Trailing characters in JSON at byte " + std::to_string(pos_));
        }
        return v;
    }

private:
    const std::string& s_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < s_.size() &&
               (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
            ++pos_;
        }
    }

    char peek() const {
        if (pos_ >= s_.size()) throw std::runtime_error("Unexpected end of JSON");
        return s_[pos_];
    }

    char get() {
        const char c = peek();
        ++pos_;
        return c;
    }

    JsonValue parse_value() {
        skip_ws();
        const char c = peek();
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') return JsonValue{parse_string()};
        if (c == 't') return parse_literal("true", JsonValue{true});
        if (c == 'f') return parse_literal("false", JsonValue{false});
        if (c == 'n') return parse_literal("null", JsonValue{nullptr});
        if (c == '-' || (c >= '0' && c <= '9')) return JsonValue{parse_number()};
        throw std::runtime_error(std::string("Unexpected JSON token '") + c + "'");
    }

    JsonValue parse_literal(const char* lit, JsonValue val) {
        const size_t n = std::strlen(lit);
        if (s_.compare(pos_, n, lit) != 0) {
            throw std::runtime_error(std::string("Expected literal ") + lit);
        }
        pos_ += n;
        return val;
    }

    std::string parse_string() {
        if (get() != '"') throw std::runtime_error("Expected '\"'");
        std::string out;
        while (pos_ < s_.size()) {
            const char c = get();
            if (c == '"') return out;
            if (c == '\\') {
                const char e = get();
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > s_.size()) throw std::runtime_error("Truncated \\u escape");
                        unsigned code = 0;
                        for (int i = 0; i < 4; ++i) {
                            const char h = s_[pos_++];
                            code <<= 4;
                            if (h >= '0' && h <= '9') code |= static_cast<unsigned>(h - '0');
                            else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned>(h - 'A' + 10);
                            else throw std::runtime_error("Invalid hex in \\u escape");
                        }
                        if (code < 0x80) {
                            out.push_back(static_cast<char>(code));
                        } else if (code < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (code >> 6)));
                            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (code >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                        }
                        break;
                    }
                    default:
                        throw std::runtime_error(std::string("Invalid JSON escape \\") + e);
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    double parse_number() {
        const size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        const std::string sub = s_.substr(start, pos_ - start);
        char* endp = nullptr;
        const double val = std::strtod(sub.c_str(), &endp);
        if (endp == sub.c_str()) throw std::runtime_error("Invalid JSON number: " + sub);
        return val;
    }

    JsonValue parse_array() {
        if (get() != '[') throw std::runtime_error("Expected '['");
        JsonValue::Array arr;
        skip_ws();
        if (peek() == ']') {
            ++pos_;
            return JsonValue{std::move(arr)};
        }
        while (true) {
            arr.push_back(parse_value());
            skip_ws();
            const char c = get();
            if (c == ']') break;
            if (c != ',') throw std::runtime_error("Expected ',' or ']' in JSON array");
        }
        return JsonValue{std::move(arr)};
    }

    JsonValue parse_object() {
        if (get() != '{') throw std::runtime_error("Expected '{'");
        JsonValue::Object obj;
        skip_ws();
        if (peek() == '}') {
            ++pos_;
            return JsonValue{std::move(obj)};
        }
        while (true) {
            skip_ws();
            std::string key = parse_string();
            skip_ws();
            if (get() != ':') throw std::runtime_error("Expected ':' in JSON object");
            obj.emplace(std::move(key), parse_value());
            skip_ws();
            const char c = get();
            if (c == '}') break;
            if (c != ',') throw std::runtime_error("Expected ',' or '}' in JSON object");
        }
        return JsonValue{std::move(obj)};
    }
};

JsonValue parse_json(const std::string& text) {
    JsonParser p(text);
    return p.parse();
}

// ---------------------------------------------------------------------------
// Zero-dependency bit-exact 8-bit grayscale PNG decoder (zlib) + SHA-256
// ---------------------------------------------------------------------------
inline uint32_t read_be32(const uint8_t* p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) |
           static_cast<uint32_t>(p[3]);
}

inline uint8_t paeth_predictor(int a, int b, int c) noexcept {
    const int p = a + b - c;
    const int pa = std::abs(p - a);
    const int pb = std::abs(p - b);
    const int pc = std::abs(p - c);
    if (pa <= pb && pa <= pc) return static_cast<uint8_t>(a);
    if (pb <= pc) return static_cast<uint8_t>(b);
    return static_cast<uint8_t>(c);
}

bool decode_grayscale_png(const fs::path& path,
                          int& width_out,
                          int& height_out,
                          std::vector<uint8_t>& pixels_out,
                          std::string& err_out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err_out = "cannot open " + path.string();
        return false;
    }
    const std::streamsize fsize = f.tellg();
    if (fsize < 33) {
        err_out = "file too small to be PNG: " + path.string();
        return false;
    }
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> raw(static_cast<size_t>(fsize));
    if (!f.read(reinterpret_cast<char*>(raw.data()), fsize)) {
        err_out = "read failed: " + path.string();
        return false;
    }

    static constexpr uint8_t kSig[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
    if (std::memcmp(raw.data(), kSig, 8) != 0) {
        err_out = "invalid PNG signature: " + path.string();
        return false;
    }

    uint32_t w = 0, h = 0;
    uint8_t bit_depth = 0, color_type = 0, comp = 0, filter = 0, interlace = 0;
    bool have_ihdr = false;
    std::vector<uint8_t> idat;
    idat.reserve(raw.size());

    size_t pos = 8;
    while (pos + 12 <= raw.size()) {
        const uint32_t len = read_be32(raw.data() + pos);
        const uint8_t* ctype = raw.data() + pos + 4;
        if (pos + 12 + static_cast<size_t>(len) > raw.size()) {
            err_out = "truncated PNG chunk in " + path.string();
            return false;
        }
        const uint8_t* cdata = raw.data() + pos + 8;
        if (std::memcmp(ctype, "IHDR", 4) == 0) {
            if (len != 13) {
                err_out = "invalid IHDR length in " + path.string();
                return false;
            }
            w = read_be32(cdata);
            h = read_be32(cdata + 4);
            bit_depth = cdata[8];
            color_type = cdata[9];
            comp = cdata[10];
            filter = cdata[11];
            interlace = cdata[12];
            have_ihdr = true;
        } else if (std::memcmp(ctype, "IDAT", 4) == 0) {
            idat.insert(idat.end(), cdata, cdata + len);
        } else if (std::memcmp(ctype, "IEND", 4) == 0) {
            break;
        }
        pos += 12 + static_cast<size_t>(len);
    }

    if (!have_ihdr || w == 0 || h == 0) {
        err_out = "missing IHDR in " + path.string();
        return false;
    }
    if (bit_depth != 8 || color_type != 0 || comp != 0 || filter != 0 || interlace != 0) {
        std::ostringstream oss;
        oss << "unsupported PNG format in " << path.string()
            << " (bit_depth=" << int(bit_depth) << ", color_type=" << int(color_type)
            << ", interlace=" << int(interlace) << "; expected 8-bit non-interlaced grayscale)";
        err_out = oss.str();
        return false;
    }

    const size_t stride_filt = static_cast<size_t>(w) + 1;
    const size_t expected_raw = static_cast<size_t>(h) * stride_filt;
    std::vector<uint8_t> inflated(expected_raw);

    z_stream zs{};
    zs.next_in = idat.data();
    zs.avail_in = static_cast<uInt>(idat.size());
    zs.next_out = inflated.data();
    zs.avail_out = static_cast<uInt>(inflated.size());
    if (inflateInit(&zs) != Z_OK) {
        err_out = "zlib inflateInit failed";
        return false;
    }
    const int zret = inflate(&zs, Z_FINISH);
    const size_t total_out = zs.total_out;
    inflateEnd(&zs);
    if (zret != Z_STREAM_END || total_out != expected_raw) {
        std::ostringstream oss;
        oss << "zlib inflate failed on " << path.string() << " (ret=" << zret
            << ", out=" << total_out << ", expected=" << expected_raw << ")";
        err_out = oss.str();
        return false;
    }

    pixels_out.resize(static_cast<size_t>(w) * static_cast<size_t>(h));
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t* src_row = inflated.data() + static_cast<size_t>(y) * stride_filt;
        const uint8_t ftype = src_row[0];
        const uint8_t* src = src_row + 1;
        uint8_t* dst = pixels_out.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
        const uint8_t* prev = (y > 0) ? (dst - w) : nullptr;

        switch (ftype) {
            case 0:  // None
                std::memcpy(dst, src, w);
                break;
            case 1:  // Sub
                for (uint32_t x = 0; x < w; ++x) {
                    const uint8_t a = (x > 0) ? dst[x - 1] : 0;
                    dst[x] = static_cast<uint8_t>(src[x] + a);
                }
                break;
            case 2:  // Up
                for (uint32_t x = 0; x < w; ++x) {
                    const uint8_t b = prev ? prev[x] : 0;
                    dst[x] = static_cast<uint8_t>(src[x] + b);
                }
                break;
            case 3:  // Average
                for (uint32_t x = 0; x < w; ++x) {
                    const int a = (x > 0) ? dst[x - 1] : 0;
                    const int b = prev ? prev[x] : 0;
                    dst[x] = static_cast<uint8_t>(src[x] + ((a + b) >> 1));
                }
                break;
            case 4:  // Paeth
                for (uint32_t x = 0; x < w; ++x) {
                    const int a = (x > 0) ? dst[x - 1] : 0;
                    const int b = prev ? prev[x] : 0;
                    const int c = (x > 0 && prev) ? prev[x - 1] : 0;
                    dst[x] = static_cast<uint8_t>(src[x] + paeth_predictor(a, b, c));
                }
                break;
            default:
                err_out = "unknown PNG filter type " + std::to_string(int(ftype)) + " in " + path.string();
                return false;
        }
    }

    width_out = static_cast<int>(w);
    height_out = static_cast<int>(h);
    return true;
}

std::string sha256_hex(const uint8_t* data, size_t len) {
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data, static_cast<CC_LONG>(len), digest);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(CC_SHA256_DIGEST_LENGTH * 2, '\0');
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
        out[static_cast<size_t>(2 * i)] = kHex[digest[i] >> 4];
        out[static_cast<size_t>(2 * i + 1)] = kHex[digest[i] & 0x0F];
    }
    return out;
}

// ---------------------------------------------------------------------------
// Corpus metadata structures
// ---------------------------------------------------------------------------
struct CorpusTagTruth {
    int id = -1;
    // Pixel-centre coordinates: (0,0) = centre of top-left pixel.
    // OpenCV canonical order: TL, TR, BR, BL in unrotated marker orientation.
    std::array<std::array<double, 2>, 4> corners{};
    double mean_side_px = 0.0;
};

struct CorpusFrameMeta {
    std::string split;
    std::string file_name;
    fs::path png_path;
    std::string frame_id;
    std::string scenario;
    int frame_index = 0;
    int width = 0;
    int height = 0;
    int nominal_side_px = 0;  // populated for range split from details_json.side_px
    std::string image_sha256;
    std::vector<CorpusTagTruth> tags;
};

std::vector<CorpusFrameMeta> load_split_metadata(const fs::path& dataset_dir,
                                                 const std::string& split,
                                                 const std::string& scenario_filter,
                                                 const std::string& res_filter,
                                                 int max_frames) {
    const fs::path split_dir = dataset_dir / "data" / split;
    const fs::path meta_path = split_dir / "metadata.jsonl";
    std::ifstream in(meta_path);
    if (!in) {
        throw std::runtime_error("Missing metadata file: " + meta_path.string() +
                                 "\nRun ./scripts/fetch_napa_benchmark.sh first.");
    }

    std::vector<CorpusFrameMeta> frames;
    std::string line;
    size_t line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        if (line.empty()) continue;
        const JsonValue rec = parse_json(line);

        CorpusFrameMeta fm{};
        fm.split = split;
        fm.file_name = rec.find("file_name")->as_string();
        fm.png_path = split_dir / fm.file_name;
        fm.frame_id = rec.find("frame_id")->as_string();
        fm.scenario = rec.find("scenario")->as_string();
        fm.frame_index = rec.find("frame_index")->as_int();
        fm.width = rec.find("width")->as_int();
        fm.height = rec.find("height")->as_int();
        if (const auto* sha = rec.find("image_sha256")) {
            fm.image_sha256 = sha->as_string();
        }

        if (!scenario_filter.empty() && fm.scenario != scenario_filter) continue;
        if (!res_filter.empty()) {
            const std::string res = std::to_string(fm.width) + "x" + std::to_string(fm.height);
            if (res != res_filter) continue;
        }

        if (const auto* det_str = rec.find("details_json"); det_str && det_str->is_string() && !det_str->as_string().empty()) {
            try {
                const JsonValue details = parse_json(det_str->as_string());
                if (const auto* side = details.find("side_px"); side && side->is_number()) {
                    fm.nominal_side_px = side->as_int();
                }
            } catch (...) {
            }
        }

        const auto& ids = rec.find("tag_ids")->as_array();
        const auto& corners = rec.find("corners")->as_array();
        const auto& sides = rec.find("mean_side_px")->as_array();
        if (ids.size() != corners.size()) {
            throw std::runtime_error("tag_ids/corners mismatch at " + meta_path.string() + ":" +
                                     std::to_string(line_no));
        }
        fm.tags.reserve(ids.size());
        for (size_t i = 0; i < ids.size(); ++i) {
            CorpusTagTruth t{};
            t.id = ids[i].as_int();
            if (i < sides.size()) t.mean_side_px = sides[i].as_number();
            const auto& tc = corners[i].as_array();
            if (tc.size() != 4) {
                throw std::runtime_error("expected 4 corners at " + fm.frame_id);
            }
            for (size_t c = 0; c < 4; ++c) {
                const auto& pt = tc[c].as_array();
                t.corners[c] = {pt[0].as_number(), pt[1].as_number()};
            }
            fm.tags.push_back(t);
        }

        frames.push_back(std::move(fm));
        if (max_frames > 0 && static_cast<int>(frames.size()) >= max_frames) break;
    }
    return frames;
}

// ---------------------------------------------------------------------------
// Corpus scoring matching zwatx/napa-apriltag-benchmark (cpu_comparison.py)
// ---------------------------------------------------------------------------
struct CorpusDetection {
    int id = -1;
    // Always normalized to pixel-centre coordinates: (0,0) = centre of top-left pixel.
    std::array<std::array<double, 2>, 4> corners{};
};

struct MatchedTagScore {
    int tag_id = -1;
    double worst_px = 0.0;
    double rms_px = 0.0;
    int alignment_idx = 0;  // 0..7: reflected*4 + shift
};

struct FrameScore {
    int true_positive = 0;
    int false_id = 0;
    int duplicate = 0;
    int false_negative = 0;
    bool hit_caveat_decoy_042 = false;
    std::vector<MatchedTagScore> matched;
};

// Best corner alignment across all 8 dihedral symmetries (4 cyclic shifts x 2 reflections).
// Matches `ALIGNMENTS` and `score_detail()` in NAPA's `benchmarks/cpu_comparison.py`.
FrameScore score_frame(const CorpusFrameMeta& meta, const std::vector<CorpusDetection>& dets) {
    std::map<int, const CorpusTagTruth*> expected;
    for (const auto& t : meta.tags) expected[t.id] = &t;

    std::set<int> seen_matched;
    FrameScore out{};

    for (const auto& d : dets) {
        const auto it = expected.find(d.id);
        if (it == expected.end()) {
            ++out.false_id;
            if (meta.frame_id == "decoys-640x480-042" && d.id == 323) {
                out.hit_caveat_decoy_042 = true;
            }
            continue;
        }
        if (seen_matched.count(d.id)) {
            ++out.duplicate;
            continue;
        }
        seen_matched.insert(d.id);
        const CorpusTagTruth& gt = *it->second;

        double best_worst = std::numeric_limits<double>::infinity();
        double best_rms = std::numeric_limits<double>::infinity();
        int best_align = 0;

        for (int refl = 0; refl < 2; ++refl) {
            for (int shift = 0; shift < 4; ++shift) {
                double max_d = 0.0;
                double sum_sq = 0.0;
                for (int c = 0; c < 4; ++c) {
                    const int src_before_shift = (c - shift + 4) & 3;
                    const int src_idx = refl ? (3 - src_before_shift) : src_before_shift;
                    const double dx = d.corners[static_cast<size_t>(src_idx)][0] - gt.corners[static_cast<size_t>(c)][0];
                    const double dy = d.corners[static_cast<size_t>(src_idx)][1] - gt.corners[static_cast<size_t>(c)][1];
                    const double dist = std::hypot(dx, dy);
                    max_d = std::max(max_d, dist);
                    sum_sq += dist * dist;
                }
                if (max_d < best_worst) {
                    best_worst = max_d;
                    best_rms = std::sqrt(sum_sq * 0.25);
                    best_align = refl * 4 + shift;
                }
            }
        }

        out.matched.push_back(MatchedTagScore{d.id, best_worst, best_rms, best_align});
    }

    out.true_positive = static_cast<int>(out.matched.size());
    out.false_negative = static_cast<int>(expected.size()) - out.true_positive;
    return out;
}

double percentile_linear(std::vector<double>& sorted, double q) {
    if (sorted.empty()) return 0.0;
    const double pos = q * static_cast<double>(sorted.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = std::min(sorted.size() - 1, lo + 1);
    const double frac = pos - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

// ---------------------------------------------------------------------------
// Detector backend interface (outputs pixel-centre corners directly)
// ---------------------------------------------------------------------------
class ICorpusBackend {
public:
    virtual ~ICorpusBackend() = default;
    virtual std::string name() const = 0;
    virtual std::string description() const = 0;
    virtual bool is_async() const { return false; }

    // Untimed preparation for frame dimensions and optional pre-loading into SharedImageBuffer.
    virtual void prepare_frame(const uint8_t* /*pixels*/, int /*w*/, int /*h*/) {}

    // Single timed detection call on the already-prepared frame.
    virtual void detect_prepared(const uint8_t* pixels,
                                 int w,
                                 int h,
                                 std::vector<CorpusDetection>& out) = 0;

    // For pipelined async GPU backends: runs warmup + reps pipelined iterations
    // and appends per-frame amortized wall ms to `samples_ms`, filling `out`.
    virtual void run_async_frame(const uint8_t* /*pixels*/,
                                 int /*w*/,
                                 int /*h*/,
                                 int /*warmup*/,
                                 int /*reps*/,
                                 std::vector<double>& /*samples_ms*/,
                                 std::vector<CorpusDetection>& /*out*/) {
        throw std::runtime_error("run_async_frame called on sync backend");
    }
};

#ifdef HAVE_NAPA
class NapaCorpusBackend final : public ICorpusBackend {
public:
    NapaCorpusBackend(int min_tag_px, int threads) : min_tag_px_(min_tag_px), threads_(threads) {
        det_ = napa_create();
        if (!det_) throw std::runtime_error("napa_create failed");
        if (napa_params_size() != static_cast<int>(sizeof(napa_params))) {
            throw std::runtime_error("napa_params layout mismatch");
        }
        napa_family_layout layout{};
        napa_family_info("tag36h11", &layout);
        params_.min_tag_px = min_tag_px;
        params_.max_hamming = layout.recommended_hamming;
        params_.min_contrast = 20;
        params_.min_border_cells = 22;
        params_.sharpening_x100 = 25;
        params_.split_touching = 2;
        if (threads > 1 && napa_set_threads(det_, threads) != 0) {
            throw std::runtime_error("napa_set_threads failed");
        }
        std::ostringstream oss;
        oss << "napa_min" << min_tag_px << "_t" << threads;
        name_ = oss.str();
    }

    ~NapaCorpusBackend() override {
        if (det_) napa_destroy(det_);
    }

    std::string name() const override { return name_; }
    std::string description() const override {
        std::ostringstream oss;
        oss << "NAPA 0.6.1 C core (min_tag_px=" << min_tag_px_ << ", threads=" << threads_
            << ", max_hamming=" << params_.max_hamming << ", pixel_offset=0.0)";
        return oss.str();
    }

    void detect_prepared(const uint8_t* pixels,
                         int w,
                         int h,
                         std::vector<CorpusDetection>& out) override {
        out.clear();
        const int n = napa_detect(det_, pixels, w, h, w, &params_,
                                  found_.data(), static_cast<int>(found_.size()));
        if (n < 0) throw std::runtime_error("napa_detect failed");
        out.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            const napa_detection& f = found_[static_cast<size_t>(i)];
            CorpusDetection d{};
            d.id = f.id;
            // NAPA already outputs OpenCV corner order in pixel-centre coordinates.
            for (int c = 0; c < 4; ++c) {
                d.corners[static_cast<size_t>(c)] = {f.corners[2 * c], f.corners[2 * c + 1]};
            }
            out.push_back(d);
        }
    }

private:
    int min_tag_px_ = 22;
    int threads_ = 1;
    napa_detector* det_ = nullptr;
    napa_params params_{};
    std::vector<napa_detection> found_ = std::vector<napa_detection>(512);
    std::string name_;
};
#endif  // HAVE_NAPA

class CpuAprilTagCorpusBackend final : public ICorpusBackend {
public:
    CpuAprilTagCorpusBackend(float decimate, int threads) : decimate_(decimate), threads_(threads) {
        fam_ = tag36h11_create();
        td_ = apriltag_detector_create();
        apriltag_detector_add_family_bits(td_, fam_, 2);
        td_->quad_decimate = decimate;
        td_->quad_sigma = 0.0f;
        td_->nthreads = threads;
        td_->refine_edges = true;
        td_->decode_sharpening = 0.25;
        std::ostringstream oss;
        oss << "apriltag3_dec" << std::fixed << std::setprecision(1) << decimate << "_t" << threads;
        name_ = oss.str();
    }

    ~CpuAprilTagCorpusBackend() override {
        if (td_) apriltag_detector_destroy(td_);
        if (fam_) tag36h11_destroy(fam_);
    }

    std::string name() const override { return name_; }
    std::string description() const override {
        std::ostringstream oss;
        oss << "AprilTag 3.4.5 CPU (quad_decimate=" << std::fixed << std::setprecision(1)
            << decimate_ << ", threads=" << threads_ << ", refine_edges=1, pixel_offset=-0.5)";
        return oss.str();
    }

    void detect_prepared(const uint8_t* pixels,
                         int w,
                         int h,
                         std::vector<CorpusDetection>& out) override {
        out.clear();
        image_u8_t im = {w, h, w, const_cast<uint8_t*>(pixels)};
        zarray_t* detections = apriltag_detector_detect(td_, &im);
        const int n = zarray_size(detections);
        out.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            apriltag_detection_t* det = nullptr;
            zarray_get(detections, i, &det);
            CorpusDetection d{};
            d.id = det->id;
            // Shift pixel-corner (+0.5) -> pixel-centre (0.0) convention.
            for (int c = 0; c < 4; ++c) {
                d.corners[static_cast<size_t>(c)] = {det->p[c][0] - 0.5, det->p[c][1] - 0.5};
            }
            out.push_back(d);
        }
        apriltag_detections_destroy(detections);
    }

private:
    float decimate_ = 2.0f;
    int threads_ = 1;
    apriltag_family_t* fam_ = nullptr;
    apriltag_detector_t* td_ = nullptr;
    std::string name_;
};

void convert_gpu_detections(const gpu_apriltags::DetectionResult& res,
                            std::vector<CorpusDetection>& out) {
    out.clear();
    out.reserve(res.detections.size());
    for (const auto& t : res.detections) {
        CorpusDetection d{};
        d.id = t.id;
        // gpu_apriltags follows AprilTag 3 pixel-corner coordinates (+0.5 at top-left
        // pixel centre); shift by -0.5 to match the benchmark's pixel-centre convention.
        for (size_t c = 0; c < 4; ++c) {
            d.corners[c] = {static_cast<double>(t.corners[c][0]) - 0.5,
                            static_cast<double>(t.corners[c][1]) - 0.5};
        }
        out.push_back(d);
    }
}

class GpuCorpusBackend final : public ICorpusBackend {
public:
    GpuCorpusBackend(std::string name,
                     std::string desc,
                     gpu_apriltags::DetectorConfig cfg,
                     bool async_mode,
                     bool include_upload)
        : name_(std::move(name)),
          desc_(std::move(desc)),
          async_mode_(async_mode),
          include_upload_(include_upload) {
        detector_ = std::make_unique<gpu_apriltags::GpuAprilTagDetector>(cfg);
    }

    std::string name() const override { return name_; }
    std::string description() const override { return desc_; }
    bool is_async() const override { return async_mode_; }

    void prepare_frame(const uint8_t* pixels, int w, int h) override {
        const uint64_t key = (static_cast<uint64_t>(w) << 32) | static_cast<uint64_t>(h);
        if (!warmed_res_.count(key)) {
            detector_->warmup(static_cast<uint32_t>(w), static_cast<uint32_t>(h));
            warmed_res_.insert(key);
        }
        if (include_upload_) return;
        auto it = bufs_.find(key);
        if (it == bufs_.end()) {
            it = bufs_.emplace(key,
                               detector_->allocate_shared_image(static_cast<uint32_t>(w),
                                                                static_cast<uint32_t>(h), 64))
                     .first;
        }
        active_buf_ = &it->second;
        uint8_t* dst = active_buf_->data();
        const uint32_t dst_stride = active_buf_->stride();
        if (static_cast<int>(dst_stride) == w) {
            std::memcpy(dst, pixels, static_cast<size_t>(w) * static_cast<size_t>(h));
        } else {
            for (int y = 0; y < h; ++y) {
                std::memcpy(dst + static_cast<size_t>(y) * dst_stride,
                            pixels + static_cast<size_t>(y) * static_cast<size_t>(w),
                            static_cast<size_t>(w));
            }
        }
    }

    void detect_prepared(const uint8_t* pixels,
                         int w,
                         int h,
                         std::vector<CorpusDetection>& out) override {
        gpu_apriltags::DetectionResult res;
        if (include_upload_) {
            const gpu_apriltags::ImageView view{pixels, static_cast<uint32_t>(w),
                                                static_cast<uint32_t>(h), static_cast<uint32_t>(w)};
            res = detector_->detect(view);
        } else {
            res = detector_->detect(*active_buf_);
        }
        convert_gpu_detections(res, out);
    }

    void run_async_frame(const uint8_t* /*pixels*/,
                         int /*w*/,
                         int /*h*/,
                         int warmup,
                         int reps,
                         std::vector<double>& samples_ms,
                         std::vector<CorpusDetection>& out) override {
        const int w_iters = std::max(1, warmup);
        const int r_iters = std::max(1, reps);
        // Amortize Metal completion-interrupt coalescing over a steady-state
        // depth-2 pipelined window (pipeline occupancy is identical at t0 and t1).
        constexpr int kBurst = 8;
        auto prev = detector_->detect_async(*active_buf_);
        for (int i = 0; i < w_iters; ++i) {
            auto next = detector_->detect_async(*active_buf_);
            (void)prev.wait();
            prev = std::move(next);
        }
        for (int r = 0; r < r_iters; ++r) {
            const auto t0 = Clock::now();
            for (int k = 0; k < kBurst; ++k) {
                auto next = detector_->detect_async(*active_buf_);
                auto res = prev.wait();
                prev = std::move(next);
                if (r == 0 && k == 0) convert_gpu_detections(res, out);
            }
            const auto t1 = Clock::now();
            samples_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count() /
                                 static_cast<double>(kBurst));
        }
        (void)prev.wait();
    }

private:
    std::string name_;
    std::string desc_;
    bool async_mode_ = false;
    bool include_upload_ = false;
    std::unique_ptr<gpu_apriltags::GpuAprilTagDetector> detector_;
    std::set<uint64_t> warmed_res_;
    std::map<uint64_t, gpu_apriltags::SharedImageBuffer> bufs_;
    gpu_apriltags::SharedImageBuffer* active_buf_ = nullptr;
};

// ---------------------------------------------------------------------------
// Aggregation structures per evaluation group
// ---------------------------------------------------------------------------
struct BucketStats {
    int frames = 0;
    int tags = 0;
    int found = 0;
    int false_ids = 0;
    int duplicates = 0;
    std::vector<double> lat_ms;
    std::vector<double> worst_px;
    std::vector<double> rms_px;
};

struct BackendSplitAccum {
    std::string name;
    int frames = 0;
    int tags = 0;
    int found = 0;
    int false_ids = 0;
    int duplicates = 0;
    bool hit_caveat_decoy_042 = false;
    std::vector<double> all_lat_ms;
    std::vector<double> worst_corner_px;
    std::vector<double> rms_corner_px;
    // Key = (frame_index_in_split << 16) | tag_id -> worst_px (for common-tag tables)
    std::map<uint64_t, double> matched_worst_by_key;
    // Key = scenario name (main/stress) or nominal side px formatted (range)
    std::map<std::string, BucketStats> buckets;
};

// ---------------------------------------------------------------------------
// CLI helpers
// ---------------------------------------------------------------------------
std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        size_t a = 0;
        while (a < item.size() && std::isspace(static_cast<unsigned char>(item[a]))) ++a;
        size_t b = item.size();
        while (b > a && std::isspace(static_cast<unsigned char>(item[b - 1]))) --b;
        if (b > a) out.push_back(item.substr(a, b - a));
    }
    return out;
}

fs::path resolve_default_dataset_dir() {
    const fs::path rel = fs::path("benchmarks") / "build" / "napa_benchmark";
    if (const char* ws = std::getenv("BUILD_WORKSPACE_DIRECTORY"); ws && *ws) {
        return fs::path(ws) / rel;
    }
    return rel;
}

fs::path resolve_user_output_path(const std::string& p) {
    fs::path path(p);
    if (path.is_relative()) {
        if (const char* wd = std::getenv("BUILD_WORKING_DIRECTORY"); wd && *wd) {
            return fs::path(wd) / path;
        }
    }
    return path;
}

void print_usage(std::ostream& os) {
    os << "Usage: bench_napa_corpus [options]\n"
       << "  --dataset DIR        Path to zwatx/napa-apriltag-benchmark (default: benchmarks/build/napa_benchmark)\n"
       << "  --splits LIST        Comma-separated splits: main,stress,range (default: all downloaded splits)\n"
       << "  --scenario NAME      Filter to a single scenario (e.g. blur, low-contrast, decoys)\n"
       << "  --resolution WxH     Filter to a single resolution (e.g. 640x480, 1280x720, 1920x1080)\n"
       << "  --max-frames N       Cap number of frames per split (0 = all)\n"
       << "  --warmup N           Untimed warmup calls per frame per backend (default: 1)\n"
       << "  --reps N             Timed repetitions per frame per backend (default: 3; NAPA protocol uses 10)\n"
       << "  --quick              Shortcut for --warmup 1 --reps 1\n"
       << "  --backends LIST      Comma-separated subset of backend names to run\n"
       << "  --no-async           Exclude pipelined depth-2 async GPU backends\n"
       << "  --with-cpu           Include official CPU AprilTag 3 (dec2.0 & dec1.0, 1T)\n"
       << "  --with-photometric   Include Stage 6.5 photometric interior refinement (metal_dense_dec1.0_photo)\n"
       << "  --with-napa-mt       Include 8-thread NAPA (napa_min22_t8)\n"
       << "  --no-napa            Disable NAPA backends (even if compiled with HAVE_NAPA)\n"
       << "  --include-upload     Time raw ImageView host->GPU staging copy inside GPU detect()\n"
       << "  --no-verify-sha256   Skip per-frame decoded pixel SHA-256 verification\n"
       << "  --no-by-scenario     Skip per-scenario / per-size breakdown tables\n"
       << "  --csv PATH           Write per-frame, per-backend CSV results\n"
       << "  --md PATH            Also write Markdown report summary to PATH\n";
}

// ---------------------------------------------------------------------------
// Reporting
// ---------------------------------------------------------------------------
void emit_split_report(std::ostream& os,
                       const std::string& split,
                       const std::vector<CorpusFrameMeta>& frames,
                       std::vector<BackendSplitAccum>& accums,
                       int reps,
                       bool by_scenario) {
    int total_tags = 0;
    for (const auto& f : frames) total_tags += static_cast<int>(f.tags.size());

    os << "\n## Group: `" << split << "` (" << frames.size() << " frames, " << total_tags
       << " expected tags, " << reps << " timed reps/frame)\n\n";
    os << "| Backend | p50 ms | p95 ms | p99 ms | Mean ms | Found / Tags | Recall | Wrong IDs | Dup "
          "| Worst-Corner p50 / p95 / max (px) | RMS p50 (px) |\n";
    os << "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n";

    for (auto& a : accums) {
        std::sort(a.all_lat_ms.begin(), a.all_lat_ms.end());
        const double p50 = percentile_linear(a.all_lat_ms, 0.50);
        const double p95 = percentile_linear(a.all_lat_ms, 0.95);
        const double p99 = percentile_linear(a.all_lat_ms, 0.99);
        const double mean = a.all_lat_ms.empty()
                                ? 0.0
                                : (std::accumulate(a.all_lat_ms.begin(), a.all_lat_ms.end(), 0.0) /
                                   static_cast<double>(a.all_lat_ms.size()));
        const double recall = (a.tags > 0) ? (100.0 * static_cast<double>(a.found) / static_cast<double>(a.tags)) : 100.0;

        std::sort(a.worst_corner_px.begin(), a.worst_corner_px.end());
        std::sort(a.rms_corner_px.begin(), a.rms_corner_px.end());
        const double cp50 = percentile_linear(a.worst_corner_px, 0.50);
        const double cp95 = percentile_linear(a.worst_corner_px, 0.95);
        const double cmax = a.worst_corner_px.empty() ? 0.0 : a.worst_corner_px.back();
        const double rms50 = percentile_linear(a.rms_corner_px, 0.50);

        os << "| " << a.name << " | " << std::fixed << std::setprecision(3) << p50 << " | " << p95
           << " | " << p99 << " | " << mean << " | " << a.found << "/" << a.tags << " | "
           << std::setprecision(2) << recall << "% | " << a.false_ids;
        if (a.hit_caveat_decoy_042) os << "*";
        os << " | " << a.duplicates << " | ";
        if (a.worst_corner_px.empty()) {
            os << "— | — |\n";
        } else {
            os << std::setprecision(4) << cp50 << " / " << cp95 << " / " << cmax << " | " << rms50 << " |\n";
        }
    }

    bool any_caveat = false;
    for (const auto& a : accums) any_caveat = any_caveat || a.hit_caveat_decoy_042;
    if (any_caveat) {
        os << "\n*Note: `*` indicates 1 detection of tag36h11 ID 323 on `decoys-640x480-042` "
              "(documented corpus caveat: a random decoy payload lies at Hamming distance 2 from ID 323).*\n";
    }

    // Common-tag corner comparison against NAPA reference backend (if present).
    const BackendSplitAccum* ref = nullptr;
    for (const char* pref : {"napa_min22_t1", "napa_min32_t1", "napa_min16_t1"}) {
        for (const auto& a : accums) {
            if (a.name == pref) {
                ref = &a;
                break;
            }
        }
        if (ref) break;
    }
    if (ref && accums.size() > 1 && !ref->matched_worst_by_key.empty()) {
        os << "\n### Common-tag worst-corner error vs `" << ref->name << "` (`" << split << "`)\n\n";
        os << "| Peer Backend | Common Tags | `" << ref->name
           << "` p50 / p95 / max (px) | Peer p50 / p95 / max (px) |\n";
        os << "|---|---:|---:|---:|\n";
        for (const auto& a : accums) {
            if (&a == ref) continue;
            std::vector<double> r_vals, p_vals;
            for (const auto& [k, pv] : a.matched_worst_by_key) {
                const auto it = ref->matched_worst_by_key.find(k);
                if (it != ref->matched_worst_by_key.end()) {
                    r_vals.push_back(it->second);
                    p_vals.push_back(pv);
                }
            }
            if (r_vals.empty()) continue;
            std::sort(r_vals.begin(), r_vals.end());
            std::sort(p_vals.begin(), p_vals.end());
            os << "| " << a.name << " | " << r_vals.size() << " | " << std::fixed << std::setprecision(4)
               << percentile_linear(r_vals, 0.50) << " / " << percentile_linear(r_vals, 0.95)
               << " / " << r_vals.back() << " | " << percentile_linear(p_vals, 0.50) << " / "
               << percentile_linear(p_vals, 0.95) << " / " << p_vals.back() << " |\n";
        }
    }

    if (by_scenario && !accums.empty() && accums.front().buckets.size() > 1) {
        // Preserve deterministic bucket order (numeric order for range `012px..096px`, alpha otherwise).
        std::vector<std::string> bucket_keys;
        for (const auto& [k, _] : accums.front().buckets) bucket_keys.push_back(k);

        os << "\n### Per-" << (split == "range" ? "size" : "scenario") << " breakdown (`" << split
           << "`: found/tags, p50 ms)\n\n| " << (split == "range" ? "Nominal Size" : "Scenario")
           << " | Frames | Tags |";
        for (const auto& a : accums) os << " " << a.name << " |";
        os << "\n|---|---:|---:|";
        for (size_t i = 0; i < accums.size(); ++i) os << "---:|";
        os << "\n";

        for (const auto& bk : bucket_keys) {
            const auto& b0 = accums.front().buckets.at(bk);
            os << "| " << bk << " | " << b0.frames << " | " << b0.tags << " |";
            for (auto& a : accums) {
                auto& b = a.buckets.at(bk);
                std::sort(b.lat_ms.begin(), b.lat_ms.end());
                const double med = percentile_linear(b.lat_ms, 0.50);
                os << " ";
                if (b.tags > 0) {
                    os << b.found << "/" << b.tags;
                } else {
                    os << b.false_ids << " FP";
                }
                os << " (" << std::fixed << std::setprecision(2) << med << "ms) |";
            }
            os << "\n";
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    fs::path dataset_dir = resolve_default_dataset_dir();
    std::vector<std::string> requested_splits;
    std::string scenario_filter;
    std::string res_filter;
    int max_frames = 0;
    int warmup = 1;
    int reps = 3;
    std::set<std::string> backend_filter;
    bool with_async = true;
    bool with_cpu = false;
    bool with_photometric = false;
    bool with_napa_mt = false;
    bool use_napa = true;
    bool include_upload = false;
    bool verify_sha256 = true;
    bool by_scenario = true;
    std::string csv_path;
    std::string md_path;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + flag);
            return argv[++i];
        };
        try {
            if (arg == "--help" || arg == "-h") {
                print_usage(std::cout);
                return 0;
            } else if (arg == "--dataset") {
                dataset_dir = need_val("--dataset");
            } else if (arg == "--splits") {
                requested_splits = split_csv(need_val("--splits"));
            } else if (arg == "--scenario") {
                scenario_filter = need_val("--scenario");
            } else if (arg == "--resolution") {
                res_filter = need_val("--resolution");
            } else if (arg == "--max-frames") {
                max_frames = std::stoi(need_val("--max-frames"));
            } else if (arg == "--warmup") {
                warmup = std::stoi(need_val("--warmup"));
            } else if (arg == "--reps") {
                reps = std::stoi(need_val("--reps"));
            } else if (arg == "--quick") {
                warmup = 1;
                reps = 1;
            } else if (arg == "--backends") {
                for (const auto& b : split_csv(need_val("--backends"))) backend_filter.insert(b);
            } else if (arg == "--no-async") {
                with_async = false;
            } else if (arg == "--with-cpu") {
                with_cpu = true;
            } else if (arg == "--with-photometric") {
                with_photometric = true;
            } else if (arg == "--with-napa-mt") {
                with_napa_mt = true;
            } else if (arg == "--no-napa") {
                use_napa = false;
            } else if (arg == "--include-upload") {
                include_upload = true;
            } else if (arg == "--no-verify-sha256") {
                verify_sha256 = false;
            } else if (arg == "--no-by-scenario") {
                by_scenario = false;
            } else if (arg == "--csv") {
                csv_path = need_val("--csv");
            } else if (arg == "--md") {
                md_path = need_val("--md");
            } else {
                std::cerr << "Unknown option: " << arg << "\n";
                print_usage(std::cerr);
                return 2;
            }
        } catch (const std::exception& e) {
            std::cerr << "Argument error: " << e.what() << "\n";
            return 2;
        }
    }

    warmup = std::max(0, warmup);
    reps = std::max(1, reps);
    if (dataset_dir.is_relative() && !fs::exists(dataset_dir)) {
        if (const char* wd = std::getenv("BUILD_WORKING_DIRECTORY"); wd && *wd) {
            const fs::path wd_cand = fs::path(wd) / dataset_dir;
            if (fs::exists(wd_cand)) dataset_dir = wd_cand;
        }
    }
    if (dataset_dir.is_relative() && !fs::exists(dataset_dir)) {
        if (const char* ws = std::getenv("BUILD_WORKSPACE_DIRECTORY"); ws && *ws) {
            const fs::path ws_cand = fs::path(ws) / dataset_dir;
            if (fs::exists(ws_cand)) dataset_dir = ws_cand;
        }
    }

    if (!gpu_apriltags::GpuAprilTagDetector::is_metal_available()) {
        std::cerr << "Error: no Metal GPU device available.\n";
        return 1;
    }

    // Resolve default splits from whichever splits exist locally.
    if (requested_splits.empty()) {
        for (const char* sp : {"main", "stress", "range"}) {
            if (fs::exists(dataset_dir / "data" / sp / "metadata.jsonl")) {
                requested_splits.emplace_back(sp);
            }
        }
    }
    if (requested_splits.empty()) {
        std::cerr << "Error: no splits found under " << dataset_dir << "\n"
                  << "Download the dataset first with:\n"
                  << "  ./scripts/fetch_napa_benchmark.sh\n";
        return 1;
    }

    // Build selected detector backends.
    std::vector<std::unique_ptr<ICorpusBackend>> backends;
    auto maybe_add = [&](std::unique_ptr<ICorpusBackend> b) {
        if (backend_filter.empty() || backend_filter.count(b->name())) {
            backends.push_back(std::move(b));
        }
    };

#ifdef HAVE_NAPA
    if (use_napa) {
        maybe_add(std::make_unique<NapaCorpusBackend>(32, 1));
        maybe_add(std::make_unique<NapaCorpusBackend>(22, 1));
        maybe_add(std::make_unique<NapaCorpusBackend>(16, 1));
        if (with_napa_mt || backend_filter.count("napa_min22_t8")) {
            maybe_add(std::make_unique<NapaCorpusBackend>(22, 8));
        }
    }
#else
    (void)use_napa;
    (void)with_napa_mt;
#endif

    auto make_sparse_cfg = [](uint32_t min_tag_px, bool async_mode) {
        gpu_apriltags::DetectorConfig cfg{};
        cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
        cfg.pipeline_mode = gpu_apriltags::PipelineMode::SparseMegakernel;
        cfg.min_tag_px = min_tag_px;
        cfg.refine_edges = true;
        cfg.max_hamming = 2;
        cfg.inflight_frames = async_mode ? 2u : 1u;
        return cfg;
    };
    auto make_dense_cfg = [](float decimate, bool photometric) {
        gpu_apriltags::DetectorConfig cfg{};
        cfg.families = {gpu_apriltags::TagFamilyId::Tag36h11};
        cfg.pipeline_mode = gpu_apriltags::PipelineMode::DenseAprilTag3;
        cfg.quad_decimate = decimate;
        cfg.refine_edges = true;
        cfg.refine_photometric_interior = photometric;
        cfg.max_hamming = 2;
        cfg.roi.mode = gpu_apriltags::RoiMode::AutoTileFilter;
        return cfg;
    };

    const char* upload_note = include_upload ? "ImageView upload timed" : "zero-copy SharedImageBuffer";
    maybe_add(std::make_unique<GpuCorpusBackend>(
        "metal_sparse_min22",
        std::string("gpu-apriltags Metal SparseMegakernel (min_tag_px=22, max_hamming=2, ") + upload_note +
            ", pixel_offset=-0.5)",
        make_sparse_cfg(22, false), false, include_upload));
    if (with_async && !include_upload) {
        maybe_add(std::make_unique<GpuCorpusBackend>(
            "metal_sparse_min22_async",
            "gpu-apriltags Metal SparseMegakernel depth-2 pipelined async (min_tag_px=22, max_hamming=2, "
            "zero-copy SharedImageBuffer, pixel_offset=-0.5)",
            make_sparse_cfg(22, true), true, false));
    }
    maybe_add(std::make_unique<GpuCorpusBackend>(
        "metal_sparse_min16",
        std::string("gpu-apriltags Metal SparseMegakernel (min_tag_px=16, max_hamming=2, ") + upload_note +
            ", pixel_offset=-0.5)",
        make_sparse_cfg(16, false), false, include_upload));
    if (with_async && !include_upload) {
        maybe_add(std::make_unique<GpuCorpusBackend>(
            "metal_sparse_min16_async",
            "gpu-apriltags Metal SparseMegakernel depth-2 pipelined async (min_tag_px=16, max_hamming=2, "
            "zero-copy SharedImageBuffer, pixel_offset=-0.5)",
            make_sparse_cfg(16, true), true, false));
    }
    maybe_add(std::make_unique<GpuCorpusBackend>(
        "metal_dense_dec2.0",
        std::string("gpu-apriltags Metal DenseAprilTag3 (quad_decimate=2.0, AutoTileFilter, max_hamming=2, ") +
            upload_note + ", pixel_offset=-0.5)",
        make_dense_cfg(2.0f, false), false, include_upload));
    maybe_add(std::make_unique<GpuCorpusBackend>(
        "metal_dense_dec1.0",
        std::string("gpu-apriltags Metal DenseAprilTag3 (quad_decimate=1.0, AutoTileFilter, max_hamming=2, ") +
            upload_note + ", pixel_offset=-0.5)",
        make_dense_cfg(1.0f, false), false, include_upload));
    if (with_photometric || backend_filter.count("metal_dense_dec1.0_photo")) {
        maybe_add(std::make_unique<GpuCorpusBackend>(
            "metal_dense_dec1.0_photo",
            std::string("gpu-apriltags Metal DenseAprilTag3 + Stage 6.5 photometric interior refinement "
                        "(quad_decimate=1.0, AutoTileFilter, max_hamming=2, ") +
                upload_note + ", pixel_offset=-0.5)",
            make_dense_cfg(1.0f, true), false, include_upload));
    }
    if (with_cpu || backend_filter.count("apriltag3_dec2.0_t1") || backend_filter.count("apriltag3_dec1.0_t1")) {
        maybe_add(std::make_unique<CpuAprilTagCorpusBackend>(2.0f, 1));
        maybe_add(std::make_unique<CpuAprilTagCorpusBackend>(1.0f, 1));
    }

    if (backends.empty()) {
        std::cerr << "Error: no backends matched --backends filter.\n";
        return 2;
    }

    const auto dev = gpu_apriltags::GpuAprilTagDetector::query_device_info();
    const auto hw = bench::query_hardware_info();

    std::ostringstream report;
    report << "# Benchmark: zwatx/napa-apriltag-benchmark (v1.1.0)\n\n"
           << "- **Dataset:** [zwatx/napa-apriltag-benchmark](https://huggingface.co/datasets/zwatx/napa-apriltag-benchmark) "
              "(Zachary Wilson, NAPA AprilTag Synthetic Benchmark, version 1.1.0, 2026, GPL-3.0-only)\n"
           << "- **Hardware:** " << hw.cpu_brand << " (" << hw.perf_cores << "P + " << hw.eff_cores
           << "E cores) | GPU: " << dev.name << "\n"
           << "- **Protocol:** warmup=" << warmup << ", timed_reps=" << reps
           << ", interleaved backend order (seed=2468), sha256_verify="
           << (verify_sha256 ? "on" : "off") << ", gpu_input="
           << (include_upload ? "ImageView (timed copy)" : "SharedImageBuffer (zero-copy)") << "\n"
           << "- **Backends:**\n";
    for (const auto& b : backends) {
        report << "  - `" << b->name() << "`: " << b->description() << "\n";
    }
    std::cout << report.str() << std::flush;

    std::ofstream csv;
    fs::path resolved_csv_path;
    if (!csv_path.empty()) {
        resolved_csv_path = resolve_user_output_path(csv_path);
        csv.open(resolved_csv_path);
        if (!csv) {
            std::cerr << "Error: cannot open CSV output " << resolved_csv_path << "\n";
            return 1;
        }
        csv << "split,frame_id,scenario,resolution,nominal_side_px,backend,tags,true_positive,"
               "false_id,duplicate,false_negative,median_ms,min_ms,max_ms,worst_corner_max_px,"
               "rms_corner_mean_px,caveat_decoy_042\n";
    }

    std::mt19937_64 rng(2468);
    std::vector<uint8_t> pixels;
    std::vector<CorpusDetection> dets;

    for (const auto& split : requested_splits) {
        auto frames = load_split_metadata(dataset_dir, split, scenario_filter, res_filter, max_frames);
        if (frames.empty()) {
            std::cerr << "Warning: 0 frames matched in split '" << split << "'\n";
            continue;
        }

        // Skip frames whose PNG isn't present only if user downloaded a partial subset; warn loudly.
        size_t missing_pngs = 0;
        std::vector<CorpusFrameMeta> available;
        available.reserve(frames.size());
        for (auto& fm : frames) {
            if (fs::exists(fm.png_path)) {
                available.push_back(std::move(fm));
            } else {
                ++missing_pngs;
            }
        }
        if (missing_pngs > 0) {
            std::cerr << "Warning: " << missing_pngs << " PNGs missing in split '" << split
                      << "' (evaluating " << available.size() << " locally present frames).\n";
        }
        if (available.empty()) {
            std::cerr << "Error: no PNG files found for split '" << split << "'.\n";
            return 1;
        }

        std::vector<BackendSplitAccum> accums(backends.size());
        for (size_t bi = 0; bi < backends.size(); ++bi) {
            accums[bi].name = backends[bi]->name();
            accums[bi].all_lat_ms.reserve(available.size() * static_cast<size_t>(std::max(1, reps)));
        }

        std::vector<size_t> order(backends.size());
        std::iota(order.begin(), order.end(), 0);

        const auto split_t0 = Clock::now();
        std::cerr << "\nEvaluating split '" << split << "' (" << available.size() << " frames, "
                  << backends.size() << " backends) ...\n";

        for (size_t fi = 0; fi < available.size(); ++fi) {
            const auto& fm = available[fi];
            int w = 0, h = 0;
            std::string err;
            if (!decode_grayscale_png(fm.png_path, w, h, pixels, err)) {
                std::cerr << "Error decoding " << fm.frame_id << ": " << err << "\n";
                return 1;
            }
            if (w != fm.width || h != fm.height) {
                std::cerr << "Dimension mismatch on " << fm.frame_id << ": PNG is " << w << "x" << h
                          << ", metadata says " << fm.width << "x" << fm.height << "\n";
                return 1;
            }
            if (verify_sha256 && !fm.image_sha256.empty()) {
                const std::string got = sha256_hex(pixels.data(), pixels.size());
                if (got != fm.image_sha256) {
                    std::cerr << "SHA-256 pixel mismatch on " << fm.frame_id << ": expected "
                              << fm.image_sha256 << ", got " << got << "\n";
                    return 1;
                }
            }

            std::string bucket_key = fm.scenario;
            if (split == "range" && fm.nominal_side_px > 0) {
                std::ostringstream bk;
                bk << std::setw(3) << std::setfill('0') << fm.nominal_side_px << "px";
                bucket_key = bk.str();
            }

            // Prepare every backend once for this frame (untimed).
            for (auto& b : backends) {
                b->prepare_frame(pixels.data(), w, h);
            }

            // Per-backend latency buffers for this frame.
            std::vector<std::vector<double>> frame_lats(backends.size());
            std::vector<std::vector<CorpusDetection>> frame_dets(backends.size());

            // Warmup pass (untimed, shuffled).
            for (int wi = 0; wi < warmup; ++wi) {
                std::shuffle(order.begin(), order.end(), rng);
                for (size_t bi : order) {
                    if (!backends[bi]->is_async()) {
                        backends[bi]->detect_prepared(pixels.data(), w, h, dets);
                    }
                }
            }

            // Timed repetitions for sync backends (interleaved & shuffled per rep).
            for (int ri = 0; ri < reps; ++ri) {
                std::shuffle(order.begin(), order.end(), rng);
                for (size_t bi : order) {
                    if (backends[bi]->is_async()) continue;
                    const auto t0 = Clock::now();
                    backends[bi]->detect_prepared(pixels.data(), w, h, dets);
                    const auto t1 = Clock::now();
                    frame_lats[bi].push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                    if (ri == 0) frame_dets[bi] = dets;
                }
            }

            // Pipelined depth-2 async GPU backends.
            for (size_t bi = 0; bi < backends.size(); ++bi) {
                if (!backends[bi]->is_async()) continue;
                backends[bi]->run_async_frame(pixels.data(), w, h, warmup, reps,
                                              frame_lats[bi], frame_dets[bi]);
            }

            // Score & accumulate.
            const int frame_tags = static_cast<int>(fm.tags.size());
            for (size_t bi = 0; bi < backends.size(); ++bi) {
                auto& acc = accums[bi];
                const FrameScore sc = score_frame(fm, frame_dets[bi]);

                acc.frames += 1;
                acc.tags += frame_tags;
                acc.found += sc.true_positive;
                acc.false_ids += sc.false_id;
                acc.duplicates += sc.duplicate;
                acc.hit_caveat_decoy_042 = acc.hit_caveat_decoy_042 || sc.hit_caveat_decoy_042;
                acc.all_lat_ms.insert(acc.all_lat_ms.end(), frame_lats[bi].begin(), frame_lats[bi].end());

                auto& bk = acc.buckets[bucket_key];
                bk.frames += 1;
                bk.tags += frame_tags;
                bk.found += sc.true_positive;
                bk.false_ids += sc.false_id;
                bk.duplicates += sc.duplicate;
                bk.lat_ms.insert(bk.lat_ms.end(), frame_lats[bi].begin(), frame_lats[bi].end());

                double frame_worst_max = 0.0;
                double frame_rms_sum = 0.0;
                for (const auto& m : sc.matched) {
                    acc.worst_corner_px.push_back(m.worst_px);
                    acc.rms_corner_px.push_back(m.rms_px);
                    bk.worst_px.push_back(m.worst_px);
                    bk.rms_px.push_back(m.rms_px);
                    const uint64_t key = (static_cast<uint64_t>(fi) << 16) | static_cast<uint64_t>(m.tag_id);
                    acc.matched_worst_by_key[key] = m.worst_px;
                    frame_worst_max = std::max(frame_worst_max, m.worst_px);
                    frame_rms_sum += m.rms_px;
                }

                if (csv) {
                    auto lats_sorted = frame_lats[bi];
                    std::sort(lats_sorted.begin(), lats_sorted.end());
                    const double fmed = percentile_linear(lats_sorted, 0.50);
                    const double fmin = lats_sorted.empty() ? 0.0 : lats_sorted.front();
                    const double fmax = lats_sorted.empty() ? 0.0 : lats_sorted.back();
                    const double frms = sc.matched.empty()
                                            ? 0.0
                                            : (frame_rms_sum / static_cast<double>(sc.matched.size()));
                    csv << split << "," << fm.frame_id << "," << fm.scenario << "," << fm.width << "x"
                        << fm.height << "," << fm.nominal_side_px << "," << acc.name << "," << frame_tags
                        << "," << sc.true_positive << "," << sc.false_id << "," << sc.duplicate << ","
                        << sc.false_negative << "," << std::fixed << std::setprecision(5) << fmed << ","
                        << fmin << "," << fmax << ",";
                    if (sc.matched.empty()) {
                        csv << ",,";
                    } else {
                        csv << std::setprecision(4) << frame_worst_max << "," << frms << ",";
                    }
                    csv << (sc.hit_caveat_decoy_042 ? 1 : 0) << "\n";
                }
            }

            if ((fi + 1) % 200 == 0 || fi + 1 == available.size()) {
                const double elapsed_s =
                    std::chrono::duration<double>(Clock::now() - split_t0).count();
                std::cerr << "  [" << split << "] " << (fi + 1) << "/" << available.size()
                          << " frames (" << std::fixed << std::setprecision(1) << elapsed_s << "s)\n";
            }
        }

        std::ostringstream split_md;
        emit_split_report(split_md, split, available, accums, reps, by_scenario);
        std::cout << split_md.str() << std::flush;
        report << split_md.str();
    }

    if (!md_path.empty()) {
        const fs::path resolved_md_path = resolve_user_output_path(md_path);
        std::ofstream mf(resolved_md_path);
        if (!mf) {
            std::cerr << "Error: cannot open Markdown output " << resolved_md_path << "\n";
            return 1;
        }
        mf << report.str();
        std::cerr << "Wrote Markdown report to " << resolved_md_path << "\n";
    }
    if (!csv_path.empty()) {
        std::cerr << "Wrote CSV to " << resolved_csv_path << "\n";
    }
    return 0;
}
