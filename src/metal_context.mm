#include "metal_context.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <unistd.h>

#include "embedded_shaders.hpp"

namespace gpu_apriltags::detail {

namespace {

struct ShaderUnitSpec {
  const char* label;
  bool relaxed_math;
  const char* files[3];  // null-terminated list of shader files concatenated in this unit
};

// 8 independent compilation units compiled concurrently across CPU cores.
// Precision-sensitive stages (Stages 5-7, ESM, SRAM crop) use MTLMathModeRelaxed,
// which preserves IEEE NaN/Inf & isfinite() guards while enabling FMA contraction.
// Note: stage_sparse_megakernel.metal's Relaxed kernel (sram_crop_refine_and_decode)
// reuses s5_* and s6_* helpers, so Unit 5 combines stages 5, 6, and sparse_megakernel.
constexpr ShaderUnitSpec kShaderUnits[] = {
    {"stage0_roi",        false, {"stage0_roi.metal", nullptr, nullptr}},                             // 0
    {"stage2_ccl",        false, {"stage2_ccl.metal", nullptr, nullptr}},                             // 1
    {"stage3_edges_sort", false, {"stage3_edges_sort.metal", nullptr, nullptr}},                      // 2
    {"stage4_quad_fit",   false, {"stage4_quad_fit.metal", nullptr, nullptr}},                        // 3
    {"sparse_fast",       false, {"stage_sparse_megakernel.metal", nullptr, nullptr}},                // 4
    {"stage56_sparse",    true,  {"stage5_refine_edges.metal", "stage6_decode_nms.metal",
                                  "stage_sparse_megakernel.metal"}},                                  // 5
    {"stage6b_photo",     true,  {"stage6b_photometric_refine.metal", nullptr, nullptr}},             // 6
    {"stage_esm",         true,  {"stage_esm_track.metal", nullptr, nullptr}},                        // 7
};
constexpr size_t kNumShaderUnits = sizeof(kShaderUnits) / sizeof(kShaderUnits[0]);
constexpr uint32_t kEsmUnitIndex = 7u;

struct KernelPsoSpec {
  const char* name;
  uint32_t unit_idx;
  uint32_t max_tg;
  bool mult_of_simd;
  uint32_t immut_mask;
};

constexpr uint32_t kBit(uint32_t i) { return 1u << i; }

constexpr KernelPsoSpec kKernelSpecs[] = {
    // Unit 0: stage0_roi.metal (Fast)
    {KernelNames::kDecimateAndBlur,       0u, 256u, true,  kBit(0) | kBit(1)},
    {KernelNames::kRoiRasterMask,         0u, 256u, true,  kBit(0) | kBit(1)},
    {KernelNames::kRoiPyr2xDownsample,    0u, 256u, true,  kBit(0) | kBit(1)},
    {KernelNames::kRoiScoreTilesPyr2x,    0u,  64u, true,  kBit(0) | kBit(1)},
    {KernelNames::kRoiScoreTiles,         0u,  64u, true,  kBit(0) | kBit(1)},
    {KernelNames::kRoiTensorPoolH,        0u, 256u, true,  kBit(0) | kBit(1)},
    {KernelNames::kRoiTensorPoolVGate,    0u, 256u, true,  kBit(0) | kBit(1)},
    {KernelNames::kRoiDilateAndCompact,   0u, 256u, true,  kBit(0) | kBit(1)},
    {KernelNames::kRoiWriteIndirectArgs,  0u,   0u, false, kBit(0)},

    // Unit 1: stage2_ccl.metal (Fast)
    {KernelNames::kThresholdAndCclTileLocalUf, 1u, 256u, true, kBit(0) | kBit(1) | kBit(2)},
    {KernelNames::kCclSeamStitch,              1u,  64u, true, kBit(0) | kBit(1) | kBit(2) | kBit(4)},
    {KernelNames::kCclFlattenAndCount,         1u, 256u, true, kBit(0) | kBit(1)},
    {KernelNames::kCclCompactBlobs,            1u, 256u, true, kBit(0) | kBit(1) | kBit(2) | kBit(3)},

    // Unit 2: stage3_edges_sort.metal (Fast)
    {KernelNames::kExtractBoundaryEdges,      2u, 256u, true,  kBit(0) | kBit(1) | kBit(2) | kBit(3) | kBit(4) | kBit(9)},
    {KernelNames::kWriteEdgeSortIndirectArgs, 2u,   0u, false, kBit(0)},
    {KernelNames::kRadixSortHistogram,        2u, 256u, true,  kBit(0) | kBit(1) | kBit(2) | kBit(3)},
    {KernelNames::kRadixSortScanBuckets,      2u, 256u, true,  kBit(0) | kBit(1)},
    {KernelNames::kRadixSortScanTotals,       2u, 256u, true,  kBit(0) | kBit(1)},
    {KernelNames::kRadixSortScatter,          2u, 256u, true,  kBit(0) | kBit(1) | kBit(2) | kBit(3) | kBit(4) | kBit(5) | kBit(6)},
    {KernelNames::kClusterCountBlockRuns,     2u, 256u, true,  kBit(0) | kBit(1) | kBit(2)},
    {KernelNames::kClusterScanBlockRuns,      2u, 256u, true,  kBit(0) | kBit(1)},
    {KernelNames::kClusterWriteRunBounds,     2u, 256u, true,  kBit(0) | kBit(1) | kBit(2) | kBit(3)},
    {KernelNames::kClusterFilterAndCompact,   2u, 256u, true,  kBit(0) | kBit(1) | kBit(2) | kBit(3)},
    {KernelNames::kWriteClustersIndirectArgs, 2u,   0u, false, kBit(0)},

    // Unit 3: stage4_quad_fit.metal (Fast)
    {KernelNames::kFitQuadsPerCluster,     3u, 256u, true,  kBit(0) | kBit(1) | kBit(2) | kBit(3)},
    {KernelNames::kWriteQuadsIndirectArgs, 3u,   0u, false, kBit(0)},

    // Unit 4: stage_sparse_megakernel.metal (Fast)
    {KernelNames::kSparsePyramidAndTileGate, 4u, 256u, true, kBit(0) | kBit(1) | kBit(2)},
    {KernelNames::kSparseHa4BlockCcl,        4u, 128u, true, kBit(0) | kBit(1) | kBit(2) | kBit(3) | kBit(4) | kBit(5)},
    {KernelNames::kSparseStitchAndPropose,   4u, 512u, true, kBit(0) | kBit(1) | kBit(2) | kBit(3) | kBit(4)},

    // Unit 5: stage5_refine_edges + stage6_decode_nms + stage_sparse_megakernel (Relaxed)
    {KernelNames::kRefineQuadEdges,         5u, 128u, true, kBit(0) | kBit(1) | kBit(3)},
    {KernelNames::kDecodeCandidateQuads,    5u,  64u, true, kBit(0) | kBit(1) | kBit(2) | kBit(3) | kBit(4)},
    {KernelNames::kNmsDeduplicateDetections,5u,  64u, true, kBit(0)},
    {KernelNames::kSramCropRefineAndDecode, 5u, 128u, true, kBit(0) | kBit(1) | kBit(2) | kBit(3) | kBit(4)},

    // Unit 6: stage6b_photometric_refine.metal (Relaxed)
    {KernelNames::kPhotometricRefineDetections, 6u, 128u, true, kBit(0) | kBit(1) | kBit(2) | kBit(3) | kBit(5)},
};

constexpr const char* kCacheDirEnvVar = "GPU_APRILTAGS_CACHE_DIR";
constexpr const char* kFallbackTmpDir = "/tmp";
constexpr uint64_t kFnv1a64Prime = 0x100000001B3ULL;
// Archive format tag: bumped whenever compile flags or PSO descriptor hints change.
constexpr uint64_t kArchiveSchemaSalt = 0x5AFE00050006000AULL;

uint64_t fnv1a_64_mix(uint64_t h, std::string_view data) {
  for (unsigned char c : data) {
    h ^= c;
    h *= kFnv1a64Prime;
  }
  return h;
}

// Resolve persistent Metal binary archive directory:
// 1. GPU_APRILTAGS_CACHE_DIR (when set and non-empty),
// 2. TMPDIR (when set and non-empty),
// 3. /tmp fallback.
// Creates the directory if missing; returns std::nullopt if unwritable/non-dir.
std::optional<std::filesystem::path> resolve_binary_archive_dir() {
  namespace fs = std::filesystem;
  auto ensure_dir = [](const char* raw) -> std::optional<fs::path> {
    if (!raw || raw[0] == '\0') return std::nullopt;
    fs::path dir(raw);
    std::error_code ec;
    if (fs::exists(dir, ec)) {
      if (ec || !fs::is_directory(dir, ec)) return std::nullopt;
      return dir;
    }
    ec.clear();
    if (!fs::create_directories(dir, ec) || ec) {
      if (!fs::is_directory(dir, ec) || ec) return std::nullopt;
    }
    return dir;
  };

  if (const char* env_cache = std::getenv(kCacheDirEnvVar);
      env_cache && env_cache[0] != '\0') {
    return ensure_dir(env_cache);
  }
  if (const char* tmpdir = std::getenv("TMPDIR");
      tmpdir && tmpdir[0] != '\0') {
    if (auto dir = ensure_dir(tmpdir)) return dir;
  }
  return ensure_dir(kFallbackTmpDir);
}

std::string strip_pragma_once(const std::string& text) {
  std::istringstream in(text);
  std::ostringstream out;
  std::string line;
  while (std::getline(in, line)) {
    std::string trimmed = line;
    while (!trimmed.empty() && (trimmed.back() == '\r' || trimmed.back() == ' ' || trimmed.back() == '\t')) {
      trimmed.pop_back();
    }
    size_t first = trimmed.find_first_not_of(" \t");
    if (first != std::string::npos && trimmed.substr(first) == "#pragma once") {
      out << "// #pragma once (stripped)\n";
    } else {
      out << line << '\n';
    }
  }
  return out.str();
}

std::string read_file_text(const std::filesystem::path& path) {
  std::ifstream f(path);
  if (!f.is_open()) {
    throw std::runtime_error("Failed to open shader file: " + path.string());
  }
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

void apply_buffer_immutability(MTLComputePipelineDescriptor* desc, uint32_t immut_mask) {
  for (uint32_t idx = 0u; immut_mask != 0u; ++idx, immut_mask >>= 1u) {
    if ((immut_mask & 1u) != 0u) {
      desc.buffers[idx].mutability = MTLMutabilityImmutable;
    }
  }
}

struct EmbeddedLibraryCache {
  std::mutex mu;
  std::unordered_map<uint64_t, std::shared_ptr<const MetalContext::CompiledLibraries>> by_registry_id;
};

EmbeddedLibraryCache& embedded_library_cache() {
  // Immortal singleton avoids releasing retained Metal ObjC objects during
  // static atexit destruction after Metal runtime teardown.
  static auto* cache = new EmbeddedLibraryCache();
  return *cache;
}

}  // namespace

bool MetalContext::is_metal_available() {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    return dev != nil;
  }
}

DeviceInfo MetalContext::query_device_info() {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) {
      throw std::runtime_error("No Metal GPU device available on this system");
    }
    DeviceInfo info{};
    info.name = dev.name ? std::string(dev.name.UTF8String) : std::string("Unknown Metal GPU");
    info.has_unified_memory = (dev.hasUnifiedMemory == YES);
    info.recommended_max_working_set_bytes = static_cast<uint64_t>(dev.recommendedMaxWorkingSetSize);
    info.max_buffer_length_bytes = static_cast<uint64_t>(dev.maxBufferLength);
    info.max_threadgroup_memory_bytes = static_cast<uint64_t>(dev.maxThreadgroupMemoryLength);
    info.simd_width = 32;  // Apple Silicon SIMD width (verified via PSO threadExecutionWidth)
    info.supports_metal3 = ([dev supportsFamily:MTLGPUFamilyMetal3] == YES);
    info.supports_apple9 = ([dev supportsFamily:MTLGPUFamilyApple9] == YES);
    return info;
  }
}

MetalContext::MetalContext(const std::string& shader_dir) {
  @autoreleasepool {
    device_ = MTLCreateSystemDefaultDevice();
    if (!device_) {
      throw std::runtime_error("MTLCreateSystemDefaultDevice() returned nil — Metal GPU unavailable");
    }
    queue_ = [device_ newCommandQueue];
    if (!queue_) {
      throw std::runtime_error("Failed to create MTLCommandQueue");
    }
    compiled_ = shader_dir.empty() ? get_or_compile_embedded_libraries(device_)
                                   : compile_libraries(device_, shader_dir);
  }
}

MetalContext::~MetalContext() {
  if (compiled_) {
    compiled_->wait_archive_save();
  }
}

std::shared_ptr<const MetalContext::CompiledLibraries>
MetalContext::get_or_compile_embedded_libraries(id<MTLDevice> device) {
  auto& cache = embedded_library_cache();
  const uint64_t reg_id = static_cast<uint64_t>(device.registryID);
  std::lock_guard<std::mutex> lock(cache.mu);
  auto it = cache.by_registry_id.find(reg_id);
  if (it != cache.by_registry_id.end() && it->second && it->second->device == device) {
    return it->second;
  }
  auto built = compile_libraries(device, {});
  if (built && built->missing_kernels.empty()) {
    cache.by_registry_id[reg_id] = built;
  }
  return built;
}

std::shared_ptr<const MetalContext::CompiledLibraries>
MetalContext::compile_libraries(id<MTLDevice> device, const std::string& shader_dir) {
  auto out = std::make_shared<CompiledLibraries>();
  out->device = device;

  // 1. Assemble shared header (gpu_types.h + common_utils.metal) and per-file shader bodies.
  std::string gpu_types_src;
  std::string common_src;
  std::unordered_map<std::string, std::string> file_bodies;
  uint64_t source_hash = kArchiveSchemaSalt;

  if (!shader_dir.empty()) {
    namespace fs = std::filesystem;
    fs::path dir(shader_dir);
    fs::path gpu_types_disk = dir.parent_path() / "include" / "gpu_apriltags" / "gpu_types.h";
    if (fs::is_regular_file(gpu_types_disk)) {
      gpu_types_src = strip_pragma_once(read_file_text(gpu_types_disk));
    } else if (kEmbeddedMslChunkCount > 0) {
      for (size_t i = 0; i < kEmbeddedMslChunkCount; ++i) {
        if (std::string_view(kEmbeddedMslChunks[i].name).find("gpu_types.h") != std::string_view::npos) {
          gpu_types_src += kEmbeddedMslChunks[i].source;
        }
      }
    }
    fs::path common_disk = dir / "common_utils.metal";
    if (fs::is_regular_file(common_disk)) {
      common_src = "\n#line 1 \"common_utils.metal\"\n" + strip_pragma_once(read_file_text(common_disk)) + "\n";
    }

    source_hash = fnv1a_64_mix(source_hash, gpu_types_src);
    source_hash = fnv1a_64_mix(source_hash, common_src);

    for (const auto& unit : kShaderUnits) {
      for (const char* fname : unit.files) {
        if (!fname) continue;
        if (file_bodies.find(fname) != file_bodies.end()) continue;
        fs::path p = dir / fname;
        if (fs::is_regular_file(p)) {
          std::string body = "\n#line 1 \"";
          body += fname;
          body += "\"\n";
          body += strip_pragma_once(read_file_text(p));
          body += "\n";
          source_hash = fnv1a_64_mix(source_hash, fname);
          source_hash = fnv1a_64_mix(source_hash, body);
          file_bodies.emplace(fname, std::move(body));
        }
      }
    }
  } else {
    for (size_t i = 0; i < kEmbeddedMslChunkCount; ++i) {
      const std::string_view name(kEmbeddedMslChunks[i].name);
      const char* src = kEmbeddedMslChunks[i].source;
      if (name.find("gpu_types.h") != std::string_view::npos) {
        gpu_types_src += src;
      } else if (name.find("common_utils.metal") != std::string_view::npos) {
        common_src += src;
      } else {
        // Strip leading "shaders/" if present so keys match kShaderUnits::filename.
        const size_t slash = name.rfind('/');
        const std::string base = std::string((slash != std::string_view::npos) ? name.substr(slash + 1) : name);
        file_bodies[base] += src;
      }
    }
    source_hash = kEmbeddedMslHash ^ kArchiveSchemaSalt;
  }

  // Mix GPU device name & family capabilities into archive key to prevent cross-GPU collisions.
  {
    const char* dev_name = device.name ? device.name.UTF8String : "unknown";
    source_hash = fnv1a_64_mix(source_hash, dev_name);
    uint64_t fam_bits = ([device supportsFamily:MTLGPUFamilyMetal3] ? 1ULL : 0ULL) |
                        ([device supportsFamily:MTLGPUFamilyApple9] ? 2ULL : 0ULL);
    source_hash ^= (fam_bits * 0x9e3779b97f4a7c15ULL);
  }

  // 2. Compile all present shader units concurrently across CPU cores.
  const std::string fast_prefix = gpu_types_src + common_src;
  const std::string relaxed_prefix = "#define GPU_APRILTAG_SAFE_MATH 1\n" + gpu_types_src + common_src;

  struct CompileTaskResult {
    id<MTLLibrary> lib = nil;
    std::string error_msg;
  };

  std::vector<std::future<CompileTaskResult>> unit_futures(kNumShaderUnits);
  for (size_t u = 0; u < kNumShaderUnits; ++u) {
    std::string combined_body;
    for (const char* fname : kShaderUnits[u].files) {
      if (!fname) continue;
      const auto it = file_bodies.find(fname);
      if (it != file_bodies.end()) {
        combined_body += it->second;
      }
    }
    if (combined_body.empty()) continue;

    std::string unit_src;
    const std::string& prefix = kShaderUnits[u].relaxed_math ? relaxed_prefix : fast_prefix;
    unit_src.reserve(prefix.size() + combined_body.size() + 16u);
    unit_src += prefix;
    unit_src += combined_body;

    const bool relaxed = kShaderUnits[u].relaxed_math;
    const char* unit_label = kShaderUnits[u].label;
    unit_futures[u] = std::async(
        std::launch::async,
        [device, src = std::move(unit_src), relaxed, unit_label]() -> CompileTaskResult {
          @autoreleasepool {
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            opts.mathMode = relaxed ? MTLMathModeRelaxed : MTLMathModeFast;
            opts.languageVersion = MTLLanguageVersion3_2;

            NSError* err = nil;
            NSString* ns_src = [NSString stringWithUTF8String:src.c_str()];
            id<MTLLibrary> lib = [device newLibraryWithSource:ns_src options:opts error:&err];
            CompileTaskResult res;
            if (!lib) {
              std::string msg = err ? std::string(err.localizedDescription.UTF8String) : "unknown error";
              res.error_msg = std::string("Metal MSL 3.2 (") + (relaxed ? "Relaxed" : "Fast") +
                              ", " + unit_label + ") compilation failed:\n" + msg;
            } else {
              res.lib = lib;
            }
            return res;
          }
        });
  }

  std::vector<id<MTLLibrary>> unit_libs(kNumShaderUnits, nil);
  std::string first_compile_error;
  for (size_t u = 0; u < kNumShaderUnits; ++u) {
    if (!unit_futures[u].valid()) continue;
    CompileTaskResult res = unit_futures[u].get();
    if (!res.error_msg.empty() && first_compile_error.empty()) {
      first_compile_error = std::move(res.error_msg);
    }
    unit_libs[u] = res.lib;
  }
  if (!first_compile_error.empty()) {
    throw std::runtime_error(first_compile_error);
  }

  out->libraries.reserve(kNumShaderUnits);
  for (size_t u = 0; u < kNumShaderUnits; ++u) {
    if (!unit_libs[u]) continue;
    out->libraries.push_back(unit_libs[u]);
    if (!kShaderUnits[u].relaxed_math && !out->library_fast) {
      out->library_fast = unit_libs[u];
    }
    if (kShaderUnits[u].relaxed_math && !out->library_safe) {
      out->library_safe = unit_libs[u];
    }
  }

  // 3. Optional persistent MTLBinaryArchive cache keyed by content + device + schema hash.
  id<MTLBinaryArchive> archive = nil;
  std::filesystem::path archive_path;
  bool archive_loaded_from_disk = false;
  bool archive_dirty = false;
  if (const auto cache_dir = resolve_binary_archive_dir()) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "gpu_apriltags_pso_%016llx.metallib",
                  static_cast<unsigned long long>(source_hash));
    archive_path = *cache_dir / buf;
    NSString* ns_path = [NSString stringWithUTF8String:archive_path.c_str()];
    NSURL* archive_url = [NSURL fileURLWithPath:ns_path];

    MTLBinaryArchiveDescriptor* arch_desc = [[MTLBinaryArchiveDescriptor alloc] init];
    std::error_code exists_ec;
    if (std::filesystem::is_regular_file(archive_path, exists_ec) && !exists_ec) {
      arch_desc.url = archive_url;
    }
    NSError* arch_err = nil;
    archive = [device newBinaryArchiveWithDescriptor:arch_desc error:&arch_err];
    if (!archive && arch_desc.url != nil) {
      // Corrupted, truncated, or driver-mismatched archive on disk: rebuild fresh.
      arch_desc.url = nil;
      arch_err = nil;
      archive = [device newBinaryArchiveWithDescriptor:arch_desc error:&arch_err];
      archive_dirty = (archive != nil);
    } else if (archive) {
      archive_loaded_from_disk = (arch_desc.url != nil);
      archive_dirty = !archive_loaded_from_disk;
    }
  }

  auto build_pso_from_desc = [&](const char* key_name, MTLComputePipelineDescriptor* desc) {
    if (archive) {
      desc.binaryArchives = @[ archive ];
    }

    id<MTLComputePipelineState> pso = nil;
    bool missed_archive = false;
    if (archive && archive_loaded_from_disk) {
      NSError* miss_err = nil;
      pso = [device newComputePipelineStateWithDescriptor:desc
                                                  options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                               reflection:nil
                                                    error:&miss_err];
      if (!pso) {
        missed_archive = true;
      }
    }

    if (!pso) {
      NSError* pso_err = nil;
      pso = [device newComputePipelineStateWithDescriptor:desc
                                                  options:MTLPipelineOptionNone
                                               reflection:nil
                                                    error:&pso_err];
      if (!pso) {
        std::string msg = pso_err ? std::string(pso_err.localizedDescription.UTF8String) : "unknown error";
        throw std::runtime_error(std::string("Failed to create Metal PSO for kernel '") + key_name + "': " + msg);
      }
    }

    if (archive && (archive_dirty || missed_archive)) {
      NSError* add_err = nil;
      [archive addComputePipelineFunctionsWithDescriptor:desc error:&add_err];
      archive_dirty = true;
    }

    out->psos.emplace(key_name, pso);
  };

  for (const auto& spec : kKernelSpecs) {
    id<MTLLibrary> lib = unit_libs[spec.unit_idx];
    if (!lib) {
      out->missing_kernels.emplace_back(spec.name);
      continue;
    }
    NSString* fn_name = [NSString stringWithUTF8String:spec.name];
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    if (!fn) {
      out->missing_kernels.emplace_back(spec.name);
      continue;
    }

    MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
    desc.computeFunction = fn;
    desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = spec.mult_of_simd ? YES : NO;
    if (spec.max_tg > 0u) {
      desc.maxTotalThreadsPerThreadgroup = spec.max_tg;
    }
    apply_buffer_immutability(desc, spec.immut_mask);

    build_pso_from_desc(spec.name, desc);
  }

  // Specialized Direct ESM PSOs (pinhole dead-code-eliminates all lens distortion math!).
  auto build_esm_pso = [&](const char* key_name, bool use_dist) {
    id<MTLLibrary> lib = unit_libs[kEsmUnitIndex];
    if (!lib) {
      out->missing_kernels.emplace_back(key_name);
      return;
    }
    MTLFunctionConstantValues* fcv = [[MTLFunctionConstantValues alloc] init];
    [fcv setConstantValue:&use_dist type:MTLDataTypeBool atIndex:0];
    NSError* fn_err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:@"esm_track_tags" constantValues:fcv error:&fn_err];
    if (!fn) {
      out->missing_kernels.emplace_back(key_name);
      return;
    }
    MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
    desc.computeFunction = fn;
    desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
    desc.maxTotalThreadsPerThreadgroup = 128u;
    apply_buffer_immutability(desc, kBit(0) | kBit(1) | kBit(2) | kBit(3) | kBit(6));

    build_pso_from_desc(key_name, desc);
  };
  build_esm_pso(KernelNames::kEsmTrackTags, true);
  build_esm_pso(KernelNames::kEsmTrackTagsPinhole, false);

  if (archive && archive_dirty && !archive_path.empty() && !out->psos.empty() &&
      out->missing_kernels.empty()) {
    // Offload ~65 ms serializeToURL: to a background thread so constructor returns immediately;
    // ~MetalContext() joins archive_save_future so persistence is deterministic & process-exit safe.
    static std::atomic<uint64_t> s_tmp_seq{0};
    const uint64_t seq = s_tmp_seq.fetch_add(1, std::memory_order_relaxed);
    const std::filesystem::path tmp_path =
        archive_path.string() + ".tmp." +
        std::to_string(static_cast<unsigned long long>(::getpid())) + "." +
        std::to_string(static_cast<unsigned long long>(seq));
    out->archive_save_future = std::async(
        std::launch::async,
        [archive, tmp_path, archive_path]() {
          @autoreleasepool {
            NSURL* tmp_url =
                [NSURL fileURLWithPath:[NSString stringWithUTF8String:tmp_path.c_str()]];
            NSError* save_err = nil;
            const BOOL serialized = [archive serializeToURL:tmp_url error:&save_err];
            std::error_code rm_ec;
            if (serialized) {
              if (::rename(tmp_path.c_str(), archive_path.c_str()) != 0) {
                std::filesystem::remove(tmp_path, rm_ec);
              }
            } else {
              std::filesystem::remove(tmp_path, rm_ec);
            }
          }
        }).share();
  }
  return out;
}

id<MTLComputePipelineState> MetalContext::pso(std::string_view name) const noexcept {
  if (!compiled_ || name.empty()) return nil;
  auto it = compiled_->psos.find(name);
  return (it != compiled_->psos.end()) ? it->second : nil;
}

id<MTLComputePipelineState> MetalContext::pso(const char* name) const noexcept {
  if (!compiled_ || !name) return nil;
  return pso(std::string_view(name));
}

id<MTLComputePipelineState> MetalContext::require_pso(const char* name) const {
  id<MTLComputePipelineState> p = pso(name);
  if (!p) {
    throw std::runtime_error(std::string("Required Metal compute kernel not found in compiled library: ") +
                             (name ? name : "<null>"));
  }
  return p;
}

}  // namespace gpu_apriltags::detail
