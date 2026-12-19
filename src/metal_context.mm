#include "metal_context.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <unistd.h>

#include "embedded_shaders.hpp"

namespace gpu_apriltags::detail {

namespace {

constexpr const char* kFastKernelNames[] = {
    KernelNames::kDecimateAndBlur,
    KernelNames::kRoiRasterMask,
    KernelNames::kRoiPyr2xDownsample,
    KernelNames::kRoiScoreTilesPyr2x,
    KernelNames::kRoiScoreTiles,
    KernelNames::kRoiTensorPoolH,
    KernelNames::kRoiTensorPoolVGate,
    KernelNames::kRoiDilateAndCompact,
    KernelNames::kRoiWriteIndirectArgs,
    KernelNames::kAdaptiveThreshold,
    KernelNames::kThresholdAndCclTileLocalUf,
    KernelNames::kCclTileLocalUf,
    KernelNames::kCclSeamStitch,
    KernelNames::kCclFlattenAndCount,
    KernelNames::kCclCompactBlobs,
    KernelNames::kExtractBoundaryEdges,
    KernelNames::kWriteEdgeSortIndirectArgs,
    KernelNames::kRadixSortHistogram,
    KernelNames::kRadixSortScanBuckets,
    KernelNames::kRadixSortScanTotals,
    KernelNames::kRadixSortScanBucketsAndTotals,
    KernelNames::kRadixSortScatter,
    KernelNames::kClusterCountBlockRuns,
    KernelNames::kClusterScanBlockRuns,
    KernelNames::kClusterWriteRunBounds,
    KernelNames::kClusterFilterAndCompact,
    KernelNames::kWriteClustersIndirectArgs,
    KernelNames::kFitQuadsPerCluster,
    KernelNames::kWriteQuadsIndirectArgs,
    KernelNames::kSparsePyramidAndTileGate,
    KernelNames::kSparseHa4BlockCcl,
    KernelNames::kSparseStitchAndPropose,
};

// Stage 5–7 & Direct ESM precision-sensitive kernels compiled in a separate MTLMathModeSafe library.
constexpr const char* kSafeKernelNames[] = {
    KernelNames::kRefineQuadEdges,
    KernelNames::kDecodeCandidateQuads,
    KernelNames::kWriteNmsIndirectArgs,
    KernelNames::kNmsDeduplicateDetections,
    KernelNames::kPhotometricRefineDetections,
    KernelNames::kSramCropRefineAndDecode,
};

constexpr const char* kFastDiskShaderOrder[] = {
    "common_utils.metal",
    "stage0_roi.metal",
    "stage1_threshold.metal",
    "stage2_ccl.metal",
    "stage3_edges_sort.metal",
    "stage4_quad_fit.metal",
    "stage_sparse_megakernel.metal",
};

constexpr const char* kSafeDiskShaderOrder[] = {
    "common_utils.metal",
    "stage5_refine_edges.metal",
    "stage6_decode_nms.metal",
    "stage6b_photometric_refine.metal",
    "stage_esm_track.metal",
    "stage_sparse_megakernel.metal",
};

bool is_safe_chunk_name(const char* name) {
  std::string s(name);
  return s.find("stage5_refine_edges.metal") != std::string::npos ||
         s.find("stage6_decode_nms.metal") != std::string::npos ||
         s.find("stage6b_photometric_refine.metal") != std::string::npos ||
         s.find("stage_esm_track.metal") != std::string::npos;
}

bool is_shared_chunk_name(const char* name) {
  std::string s(name);
  return s.find("gpu_types.h") != std::string::npos ||
         s.find("common_utils.metal") != std::string::npos ||
         s.find("stage_sparse_megakernel.metal") != std::string::npos;
}

constexpr const char* kCacheDirEnvVar = "GPU_APRILTAGS_CACHE_DIR";
constexpr const char* kFallbackTmpDir = "/tmp";
constexpr uint64_t kFnv1a64OffsetBasis = 0xCBF29CE484222325ULL;
constexpr uint64_t kFnv1a64Prime = 0x100000001B3ULL;

uint64_t fnv1a_64(const std::string& data) {
  uint64_t h = kFnv1a64OffsetBasis;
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
  std::string fast_source;
  std::string safe_source = "#define GPU_APRILTAG_SAFE_MATH 1\n";
  uint64_t source_hash = 0;

  if (!shader_dir.empty()) {
    // Hot-reload mode: prepend gpu_types.h to both fast (Stages 0–4) and safe (Stages 5–7) libraries.
    namespace fs = std::filesystem;
    fs::path dir(shader_dir);
    fs::path gpu_types_disk = dir.parent_path() / "include" / "gpu_apriltags" / "gpu_types.h";
    std::string gpu_types_src;
    if (fs::is_regular_file(gpu_types_disk)) {
      gpu_types_src = strip_pragma_once(read_file_text(gpu_types_disk));
    } else if (kEmbeddedMslChunkCount > 0) {
      gpu_types_src = kEmbeddedMslChunks[0].source;
    }
    fast_source += gpu_types_src;
    safe_source += gpu_types_src;

    for (const char* fname : kFastDiskShaderOrder) {
      fs::path p = dir / fname;
      if (fs::is_regular_file(p)) {
        fast_source += "\n#line 1 \"";
        fast_source += fname;
        fast_source += "\"\n";
        fast_source += strip_pragma_once(read_file_text(p));
        fast_source += "\n";
      }
    }
    for (const char* fname : kSafeDiskShaderOrder) {
      fs::path p = dir / fname;
      if (fs::is_regular_file(p)) {
        safe_source += "\n#line 1 \"";
        safe_source += fname;
        safe_source += "\"\n";
        safe_source += strip_pragma_once(read_file_text(p));
        safe_source += "\n";
      }
    }
    source_hash = fnv1a_64(fast_source) ^ (fnv1a_64(safe_source) * 0x9e3779b97f4a7c15ULL);
  } else {
    for (size_t i = 0; i < kEmbeddedMslChunkCount; ++i) {
      const char* name = kEmbeddedMslChunks[i].name;
      const char* src = kEmbeddedMslChunks[i].source;
      if (is_shared_chunk_name(name)) {
        fast_source += src;
        safe_source += src;
      } else if (is_safe_chunk_name(name)) {
        safe_source += src;
      } else {
        fast_source += src;
      }
    }
    // Mix safe/fast split tag into cache hash so PSO archive never reuses old fast-math Stage 5/6 binaries.
    source_hash = kEmbeddedMslHash ^ 0x5AFE000500060007ULL;
  }

  // Ensure both MSL libraries have at least one valid kernel entry point.
  fast_source +=
      "\nkernel void gpu_apriltags_noop_fast(uint tid [[thread_position_in_grid]]) { (void)tid; }\n";
  safe_source +=
      "\nkernel void gpu_apriltags_noop_safe(uint tid [[thread_position_in_grid]]) { (void)tid; }\n";

  // 1. Compile Stages 0–4 with MTLMathModeFast.
  {
    MTLCompileOptions* opts_fast = [[MTLCompileOptions alloc] init];
    opts_fast.mathMode = MTLMathModeFast;
    opts_fast.languageVersion = MTLLanguageVersion3_2;

    NSError* err = nil;
    NSString* ns_src = [NSString stringWithUTF8String:fast_source.c_str()];
    out->library_fast = [device newLibraryWithSource:ns_src options:opts_fast error:&err];
    if (!out->library_fast) {
      std::string msg = err ? std::string(err.localizedDescription.UTF8String) : "unknown error";
      throw std::runtime_error("Metal MSL 3.2 (Fast) compilation failed:\n" + msg);
    }
  }

  // 2. Compile Stages 5–7 with MTLMathModeSafe so isfinite() guards, Huber IRLS,
  //    undistortion, homography, and covariance math preserve strict IEEE behavior.
  {
    MTLCompileOptions* opts_safe = [[MTLCompileOptions alloc] init];
    opts_safe.mathMode = MTLMathModeSafe;
    opts_safe.languageVersion = MTLLanguageVersion3_2;

    NSError* err = nil;
    NSString* ns_src = [NSString stringWithUTF8String:safe_source.c_str()];
    out->library_safe = [device newLibraryWithSource:ns_src options:opts_safe error:&err];
    if (!out->library_safe) {
      std::string msg = err ? std::string(err.localizedDescription.UTF8String) : "unknown error";
      throw std::runtime_error("Metal MSL 3.2 (Safe) compilation failed:\n" + msg);
    }
  }

  // Optional persistent MTLBinaryArchive cache keyed by content hash
  // (gracefully skipped if cache dir is unavailable or unwritable).
  id<MTLBinaryArchive> archive = nil;
  std::filesystem::path archive_path;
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
    } else if (archive && arch_desc.url == nil) {
      archive_dirty = true;
    }
  }

  auto build_pso = [&](id<MTLLibrary> lib, const char* name) {
    NSString* fn_name = [NSString stringWithUTF8String:name];
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    if (!fn) {
      out->missing_kernels.emplace_back(name);
      return;
    }

    MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
    desc.computeFunction = fn;
    desc.threadGroupSizeIsMultipleOfThreadExecutionWidth =
        (std::string(name).find("indirect_args") == std::string::npos) ? YES : NO;
    if (archive) {
      desc.binaryArchives = @[ archive ];
    }

    NSError* pso_err = nil;
    id<MTLComputePipelineState> pso =
        [device newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone reflection:nil error:&pso_err];
    if (!pso) {
      std::string msg = pso_err ? std::string(pso_err.localizedDescription.UTF8String) : "unknown error";
      throw std::runtime_error(std::string("Failed to create Metal PSO for kernel '") + name + "': " + msg);
    }

    if (archive && archive_dirty) {
      NSError* add_err = nil;
      [archive addComputePipelineFunctionsWithDescriptor:desc error:&add_err];
    }

    out->psos.emplace(name, pso);
  };

  for (const char* name : kFastKernelNames) {
    build_pso(out->library_fast, name);
  }
  for (const char* name : kSafeKernelNames) {
    build_pso(out->library_safe, name);
  }

  // Specialized Direct ESM PSOs (pinhole dead-code-eliminates all lens distortion math!).
  auto build_esm_pso = [&](const char* key_name, bool use_dist) {
    MTLFunctionConstantValues* fcv = [[MTLFunctionConstantValues alloc] init];
    [fcv setConstantValue:&use_dist type:MTLDataTypeBool atIndex:0];
    NSError* fn_err = nil;
    id<MTLFunction> fn = [out->library_safe newFunctionWithName:@"esm_track_tags" constantValues:fcv error:&fn_err];
    if (!fn) {
      out->missing_kernels.emplace_back(key_name);
      return;
    }
    MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
    desc.computeFunction = fn;
    desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
    if (archive) {
      desc.binaryArchives = @[ archive ];
    }
    NSError* pso_err = nil;
    id<MTLComputePipelineState> pso =
        [device newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone reflection:nil error:&pso_err];
    if (!pso) {
      std::string msg = pso_err ? std::string(pso_err.localizedDescription.UTF8String) : "unknown error";
      throw std::runtime_error(std::string("Failed to create Metal PSO for kernel '") + key_name + "': " + msg);
    }
    if (archive && archive_dirty) {
      NSError* add_err = nil;
      [archive addComputePipelineFunctionsWithDescriptor:desc error:&add_err];
    }
    out->psos.emplace(key_name, pso);
  };
  build_esm_pso(KernelNames::kEsmTrackTags, true);
  build_esm_pso(KernelNames::kEsmTrackTagsPinhole, false);

  if (archive && archive_dirty && !archive_path.empty() && !out->psos.empty() &&
      out->missing_kernels.empty()) {
    // Atomic persistence: serialize into a unique sibling temp file and rename()
    // onto archive_path so concurrent readers or sudden power loss never see a
    // truncated/corrupt .metallib.
    static std::atomic<uint64_t> s_tmp_seq{0};
    const uint64_t seq = s_tmp_seq.fetch_add(1, std::memory_order_relaxed);
    const std::filesystem::path tmp_path =
        archive_path.string() + ".tmp." +
        std::to_string(static_cast<unsigned long long>(::getpid())) + "." +
        std::to_string(static_cast<unsigned long long>(seq));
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
  return out;
}

id<MTLComputePipelineState> MetalContext::pso(const char* name) const noexcept {
  if (!compiled_ || !name) return nil;
  auto it = compiled_->psos.find(name);
  return (it != compiled_->psos.end()) ? it->second : nil;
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
