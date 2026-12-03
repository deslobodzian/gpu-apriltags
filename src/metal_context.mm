#include "metal_context.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "embedded_shaders.hpp"

namespace gpu_apriltags::detail {

namespace {

constexpr const char* kAllKernelNames[] = {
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
    KernelNames::kCclTileLocalUf,
    KernelNames::kCclSeamStitch,
    KernelNames::kCclFlattenAndCount,
    KernelNames::kCclCompactBlobs,
    KernelNames::kExtractBoundaryEdges,
    KernelNames::kWriteEdgeSortIndirectArgs,
    KernelNames::kRadixSortHistogram,
    KernelNames::kRadixSortScanBuckets,
    KernelNames::kRadixSortScanTotals,
    KernelNames::kRadixSortScatter,
    KernelNames::kClusterCountBlockRuns,
    KernelNames::kClusterScanBlockRuns,
    KernelNames::kClusterWriteRunBounds,
    KernelNames::kClusterFilterAndCompact,
    KernelNames::kWriteClustersIndirectArgs,
    KernelNames::kFitQuadsPerCluster,
    KernelNames::kWriteQuadsIndirectArgs,
    KernelNames::kRefineQuadEdges,
    KernelNames::kDecodeCandidateQuads,
    KernelNames::kWriteNmsIndirectArgs,
    KernelNames::kNmsDeduplicateDetections,
};

constexpr const char* kDiskShaderOrder[] = {
    "common_utils.metal",
    "stage0_roi.metal",
    "stage1_threshold.metal",
    "stage2_ccl.metal",
    "stage3_edges_sort.metal",
    "stage4_quad_fit.metal",
    "stage5_refine_edges.metal",
    "stage6_decode_nms.metal",
};

uint64_t fnv1a_64(const std::string& data) {
  uint64_t h = 0xCBF29CE484222325ULL;
  for (unsigned char c : data) {
    h ^= c;
    h *= 0x100000001B3ULL;
  }
  return h;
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
    load_library_and_psos(shader_dir);
  }
}

void MetalContext::load_library_and_psos(const std::string& shader_dir) {
  std::string combined_source;
  uint64_t source_hash = 0;

  if (!shader_dir.empty()) {
    // Hot-reload mode: prepend embedded gpu_types.h (or gpu_types.h relative to shader_dir)
    // and load all present shaders/*.metal files from disk.
    namespace fs = std::filesystem;
    fs::path dir(shader_dir);
    fs::path gpu_types_disk = dir.parent_path() / "include" / "gpu_apriltags" / "gpu_types.h";
    if (fs::is_regular_file(gpu_types_disk)) {
      combined_source += strip_pragma_once(read_file_text(gpu_types_disk));
    } else if (kEmbeddedMslChunkCount > 0) {
      combined_source += kEmbeddedMslChunks[0].source;
    }

    for (const char* fname : kDiskShaderOrder) {
      fs::path p = dir / fname;
      if (fs::is_regular_file(p)) {
        combined_source += "\n#line 1 \"";
        combined_source += fname;
        combined_source += "\"\n";
        combined_source += strip_pragma_once(read_file_text(p));
        combined_source += "\n";
      }
    }
    source_hash = fnv1a_64(combined_source);
  } else {
    size_t total_len = 0;
    for (size_t i = 0; i < kEmbeddedMslChunkCount; ++i) {
      total_len += std::strlen(kEmbeddedMslChunks[i].source);
    }
    combined_source.reserve(total_len + 64);
    for (size_t i = 0; i < kEmbeddedMslChunkCount; ++i) {
      combined_source += kEmbeddedMslChunks[i].source;
    }
    source_hash = kEmbeddedMslHash;
  }

  // Ensure MSL library has at least one dummy kernel if no .metal files exist yet.
  combined_source +=
      "\nkernel void gpu_apriltags_noop_sentinel(uint tid [[thread_position_in_grid]]) { (void)tid; }\n";

  MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
  opts.mathMode = MTLMathModeFast;
  opts.languageVersion = MTLLanguageVersion3_2;

  NSError* err = nil;
  NSString* ns_src = [NSString stringWithUTF8String:combined_source.c_str()];
  library_ = [device_ newLibraryWithSource:ns_src options:opts error:&err];
  if (!library_) {
    std::string msg = err ? std::string(err.localizedDescription.UTF8String) : "unknown error";
    throw std::runtime_error("Metal MSL 3.2 compilation failed:\n" + msg);
  }

  // Optional MTLBinaryArchive cache keyed by content hash (gracefully skipped if unavailable).
  id<MTLBinaryArchive> archive = nil;
  NSURL* archive_url = nil;
  bool archive_dirty = false;
  if (const char* tmpdir = std::getenv("TMPDIR")) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "gpu_apriltags_pso_%016llx.metallib",
                  static_cast<unsigned long long>(source_hash));
    NSString* path = [[NSString stringWithUTF8String:tmpdir]
        stringByAppendingPathComponent:[NSString stringWithUTF8String:buf]];
    archive_url = [NSURL fileURLWithPath:path];

    MTLBinaryArchiveDescriptor* arch_desc = [[MTLBinaryArchiveDescriptor alloc] init];
    if ([[NSFileManager defaultManager] fileExistsAtPath:path]) {
      arch_desc.url = archive_url;
    }
    NSError* arch_err = nil;
    archive = [device_ newBinaryArchiveWithDescriptor:arch_desc error:&arch_err];
    if (!archive && arch_desc.url != nil) {
      // Corrupted or stale cache file — recreate empty archive.
      arch_desc.url = nil;
      archive = [device_ newBinaryArchiveWithDescriptor:arch_desc error:&arch_err];
      archive_dirty = true;
    } else if (archive && arch_desc.url == nil) {
      archive_dirty = true;
    }
  }

  for (const char* name : kAllKernelNames) {
    NSString* fn_name = [NSString stringWithUTF8String:name];
    id<MTLFunction> fn = [library_ newFunctionWithName:fn_name];
    if (!fn) {
      missing_kernels_.emplace_back(name);
      continue;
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
        [device_ newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone reflection:nil error:&pso_err];
    if (!pso) {
      std::string msg = pso_err ? std::string(pso_err.localizedDescription.UTF8String) : "unknown error";
      throw std::runtime_error(std::string("Failed to create Metal PSO for kernel '") + name + "': " + msg);
    }

    if (archive && archive_dirty) {
      NSError* add_err = nil;
      [archive addComputePipelineFunctionsWithDescriptor:desc error:&add_err];
    }

    psos_.emplace(name, pso);
  }

  if (archive && archive_dirty && archive_url && !psos_.empty()) {
    NSError* save_err = nil;
    [archive serializeToURL:archive_url error:&save_err];
    // Ignore serialize failure (e.g. read-only TMPDIR in sandbox).
  }
}

id<MTLComputePipelineState> MetalContext::pso(const char* name) const noexcept {
  auto it = psos_.find(name);
  return (it != psos_.end()) ? it->second : nil;
}

id<MTLComputePipelineState> MetalContext::require_pso(const char* name) const {
  id<MTLComputePipelineState> p = pso(name);
  if (!p) {
    throw std::runtime_error(std::string("Required Metal compute kernel not found in compiled library: ") + name);
  }
  return p;
}

}  // namespace gpu_apriltags::detail
