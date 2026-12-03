#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "gpu_apriltags/gpu_types.h"
#include "gpu_apriltags/types.hpp"

namespace gpu_apriltags {

// Complete specification of an AprilTag family matching official AprilTag 3
// (`apriltag_family_t`) layout and bit coordinate conventions.
struct TagFamilySpec {
  TagFamilyId id = TagFamilyId::Tag36h11;
  std::string name;

  uint32_t nbits = 0;
  uint32_t width_at_border = 0;
  uint32_t total_width = 0;
  uint32_t min_hamming = 0;
  bool reversed_border = false;

  // Bit coordinates in [0, total_width - 1] matching apriltag_family_t::bit_x/y.
  std::vector<int8_t> bit_x;
  std::vector<int8_t> bit_y;

  // Valid dictionary codewords (ncodes entries, MSB = bit 0).
  std::vector<uint64_t> codes;

  uint32_t max_correctable_hamming() const noexcept {
    return (min_hamming > 0) ? (min_hamming - 1) / 2 : 0;
  }

  // Pack this family's metadata and 90-degree rotation bit permutation into
  // the GPU-friendly ABI struct (`code_offset` is its start index in the flat
  // device codes buffer).
  GpuTagFamilyDesc to_gpu_desc(uint32_t code_offset) const;
};

// Lookup a built-in AprilTag family specification (Tag36h11, Tag25h9,
// Tag16h5, TagStandard41h12). Throws std::invalid_argument on unknown ID.
const TagFamilySpec& get_builtin_family(TagFamilyId id);

// Lookup a built-in family by canonical name ("tag36h11", "tag25h9",
// "tag16h5", "tagStandard41h12"). Throws std::invalid_argument if not found.
const TagFamilySpec& get_family_by_name(std::string_view name);

// Returns all built-in TagFamilyIds supported by this build.
std::vector<TagFamilyId> supported_builtin_families();

// Returns the canonical string name of a TagFamilyId.
std::string_view family_id_to_name(TagFamilyId id) noexcept;

// Rotate a raw tag codeword by 90 degrees clockwise according to `spec`.
uint64_t rotate90_code(uint64_t code, const TagFamilySpec& spec);

}  // namespace gpu_apriltags
