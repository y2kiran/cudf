/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "delta_binary.cuh"
#include "io/utilities/block_utils.cuh"
#include "page_state_composed.cuh"
#include "page_string_utils.cuh"
#include "parquet_gpu.hpp"

#include <cudf/detail/utilities/cuda.cuh>

#include <cooperative_groups.h>
#include <cub/warp/warp_scan.cuh>
#include <cuda/std/algorithm.lower_bound.h>
#include <cuda/std/algorithm.max.h>
#include <cuda/std/algorithm.min.h>
#include <cuda/std/bit>

namespace cudf::io::parquet::detail {

namespace {

namespace cg = cooperative_groups;

constexpr int decode_block_size              = 128;
constexpr int decode_delta_binary_block_size = 96;

// Size of the ring buffer that maps leaf-value ordinals to output rows (nz_idx). The level
// decoder runs up to two batches ahead of the value consumer and, on nested pages, overshoots
// its target by up to a warp of values, so this needs to exceed 3 * delta_max_batch_size +
// warp_size; anything smaller lets the level decoder wrap onto entries the consumer is reading.
constexpr int delta_nz_buf_size = 4 * delta_max_batch_size;

// One warp decodes and writes each mapped page.
constexpr int32_t decode_delta_binary_with_nz_map_block_size = cudf::detail::warp_size;
// Resident page warps per SM the register budget must allow
constexpr int32_t decode_delta_binary_with_nz_map_min_blocks = 32;

// DELTA_BYTE_ARRAY encoding (incremental encoding or front compression), is used for BYTE_ARRAY
// columns. For each element in a sequence of strings, a prefix length from the preceding string
// and a suffix is stored. The prefix lengths are DELTA_BINARY_PACKED encoded. The suffixes are
// encoded with DELTA_LENGTH_BYTE_ARRAY encoding, which is a DELTA_BINARY_PACKED list of suffix
// lengths, followed by the concatenated suffix data.
struct delta_byte_array_decoder {
  uint8_t const* last_string;       // pointer to last decoded string...needed for its prefix
  uint8_t const* suffix_char_data;  // pointer to the start of character data

  uint8_t* temp_buf;         // scratch for strings skipped over by a leading row range; the next
                             // batch overwrites it from its start each round
  uint8_t* prefix_seed;      // one reserved slot ahead of temp_buf holding a durable copy of the
                             // last decoded string, used to seed the next batch's first prefix
  uint32_t start_val;        // decoded strings up to this index will be dumped to temp_buf
  uint32_t last_string_len;  // length of the last decoded string

  delta_binary_decoder prefixes;  // state of decoder for prefix lengths
  delta_binary_decoder suffixes;  // state of decoder for suffix lengths

  // initialize the prefixes and suffixes blocks
  __device__ void init(
    uint8_t const* start, uint8_t const* end, uint32_t start_idx, uint8_t* temp, size_t temp_size)
  {
    auto const* suffix_start = prefixes.find_end_of_block(start, end);
    suffix_char_data         = suffixes.find_end_of_block(suffix_start, end);
    last_string              = nullptr;
    // the temp allocation holds one leading string slot (see
    // `compute_delta_page_string_sizes_kernel`) followed by delta_max_batch_size scratch slots.
    // reserve the leading slot for the last decoded string so it stays clear of the scratch, which
    // each round overwrites from its start.
    prefix_seed = temp;
    temp_buf    = temp + temp_size / (delta_max_batch_size + 1);
    start_val   = start_idx;
  }

  // kind of like an inclusive scan for strings. takes prefix_len bytes from preceding
  // string and prepends to the suffix we've already copied into place. called from
  // within loop over values_in_mb, so this only needs to handle a single warp worth of data
  // at a time.
  __device__ void string_scan(uint8_t* strings_out,
                              uint8_t const* last_string,
                              uint32_t start_idx,
                              uint32_t end_idx,
                              uint32_t offset,
                              uint32_t lane_id)
  {
    using cudf::detail::warp_size;

    // let p(n) === length(prefix(string_n))
    //
    // if p(n-1) > p(n), then string_n can be completed when string_n-2 is completed. likewise if
    // p(m) > p(n), then string_n can be completed with string_m-1. however, if p(m) < p(n), then m
    // is a "blocker" for string_n; string_n can be completed only after string_m is.
    //
    // we will calculate the nearest blocking position for each lane, and then fill in string_0. we
    // then iterate, finding all lanes that have had their "blocker" filled in and completing them.
    // when all lanes are filled in, we return. this will still hit the worst case if p(n-1) < p(n)
    // for all n
    __shared__ __align__(8) int64_t prefix_lens[warp_size];
    __shared__ __align__(8) uint8_t const* offsets[warp_size];

    uint32_t const ln_idx   = start_idx + lane_id;
    uint64_t prefix_len     = ln_idx < end_idx ? prefixes.value_at(ln_idx) : 0;
    uint8_t* const lane_out = ln_idx < end_idx ? strings_out + offset : nullptr;

    // if all prefix_len's are zero, then there's nothing to do
    if (__all_sync(0xffff'ffff, prefix_len == 0)) { return; }

    prefix_lens[lane_id] = prefix_len;
    offsets[lane_id]     = lane_out;
    __syncwarp();

    // find a neighbor to the left that has a prefix length less than this lane. once that
    // neighbor is complete, this lane can be completed.
    int blocker = lane_id - 1;
    while (blocker > 0 && prefix_lens[blocker] != 0 && prefix_len <= prefix_lens[blocker]) {
      blocker--;
    }

    // fill in lane 0 (if necessary)
    if (lane_id == 0 && prefix_len > 0) {
      memcpy(lane_out, last_string, prefix_len);
      prefix_lens[0] = prefix_len = 0;
    }
    __syncwarp();

    // now fill in blockers until done
    for (uint32_t i = 1; i < warp_size && i + start_idx < end_idx; i++) {
      // record whether this lane's blocker is complete before any lane writes below
      // prevents race condition accessing prefix_lens
      bool const completed = prefix_len != 0 && prefix_lens[blocker] == 0 && lane_out != nullptr;
      __syncwarp();
      if (completed) {
        memcpy(lane_out, offsets[blocker], prefix_len);
        prefix_lens[lane_id] = prefix_len = 0;
      }
      __syncwarp();

      // check for finished
      if (__all_sync(0xffff'ffff, prefix_len == 0)) { return; }
    }
  }

  // calculate a mini-batch of string values, writing the results to
  // `strings_out`. starting at global index `start_idx` and decoding
  // up to `num_values` strings.
  // called by all threads in a warp. used for strings <= 32 chars.
  // returns number of bytes written
  __device__ size_t calculate_string_values(uint8_t* strings_out,
                                            uint32_t start_idx,
                                            uint32_t num_values,
                                            uint32_t lane_id)
  {
    using cudf::detail::warp_size;
    using WarpScan = cub::WarpScan<uint64_t>;
    __shared__ WarpScan::TempStorage scan_temp;

    if (start_idx >= suffixes.value_count) { return 0; }
    auto end_idx = start_idx + min(suffixes.values_per_mb, num_values);
    end_idx      = min(end_idx, static_cast<uint32_t>(suffixes.value_count));

    auto p_strings_out = strings_out;
    auto p_temp_out    = temp_buf;

    auto copy_batch = [&](uint8_t* out, uint32_t idx, uint32_t end) {
      uint32_t const ln_idx = idx + lane_id;

      // calculate offsets into suffix data
      uint64_t const suffix_len = ln_idx < end ? suffixes.value_at(ln_idx) : 0;
      uint64_t suffix_off       = 0;
      WarpScan(scan_temp).ExclusiveSum(suffix_len, suffix_off);

      // calculate offsets into string data
      uint64_t const prefix_len = ln_idx < end ? prefixes.value_at(ln_idx) : 0;
      uint64_t const string_len = prefix_len + suffix_len;

      // get offset into output for each lane
      uint64_t string_off, warp_total;
      WarpScan(scan_temp).ExclusiveSum(string_len, string_off, warp_total);
      auto const so_ptr = out + string_off;

      // copy suffixes into string data
      if (ln_idx < end) { memcpy(so_ptr + prefix_len, suffix_char_data + suffix_off, suffix_len); }
      __syncwarp();

      // copy prefixes into string data.
      string_scan(out, last_string, idx, end, string_off, lane_id);
      __syncwarp();

      // save the position of the last computed string. this will be used in
      // the next iteration to reconstruct the string in lane 0.
      if (ln_idx == end - 1 || (ln_idx < end && lane_id == 31)) {
        // set last_string to this lane's string
        last_string     = out + string_off;
        last_string_len = string_len;
        // and consume used suffix_char_data
        suffix_char_data += suffix_off + suffix_len;
      }

      return warp_total;
    };

    uint64_t string_total = 0;
    for (int idx = start_idx; idx < end_idx; idx += warp_size) {
      auto const n_in_batch = min(warp_size, end_idx - idx);
      // account for the case where start_val occurs in the middle of this batch
      if (idx < start_val && idx + n_in_batch > start_val) {
        // dump idx...start_val into temp_buf
        copy_batch(p_temp_out, idx, start_val);
        __syncwarp();

        // start_val...idx + n_in_batch into strings_out
        auto nbytes = copy_batch(p_strings_out, start_val, idx + n_in_batch);
        p_strings_out += nbytes;
        string_total = nbytes;
      } else {
        if (idx < start_val) {
          p_temp_out += copy_batch(p_temp_out, idx, end_idx);
        } else {
          auto nbytes = copy_batch(p_strings_out, idx, end_idx);
          p_strings_out += nbytes;
          string_total += nbytes;
        }
      }
      __syncwarp();
    }

    // the next batch overwrites the temp scratch from its start, so if the last decoded string
    // lives there, preserve it in the reserved seed slot ahead of the scratch
    if (end_idx <= start_val && last_string != prefix_seed) {
      // snapshot before lane 0 overwrites last_string below; without this sync, other lanes'
      // (unused but still issued) reads of last_string can race with lane 0's write of it.
      uint8_t const* const last_string_snapshot = last_string;
      uint32_t const last_string_len_snapshot   = last_string_len;
      __syncwarp();
      if (lane_id == 0) {
        memcpy(prefix_seed, last_string_snapshot, last_string_len_snapshot);
        last_string = prefix_seed;
      }
      __syncwarp();
    }

    return string_total;
  }

  // character parallel version of CalculateStringValues(). This is faster for strings longer than
  // 32 chars.
  __device__ size_t calculate_string_values_cp(uint8_t* strings_out,
                                               uint32_t start_idx,
                                               uint32_t num_values,
                                               uint32_t lane_id)
  {
    using cudf::detail::warp_size;
    __shared__ __align__(8) uint8_t* so_ptr;

    if (start_idx >= suffixes.value_count) { return 0; }
    auto end_idx = start_idx + min(suffixes.values_per_mb, num_values);
    end_idx      = min(end_idx, static_cast<uint32_t>(suffixes.value_count));

    if (lane_id == 0) { so_ptr = start_idx < start_val ? temp_buf : strings_out; }
    __syncwarp();

    uint64_t string_total = 0;
    for (int idx = start_idx; idx < end_idx; idx++) {
      uint64_t const suffix_len = suffixes.value_at(idx);
      uint64_t const prefix_len = prefixes.value_at(idx);
      uint64_t const string_len = prefix_len + suffix_len;

      // copy prefix and suffix data into current strings_out position
      // for longer strings use a 4-byte version stolen from gather_chars_fn_string_parallel.
      if (string_len > 64) {
        if (prefix_len > 0) { wideStrcpy(so_ptr, last_string, prefix_len, lane_id); }
        if (suffix_len > 0) {
          wideStrcpy(so_ptr + prefix_len, suffix_char_data, suffix_len, lane_id);
        }
      } else {
        for (int i = lane_id; i < string_len; i += warp_size) {
          so_ptr[i] = i < prefix_len ? last_string[i] : suffix_char_data[i - prefix_len];
        }
      }
      __syncwarp();

      if (idx >= start_val) { string_total += string_len; }

      if (lane_id == 0) {
        last_string     = so_ptr;
        last_string_len = string_len;
        suffix_char_data += suffix_len;
        if (idx == start_val - 1) {
          so_ptr = strings_out;
        } else {
          so_ptr += string_len;
        }
      }
      __syncwarp();
    }

    // the next batch overwrites the temp scratch from its start, so if the last decoded string
    // lives there, preserve it in the reserved seed slot ahead of the scratch
    if (end_idx <= start_val && last_string != prefix_seed) {
      // snapshot before lane 0 overwrites last_string below; without this sync, other lanes'
      // (unused but still issued) reads of last_string can race with lane 0's write of it.
      uint8_t const* const last_string_snapshot = last_string;
      uint32_t const last_string_len_snapshot   = last_string_len;
      __syncwarp();
      if (lane_id == 0) {
        memcpy(prefix_seed, last_string_snapshot, last_string_len_snapshot);
        last_string = prefix_seed;
      }
      __syncwarp();
    }

    return string_total;
  }

  // dump strings before start_val to temp buf. decodes one warp_size-wide pass per round, so
  // any mini-block size is supported. called by all threads in a thread block.
  __device__ void skip(bool use_char_ll,
                       cg::thread_block const& block,
                       cg::thread_block_tile<cudf::detail::warp_size, cg::thread_block> const& warp)
  {
    using cudf::detail::warp_size;

    // is this even necessary? return if asking to skip the whole block.
    if (start_val >= prefixes.num_encoded_values(true)) { return; }

    uint32_t skip_pos = 0;
    while (skip_pos < start_val) {
      // warp 0 decodes a pass of prefixes and warp 1 a pass of suffixes. this will potentially
      // decode past start_val, and those values stay resident in the rolling buffers for the
      // decode loop that follows. dispatch on a compile-time-constant decoder per warp (as the
      // main decode loop does) rather than a runtime-selected `db` pointer: selecting the object
      // at runtime makes the compiler speculatively load both prefixes and suffixes on every
      // `db->` access, so the suffix warp reads prefix state (and vice versa) while the other
      // warp writes it, which compute-sanitizer racecheck reports as a cross-warp hazard.
      if (warp.meta_group_rank() == 0) {
        prefixes.decode_next_pass(warp);
      } else if (warp.meta_group_rank() == 1) {
        suffixes.decode_next_pass(warp);
      }
      block.sync();

      // warp 0 reconstructs this round's skipped strings into the temp scratch (the helpers
      // preserve the round's last string past the scratch area for the next round's prefixes)
      if (warp.meta_group_rank() == 0) {
        auto const num_to_decode = min(static_cast<uint32_t>(warp_size), start_val - skip_pos);
        if (use_char_ll) {
          calculate_string_values_cp(temp_buf, skip_pos, num_to_decode, warp.thread_rank());
        } else {
          calculate_string_values(temp_buf, skip_pos, num_to_decode, warp.thread_rank());
        }
      }
      skip_pos += warp_size;
      block.sync();
    }
  }
};

// Decode page data that is DELTA_BINARY_PACKED encoded. This encoding is
// only used for int32 and int64 physical types (and appears to only be used
// with V2 page headers; see https://www.mail-archive.com/dev@parquet.apache.org/msg11826.html).
// this kernel only needs 96 threads (3 warps)(for now).
template <typename level_t>
CUDF_KERNEL void __launch_bounds__(decode_delta_binary_block_size)
  decode_delta_binary_kernel(PageInfo* pages,
                             device_span<ColumnChunkDesc const> chunks,
                             size_t min_row,
                             size_t num_rows,
                             cudf::device_span<bool const> page_mask,
                             bool has_flat_nz_map,
                             kernel_error::pointer error_code)
{
  __shared__ __align__(16) delta_binary_decoder db_state;
  __shared__ __align__(16) full_page_decode_state state_g;
  __shared__ __align__(16) page_state_buffers_s<delta_nz_buf_size, 1, 1> state_buffers;

  auto* const s      = &state_g;
  auto* const sb     = &state_buffers;
  int const page_idx = cg::this_grid().block_rank();
  auto const block   = cg::this_thread_block();
  auto const warp    = cg::tiled_partition<cudf::detail::warp_size>(block);
  auto* const db     = &db_state;

  // Exit early if the page is pruned
  if (page_mask.size() > 0 and not page_mask[page_idx]) { return; }
  // A page carrying an nz map is decoded by `decode_delta_binary_kernel_with_nz_map` instead.
  // Gated on the same flag that launches that kernel, so the two routing decisions are one bit.
  if (has_flat_nz_map and pages[page_idx].has_nz_map(nz_map_kind::DELTA_FLAT)) { return; }

  [[maybe_unused]] null_count_back_copier _{s, static_cast<int>(block.thread_rank())};

  // Setup local page info
  if (!setup_local_page_info(s,
                             &pages[page_idx],
                             chunks,
                             min_row,
                             num_rows,
                             mask_filter{decode_kernel_mask::DELTA_BINARY},
                             page_processing_stage::DECODE)) {
    return;
  }

  // Must be evaluated after setup_local_page_info
  bool const has_repetition = s->setup.col.max_level[level_type::REPETITION] > 0;
  bool const process_nulls  = should_process_nulls(s);

  // Capture initial valid_map_offset before any processing that might modify it
  int const init_valid_map_offset =
    s->nesting.nesting_info[s->setup.col.max_nesting_depth - 1].valid_map_offset;

  // copying logic from gpuDecodePageData.
  PageNestingDecodeInfo const* nesting_info_base = s->nesting.nesting_info;

  // Get the level decode buffers for this page
  PageInfo* pp       = &pages[page_idx];
  level_t* const def = !process_nulls
                         ? nullptr
                         : reinterpret_cast<level_t*>(pp->lvl_decode_buf[level_type::DEFINITION]);
  auto* const rep    = reinterpret_cast<level_t*>(pp->lvl_decode_buf[level_type::REPETITION]);

  // skipped_leaf_values will always be 0 for flat hierarchies.
  uint32_t const skipped_leaf_values = s->setup.page.skipped_leaf_values;

  // initialize delta state
  if (block.thread_rank() == 0) { db->init_binary_block(s->stream.data_start, s->stream.data_end); }
  block.sync();

  if (db->error) {
    if (block.thread_rank() == 0) {
      set_error(static_cast<kernel_error::value_type>(decode_error::DELTA_PARAMS_UNSUPPORTED),
                error_code);
    }
    return;
  }

  bool const is_skip_resume = skipped_leaf_values > 0;

  // Number of values produced per main-loop iteration: up to two warp_size passes, so pages whose
  // mini-blocks hold at least two passes keep the schedule of the whole-mini-block decoder. When
  // resuming after skip_values() the producer emits a single pass per iteration: the skip leaves
  // up to warp_size not-yet-consumed values in the rolling buffer, and a larger batch could wrap
  // around and overwrite them before the consumer reads them.
  uint32_t const batch_size =
    is_skip_resume ? cudf::detail::warp_size
                   : min(db->values_per_mb, static_cast<uint32_t>(delta_max_batch_size));
  uint32_t const passes_per_batch = batch_size / cudf::detail::warp_size;

  // if skipped_leaf_values is non-zero, then we need to decode up to the first mini-block
  // that has a value we need.
  if (is_skip_resume) { db->skip_values(skipped_leaf_values, block, warp); }

  while (s->setup.error == 0 && (s->progress.input_value_count < s->setup.num_input_values ||
                                 s->progress.src_pos < s->progress.nz_count)) {
    uint32_t target_pos;
    uint32_t const src_pos = s->progress.src_pos;

    if (warp.meta_group_rank() < 2) {  // warp0..1
      target_pos = min(src_pos + 2 * batch_size, s->progress.nz_count + batch_size);
    } else {  // warp2
      target_pos = min(s->progress.nz_count, src_pos + batch_size);
    }
    // This needs to be here to prevent warp 2 modifying src_pos before all threads have read it
    block.sync();

    // warp0 will decode the rep/def levels, warp1 will unpack a mini-batch of deltas.
    // warp2 waits one cycle for warps 0/1 to produce a batch, and then stuffs values
    // into the proper location in the output.
    if (warp.meta_group_rank() == 0) {
      // warp 0
      // decode repetition and definition levels.
      // - update validity vectors
      // - updates offsets (for nested columns)
      // - produces non-NULL value indices in s->nz_idx for subsequent decoding
      gpuDecodeLevels<delta_nz_buf_size, level_t>(s, sb, target_pos, rep, def, warp);
    } else if (warp.meta_group_rank() == 1) {
      // warp 1
      for (uint32_t i = 0; i < passes_per_batch; i++) {
        // make lane 0's state updates from the previous pass visible to the whole warp; the
        // block-wide sync below covers the last pass of the iteration
        if (i > 0) { warp.sync(); }
        db->decode_next_pass(warp);
      }
    } else if (src_pos < target_pos) {
      // warp 2
      // nesting level that is storing actual leaf values
      int const leaf_level_index = s->setup.col.max_nesting_depth - 1;

      // process the mini-block using warps
      for (uint32_t sp = src_pos + warp.thread_rank(); sp < src_pos + batch_size;
           sp += warp.size()) {
        // the position in the output column/buffer
        int32_t dst_pos = sb->nz_idx[rolling_index<delta_nz_buf_size>(sp)];

        // handle skip_rows here. flat hierarchies can just skip up to first_row.
        if (!has_repetition) { dst_pos -= s->setup.first_row; }

        // place value for this thread
        if (dst_pos >= 0 && sp < target_pos) {
          void* const dst =
            nesting_info_base[leaf_level_index].data_out + dst_pos * s->output_cvt.dtype_len;
          auto const val = db->value_at(sp + skipped_leaf_values);
          switch (s->output_cvt.dtype_len) {
            case 1: *static_cast<int8_t*>(dst) = val; break;
            case 2: *static_cast<int16_t*>(dst) = val; break;
            case 4: *static_cast<int32_t*>(dst) = val; break;
            case 8: *static_cast<int64_t*>(dst) = val; break;
          }
        }
      }
      if (warp.thread_rank() == 0) { s->progress.src_pos = src_pos + batch_size; }
    }

    block.sync();
  }

  if (has_repetition) {
    // Zero-fill null positions after decoding valid values
    auto const& ni = s->nesting.nesting_info[s->setup.col.max_nesting_depth - 1];
    if (ni.valid_map != nullptr) {
      int const num_values = ni.valid_map_offset - init_valid_map_offset;
      zero_fill_null_positions_shared<decode_delta_binary_block_size>(
        s,
        s->output_cvt.dtype_len,
        init_valid_map_offset,
        num_values,
        static_cast<int>(block.thread_rank()));
    }
  }

  // `check_mini_block` can reject a later mini-block mid-decode. Report it like a bad header.
  if (block.thread_rank() == 0 and db->error) {
    set_error(static_cast<kernel_error::value_type>(decode_error::DELTA_PARAMS_UNSUPPORTED),
              error_code);
  }
  if (block.thread_rank() == 0 and s->setup.error != 0) { set_error(s->setup.error, error_code); }
}

// Null count for the rows a page contributes, for the nz map consumers: `num_rows` minus the map's
// valid values at or after `first_row`. The map also holds the valid values before `first_row`; it
// is sorted, so there are `first_row`'s lower bound of them. Only the first page of a read has
// `first_row > 0`, so the search is skipped otherwise.
[[nodiscard]] __device__ int nz_map_null_count(uint32_t const* nz_idx,
                                               int nz_count,
                                               int first_row,
                                               int num_rows)
{
  auto const prefix_valid_count =
    first_row > 0
      ? static_cast<int>(
          cuda::std::lower_bound(nz_idx, nz_idx + nz_count, static_cast<uint32_t>(first_row)) -
          nz_idx)
      : 0;
  return num_rows - (nz_count - prefix_valid_count);
}

/**
 * @brief Warp-wide DELTA_BINARY_PACKED decoder used by `decode_delta_binary_kernel_with_nz_map`.
 *
 * One warp decodes one page in 32-value passes. Lane `i` decodes value `i` of every pass, so the
 * stores of a pass are contiguous. Blocks of four 32- or 64-value mini-blocks take a fast path:
 * each lane issues all of its payload loads for the block before the warp scans. Every other block
 * is decoded one pass at a time with the checks of `delta_binary_decoder`. While a block decodes,
 * the warp loads the next one into L1.
 */
namespace nz_lean_delta {

using warp_tile = cg::thread_block_tile<cudf::detail::warp_size>;

constexpr uint32_t warp_lanes = cudf::detail::warp_size;
constexpr uint32_t byte_bits  = 8;
// Bytes of packed data in one 32-value pass per bit of width
constexpr uint32_t pass_bytes_per_bit = warp_lanes / byte_bits;
// Mini-blocks per block on the fast path
constexpr uint32_t fast_mini_blocks = 4;
// L1 allocates 32-byte sectors
constexpr uint32_t sector_bytes = 32;
// Null gaps of at most this many rows are zero-filled by the lane that owns the value after them;
// longer ones are filled by the whole warp
constexpr int32_t short_gap_rows = 8;

/**
 * @brief Gathers the seven-bit groups of the four ULEB128 bytes in `x` into 28 bits.
 */
__device__ __forceinline__ uint32_t gather_varint_bytes(uint32_t x)
{
  return (x & 0x7fu) | ((x >> 1) & 0x3f80u) | ((x >> 2) & 0x1f'c000u) | ((x >> 3) & 0xfe0'0000u);
}

/**
 * @brief Returns the low `n` (at most 4) bytes of `x`.
 */
__device__ __forceinline__ uint32_t low_bytes(uint32_t x, uint32_t n)
{
  return x & __funnelshift_lc(~0u, 0u, byte_bits * n);
}

/**
 * @brief Minimum delta and bit widths of a block of four mini-blocks.
 */
struct block_header {
  uint64_t min_delta;
  uint32_t widths;  ///< Bit width of mini-block `m` in byte `m`
  uint32_t bytes;   ///< Length of the header
};

/**
 * @brief Parses the header at `p` of a block of four mini-blocks, a minimum delta of at most eight
 * bytes followed by the bit widths, from the 16 bytes at the aligned word at or below `p`.
 *
 * Returns false for a longer minimum delta, or when those 16 bytes reach past `end`.
 */
__device__ __forceinline__ bool read_block_header(uint8_t const* p,
                                                  uint8_t const* end,
                                                  block_header& h)
{
  auto const at         = reinterpret_cast<uintptr_t>(p);
  auto const* const src = reinterpret_cast<uint32_t const*>(at & ~uintptr_t{3});
  if (reinterpret_cast<uintptr_t>(src + 4) > reinterpret_cast<uintptr_t>(end)) { return false; }
  auto const shift  = static_cast<uint32_t>(at % 4) * byte_bits;
  uint32_t const u1 = __ldg(src + 1);
  uint32_t const u2 = __ldg(src + 2);
  // Header bytes 0-3, 4-7 and 8-11
  uint32_t const b0 = __funnelshift_r(__ldg(src), u1, shift);
  uint32_t const b1 = __funnelshift_r(u1, u2, shift);
  uint32_t const b2 = __funnelshift_r(u2, __ldg(src + 3), shift);
  // The varint ends at the first byte without the continuation bit.
  constexpr uint32_t continuation = 0x8080'8080u;
  uint32_t const stop0            = ~b0 & continuation;
  uint32_t const stop1            = ~b1 & continuation;
  if (stop0 == 0 and stop1 == 0) { return false; }
  uint32_t const len = stop0 != 0 ? __ffs(stop0) / byte_bits : 4 + __ffs(stop1) / byte_bits;
  uint64_t varint    = gather_varint_bytes(low_bytes(b0, len));
  if (len > 4) { varint |= uint64_t{gather_varint_bytes(low_bytes(b1, len - 4))} << 28; }
  h.min_delta = static_cast<uint64_t>(zigzag_decode(varint));
  // The bit widths follow the varint.
  h.widths = len <= 4 ? __funnelshift_rc(b0, b1, byte_bits * len)
                      : __funnelshift_rc(b1, b2, byte_bits * (len - 4));
  h.bytes  = len + fast_mini_blocks;
  return true;
}

/**
 * @brief Loads page data into L1 ahead of its decode, one word per 32-byte sector and 32 sectors
 * at a time, so that the payload loads hit L1.
 *
 * ptxas removes loads whose values reach no side effect, so each lane stores the word of one burst
 * to shared memory when it issues the next, long after the word has arrived.
 */
struct l1_toucher {
  volatile uint32_t* sink;  ///< This lane's word of shared memory
  uintptr_t end;            ///< End of the page data
  uintptr_t touched;        ///< Page data below this sector boundary has been touched
  uint32_t value = 0;       ///< This lane's word of the last burst

  /**
   * @brief Touches the 32 sectors from `from`, or from the first sector not yet touched, unless the
   * `bytes` bytes from `from` have been touched. Pages are below 2 GiB.
   */
  __device__ __forceinline__ void ahead(uintptr_t from, int32_t bytes, uint32_t lane)
  {
    if (static_cast<int32_t>(touched - from) >= bytes) { return; }
    *sink             = value;
    touched           = cuda::std::max(touched, from & ~uintptr_t{sector_bytes - 1});
    auto const sector = touched + lane * sector_bytes;
    if (sector < end) { value = __ldg(reinterpret_cast<uint32_t const*>(sector)); }
    touched += warp_lanes * sector_bytes;
  }
};

/**
 * @brief Warp-wide inclusive sum.
 */
template <typename T>
__device__ __forceinline__ T inclusive_sum(T x)
{
  // The shuffle-based warp scan uses no temporary storage.
  typename cub::WarpScan<T>::TempStorage unused;
  cub::WarpScan<T>(unused).InclusiveSum(x, x);
  return x;
}

/**
 * @brief Returns the `w`-bit (<= 64) value `lane` of the pass packed at `q`.
 *
 * Loads only the aligned 4-byte words holding bits of the value.
 */
__device__ __forceinline__ uint64_t unpack64(uint8_t const* q, uint32_t w, uint32_t lane)
{
  auto const addr    = reinterpret_cast<uintptr_t>(q);
  uint32_t const bit = static_cast<uint32_t>(addr % 4) * byte_bits + lane * w;
  auto const* const words =
    reinterpret_cast<uint32_t const*>(addr & ~uintptr_t{3}) + bit / 32;
  uint32_t const shift = bit % 32;
  uint32_t const a     = __ldg(words);
  uint32_t const b     = shift + w > 32 ? __ldg(words + 1) : 0u;
  uint32_t const c     = shift + w > 64 ? __ldg(words + 2) : 0u;
  uint64_t const mask  = w < 64 ? (uint64_t{1} << w) - 1 : ~uint64_t{0};
  return ((static_cast<uint64_t>(__funnelshift_r(b, c, shift)) << 32) |
          __funnelshift_r(a, b, shift)) &
         mask;
}

/**
 * @brief `scan_passes` for 64-bit passes of 28 to 30 bits.
 *
 * Each delta is low + 2^27 * high with high < 8. The high parts of four passes share one scan of
 * 8-bit fields (32 * 7 < 256). The low parts sum below 2^32, to the 32-bit sum of the deltas less
 * 2^27 times the sum of the high parts. Each pass continues from the previous pass's last value.
 */
template <typename acc_t, uint32_t Passes, typename Place>
__device__ __forceinline__ void scan_split(uint32_t const (&x)[Passes],
                                           acc_t lane_min_delta,
                                           acc_t& carry,
                                           Place&& place)
{
  constexpr uint32_t low_bits = 27;
  constexpr uint32_t group    = 4;
  uint32_t high_sums[(Passes + group - 1) / group];
#pragma unroll
  for (uint32_t g = 0; g < Passes; g += group) {
    uint32_t highs = 0;
#pragma unroll
    for (uint32_t j = 0; j < group and g + j < Passes; ++j) {
      highs |= (x[g + j] >> low_bits) << (byte_bits * j);
    }
    high_sums[g / group] = inclusive_sum(highs);
  }
#pragma unroll
  for (uint32_t k = 0; k < Passes; ++k) {
    uint32_t const high = (high_sums[k / group] >> (byte_bits * (k % group))) & 0xffu;
    uint32_t const low  = inclusive_sum(x[k]) - (high << low_bits);
    acc_t const value   = carry + lane_min_delta + static_cast<acc_t>(low) +
                        (static_cast<acc_t>(high) << low_bits);
    place(k, value);
    carry = __shfl_sync(0xffff'ffffu, value, warp_lanes - 1);
  }
}

/**
 * @brief Reconstructs consecutive passes from their normalized deltas `x`, each at most
 * `max_width` bits wide (30 for 64-bit outputs), advancing `carry` past them; `place(k, value)`
 * receives pass `k`.
 *
 * The 32 deltas of a pass of width w sum below 2^(w + 5), so a 32-bit scan per pass suffices up to
 * 27 bits, and at any width for 32-bit outputs.
 */
template <typename acc_t, uint32_t Passes, typename Place>
__device__ __forceinline__ void scan_passes(uint32_t const (&x)[Passes],
                                            uint32_t max_width,
                                            acc_t lane_min_delta,
                                            acc_t pass_min_delta,
                                            acc_t& carry,
                                            Place&& place)
{
  constexpr uint32_t sum_bits = 5;  // log2(warp_lanes)
  if (sizeof(acc_t) == sizeof(uint32_t) or max_width + sum_bits <= 32) {
#pragma unroll
    for (uint32_t k = 0; k < Passes; ++k) {
      uint32_t const sum   = inclusive_sum(x[k]);
      uint32_t const total = __shfl_sync(0xffff'ffffu, sum, warp_lanes - 1);
      place(k, carry + lane_min_delta + static_cast<acc_t>(sum));
      carry += static_cast<acc_t>(total) + pass_min_delta;
    }
  } else {
    scan_split(x, lane_min_delta, carry, place);
  }
}

/**
 * @brief Decodes a block of four mini-blocks of `PassesPerMb` 32-value passes each, packed from
 * `q` with the bit widths `widths` (one byte each, at most `max_width`), and advances `carry` past
 * it; `place(k, value)` receives pass `k`.
 *
 * The passes of a mini-block start whole words apart at the same bit offset, so each lane issues
 * every payload load of the block before it unpacks.
 */
template <uint32_t PassesPerMb, typename acc_t, typename Place>
__device__ __forceinline__ void decode_block(uint8_t const* q,
                                             uint32_t widths,
                                             uint32_t max_width,
                                             uint32_t lane,
                                             acc_t lane_min_delta,
                                             acc_t pass_min_delta,
                                             acc_t& carry,
                                             Place&& place)
{
  constexpr uint32_t passes = fast_mini_blocks * PassesPerMb;
  auto const addr           = reinterpret_cast<uintptr_t>(q);
  auto const* const base    = reinterpret_cast<uint32_t const*>(addr & ~uintptr_t{3});
  // Bit offset from `base` of the current mini-block
  uint32_t bit = static_cast<uint32_t>(addr % 4) * byte_bits;
  uint32_t lo[passes];
  uint32_t hi[passes];
  uint32_t shift[fast_mini_blocks];
  uint32_t mask[fast_mini_blocks];
#pragma unroll
  for (uint32_t m = 0; m < fast_mini_blocks; ++m) {
    uint32_t const w      = (widths >> (byte_bits * m)) & 0xffu;
    uint32_t const at     = bit + lane * w;
    auto const* const ptr = base + at / 32;
    shift[m]              = at % 32;
    mask[m]               = __funnelshift_lc(~0u, 0u, w);  // the low w bits
    bool const spans      = shift[m] + w > 32;
#pragma unroll
    for (uint32_t j = 0; j < PassesPerMb; ++j) {
      lo[m * PassesPerMb + j] = w != 0 ? __ldg(ptr + j * w) : 0u;
      hi[m * PassesPerMb + j] = spans ? __ldg(ptr + j * w + 1) : 0u;
    }
    bit += PassesPerMb * warp_lanes * w;
  }
  uint32_t x[passes];
#pragma unroll
  for (uint32_t k = 0; k < passes; ++k) {
    x[k] = __funnelshift_r(lo[k], hi[k], shift[k / PassesPerMb]) & mask[k / PassesPerMb];
  }
  scan_passes(x, max_width, lane_min_delta, pass_min_delta, carry, place);
}

/**
 * @brief Stores the low `Width` bytes of `value` at `dst`; a `Width` of 0 takes the width from
 * `dtype_len` at run time.
 */
template <uint32_t Width>
__device__ __forceinline__ void store_value(uint8_t* dst, uint32_t dtype_len, uint64_t value)
{
  switch (Width != 0 ? Width : dtype_len) {
    case 1: *reinterpret_cast<int8_t*>(dst) = static_cast<int8_t>(value); break;
    case 2: *reinterpret_cast<int16_t*>(dst) = static_cast<int16_t>(value); break;
    case 4: *reinterpret_cast<int32_t*>(dst) = static_cast<int32_t>(value); break;
    case 8: *reinterpret_cast<int64_t*>(dst) = static_cast<int64_t>(value); break;
    default: break;
  }
}

/**
 * @brief Places the ordinals `decode_page` decodes in the output column.
 *
 * With `Mapped`, an ordinal's row comes from the nz map's rank map and the null rows between
 * values are zero-filled; otherwise each ordinal is its own row. The first row of the null gap
 * before an ordinal follows the previous ordinal's row, which the lane below (or, for lane 0, the
 * previous pass) holds.
 *
 * Every lane of the warp calls each member together, so they may use warp collectives.
 *
 * @tparam Width Output width in bytes, or 0 to switch on `dtype_len` at run time
 */
template <uint32_t Width, bool Mapped>
struct rank_map_output {
  warp_tile warp;
  uint8_t* data_out;       ///< Output of row `first_row`
  uint32_t const* nz_idx;  ///< Rank map; read only when `Mapped`
  uint32_t dtype_len;
  int32_t first_row;   ///< First row the page outputs
  int32_t row_end;     ///< One past the last row the page outputs
  int32_t last_row{};  ///< Row of the ordinal before the pass being placed

  [[nodiscard]] __device__ __forceinline__ int32_t row_of(uint32_t ordinal) const
  {
    if constexpr (Mapped) {
      return static_cast<int32_t>(nz_idx[ordinal]);
    } else {
      return static_cast<int32_t>(ordinal);
    }
  }

  /**
   * @brief Row of `ordinal`, or 0 past `value_limit`.
   */
  [[nodiscard]] __device__ __forceinline__ int32_t load_row(
    uint32_t ordinal, [[maybe_unused]] uint32_t value_limit) const
  {
    if constexpr (Mapped) {
      return ordinal < value_limit ? row_of(ordinal) : 0;
    } else {
      return static_cast<int32_t>(ordinal);
    }
  }

  [[nodiscard]] __device__ __forceinline__ uint32_t width() const
  {
    return Width != 0 ? Width : dtype_len;
  }

  [[nodiscard]] __device__ __forceinline__ uint8_t* address(int32_t row) const
  {
    return data_out + static_cast<int64_t>(row - first_row) * width();
  }

  /**
   * @brief Stores this lane's value of pass `k` of a block whose first pass it stores at `out`.
   */
  __device__ __forceinline__ void store_pass(uint8_t* out, uint32_t k, uint64_t value) const
  {
    auto* const dst = out + k * warp_lanes * width();
    // Streaming stores keep the output, written once, from evicting page data from L2.
    if constexpr (Width == 8) {
      __stcs(reinterpret_cast<long long*>(dst), static_cast<long long>(value));
    } else if constexpr (Width == 4) {
      __stcs(reinterpret_cast<int*>(dst), static_cast<int>(value));
    } else {
      store_value<Width>(dst, dtype_len, value);
    }
  }

  __device__ __forceinline__ void store(int32_t row, uint64_t value) const
  {
    store_value<Width>(address(row), dtype_len, value);
  }

  /**
   * @brief When `Mapped`, zero-fills the null rows from `gap_lo` up to `row`, the row of an active
   * lane's ordinal.
   *
   * Short gaps are filled by the lane that owns the ordinal, long ones by the whole warp.
   */
  __device__ __forceinline__ void fill_gap(bool active, int32_t row, int32_t gap_lo) const
  {
    if constexpr (Mapped) {
      // The gap's rows that this page outputs
      int32_t lo = active ? cuda::std::max(gap_lo, first_row) : 0;
      int32_t hi = active ? cuda::std::min(row, row_end) : 0;
      if (hi - lo <= short_gap_rows) {
        for (auto r = lo; r < hi; ++r) {
          store(r, 0);
        }
        lo = hi;
      }
      auto const lane = static_cast<int32_t>(warp.thread_rank());
      for (uint32_t pending = warp.ballot(hi > lo); pending != 0; pending &= pending - 1) {
        auto const owner     = static_cast<uint32_t>(cuda::std::countr_zero(pending));
        auto const gap_start = warp.shfl(lo, owner);
        auto const gap_end   = warp.shfl(hi, owner);
        for (auto r = gap_start + lane; r < gap_end; r += warp_lanes) {
          store(r, 0);
        }
      }
    }
  }

  /**
   * @brief When `Mapped`, zero-fills the null rows before the pass whose lane `i` holds ordinal
   * `pass_start + i`, at row `row`.
   */
  __device__ __forceinline__ void fill_pass_gaps(uint32_t pass_start,
                                                 int32_t row,
                                                 uint32_t value_limit)
  {
    if constexpr (Mapped) {
      uint32_t const lane        = warp.thread_rank();
      auto const from_lane_below = warp.shfl_up(row, 1);
      int32_t const previous     = lane == 0 ? last_row : from_lane_below;
      last_row                   = warp.shfl(row, warp_lanes - 1);
      fill_gap(pass_start + lane < value_limit, row, previous + 1);
    }
  }

  __device__ __forceinline__ void place_first(uint64_t value, uint32_t value_limit)
  {
    last_row          = value_limit > 0 ? row_of(0) : 0;
    bool const active = warp.thread_rank() == 0 && value_limit > 0;
    if (active && last_row >= first_row) { store(last_row, value); }
    fill_gap(active, last_row, 0);
  }

  /**
   * @brief Places the pass whose lane `i` holds ordinal `pass_start + i`, at row `row`, and
   * zero-fills the null rows before it.
   */
  __device__ __forceinline__ void place(uint64_t value,
                                        uint32_t pass_start,
                                        int32_t row,
                                        uint32_t value_limit)
  {
    if (pass_start + warp.thread_rank() < value_limit && row >= first_row) { store(row, value); }
    fill_pass_gaps(pass_start, row, value_limit);
  }

  /**
   * @brief When `Mapped`, zero-fills the null rows after the page's last value.
   *
   * @param nz_count Number of valid values in the page, all of them placed
   */
  __device__ __forceinline__ void fill_tail(uint32_t nz_count) const
  {
    if constexpr (Mapped) {
      auto const start =
        nz_count > 0 ? cuda::std::max(row_of(nz_count - 1) + 1, first_row) : first_row;
      for (auto row = start + static_cast<int32_t>(warp.thread_rank()); row < row_end;
           row += warp_lanes) {
        store(row, 0);
      }
    }
  }
};

/**
 * @brief Decodes whole blocks of four mini-blocks of `PassesPerMb` passes each, starting at `p`,
 * until the page's last block or a block whose header `read_block_header` rejects, whose bit widths
 * exceed `max_fast_width` or whose packed values run past `end`.
 */
template <uint32_t PassesPerMb, uint32_t Width, bool Mapped, typename acc_t>
__device__ __forceinline__ void decode_whole_blocks(uint8_t const*& p,
                                                    uint8_t const* end,
                                                    uint32_t& position,
                                                    uint32_t value_limit,
                                                    acc_t& carry,
                                                    l1_toucher& touch,
                                                    rank_map_output<Width, Mapped>& output,
                                                    uint32_t lane)
{
  // 32-bit unpacking, and for 64-bit outputs the limit of `scan_split`
  constexpr uint32_t max_fast_width   = sizeof(acc_t) == sizeof(uint32_t) ? 32 : 30;
  constexpr uint32_t passes           = fast_mini_blocks * PassesPerMb;
  constexpr uint32_t block_values     = passes * warp_lanes;
  constexpr uint32_t mb_bytes_per_bit = PassesPerMb * pass_bytes_per_bit;
  while (position + block_values <= value_limit) {
    block_header h;
    if (not read_block_header(p, end, h)) { return; }
    uint32_t max_width = 0;
#pragma unroll
    for (uint32_t m = 0; m < fast_mini_blocks; ++m) {
      max_width = cuda::std::max(max_width, (h.widths >> (byte_bits * m)) & 0xffu);
    }
    auto const* const q    = p + h.bytes;
    auto const* const next = q + mb_bytes_per_bit * __dp4a(h.widths, 0x0101'0101u, 0u);
    if (max_width > max_fast_width or next > end) { return; }
    // Load the next block, assumed to be about as long as this one, into L1.
    touch.ahead(reinterpret_cast<uintptr_t>(next), static_cast<int32_t>(next - p), lane);

    auto const min_delta       = static_cast<acc_t>(h.min_delta);
    acc_t const lane_min_delta = static_cast<acc_t>(lane + 1) * min_delta;
    acc_t const pass_min_delta = static_cast<acc_t>(warp_lanes) * min_delta;
    if constexpr (Mapped) {
      // Store the values at their rows, then zero-fill the null rows between them.
      int32_t rows[passes];
#pragma unroll
      for (uint32_t k = 0; k < passes; ++k) {
        rows[k] = output.row_of(position + k * warp_lanes + lane);
      }
      decode_block<PassesPerMb>(
        q, h.widths, max_width, lane, lane_min_delta, pass_min_delta, carry, [&](uint32_t k, acc_t v) {
          if (rows[k] >= output.first_row) { output.store(rows[k], static_cast<uint64_t>(v)); }
        });
#pragma unroll 1
      for (uint32_t k = 0; k < passes; ++k) {
        uint32_t const pass_start = position + k * warp_lanes;
        output.fill_pass_gaps(pass_start, output.row_of(pass_start + lane), value_limit);
      }
    } else {
      uint8_t* const out = output.address(static_cast<int32_t>(position + lane));
      decode_block<PassesPerMb>(
        q, h.widths, max_width, lane, lane_min_delta, pass_min_delta, carry, [&](uint32_t k, acc_t v) {
          output.store_pass(out, k, static_cast<uint64_t>(v));
        });
    }
    position += block_values;
    p = next;
  }
}

/**
 * @brief Decodes the values of one DELTA_BINARY_PACKED page.
 *
 * Called by every lane of one warp. `value_limit` below is the header's value count capped at
 * `nz_count`; ordinal 0 is the page's first value, and the remaining ordinals arrive in 32-value
 * passes starting at ordinal 1. `output` places them in the output column.
 *
 * @tparam Width Output width in bytes, or 0 to switch on `dtype_len` at run time
 * @tparam Mapped Whether rows come from the rank map, with null rows zero-filled
 *
 * @param warp The decoding warp
 * @param data Start of the DELTA_BINARY_PACKED stream
 * @param end End of the page data
 * @param nz_count Number of values to decode
 * @param touch_sink One word of shared memory per lane for `l1_toucher`
 * @param output Places the decoded values
 * @return 0, `DELTA_PARAMS_UNSUPPORTED` if the page header or a mini-block bit width is invalid,
 * or `DATA_STREAM_OVERRUN` if the page holds fewer than `nz_count` values
 */
template <uint32_t Width, bool Mapped>
__device__ kernel_error::value_type decode_page(warp_tile const& warp,
                                                uint8_t const* data,
                                                uint8_t const* end,
                                                uint32_t nz_count,
                                                volatile uint32_t* touch_sink,
                                                rank_map_output<Width, Mapped>& output)
{
  // 32-bit outputs need only the low 32 bits of every sum.
  using acc_t = cuda::std::conditional_t<Width == 4, uint32_t, uint64_t>;

  uint32_t const lane = warp.thread_rank();

  auto const* p                 = data;
  auto const block_size         = get_uleb128(p, end);
  auto const mini_block_count   = get_uleb128(p, end);
  auto const value_count        = get_uleb128(p, end);
  zigzag128_t const first_value = get_zz128(p, end);
  if (not is_valid_delta_header(block_size, mini_block_count, value_count)) {
    return static_cast<kernel_error::value_type>(decode_error::DELTA_PARAMS_UNSUPPORTED);
  }
  // Both counts fit in 32 bits once the header is valid.
  auto const mb_count      = static_cast<uint32_t>(mini_block_count);
  auto const passes_per_mb = static_cast<uint32_t>(block_size) / mb_count / warp_lanes;
  // Bytes of packed data in a mini-block per bit of width
  uint32_t const mb_bytes_per_bit = passes_per_mb * pass_bytes_per_bit;
  bool const fast_layout          = mb_count == fast_mini_blocks and passes_per_mb <= 2;

  uint32_t const value_limit = cuda::std::min(nz_count, static_cast<uint32_t>(value_count));
  output.place_first(static_cast<uint64_t>(first_value), value_limit);
  uint32_t position = cuda::std::min(value_limit, uint32_t{1});
  auto carry        = static_cast<acc_t>(static_cast<uint64_t>(first_value));

  l1_toucher touch{touch_sink + lane,
                   reinterpret_cast<uintptr_t>(end),
                   reinterpret_cast<uintptr_t>(p) & ~uintptr_t{sector_bytes - 1}};
  while (position < value_limit) {
    if (fast_layout and (Mapped or static_cast<int32_t>(position) >= output.first_row)) {
      if (passes_per_mb == 2) {
        decode_whole_blocks<2>(p, end, position, value_limit, carry, touch, output, lane);
      } else {
        decode_whole_blocks<1>(p, end, position, value_limit, carry, touch, output, lane);
      }
      if (position >= value_limit) { break; }
    }
    // The page's last block, or one the fast path does not take, one pass at a time. Like
    // `delta_binary_decoder::check_mini_block`, each mini-block holding values must be at most 64
    // bits wide and end within the page.
    auto const* cursor   = p;
    auto const min_delta = static_cast<acc_t>(static_cast<uint64_t>(get_zz128(cursor, end)));
    auto const* const widths   = cursor;
    auto const* mb_data        = cursor + mb_count;
    acc_t const lane_min_delta = static_cast<acc_t>(lane + 1) * min_delta;
    for (uint32_t m = 0; m < mb_count and position < value_limit; ++m) {
      uint32_t const w = widths + m < end ? widths[m] : 0u;
      if (w > 64 or reinterpret_cast<uintptr_t>(mb_data) + static_cast<size_t>(w) * mb_bytes_per_bit >
                      reinterpret_cast<uintptr_t>(end)) {
        return static_cast<kernel_error::value_type>(decode_error::DELTA_PARAMS_UNSUPPORTED);
      }
      for (uint32_t j = 0; j < passes_per_mb and position < value_limit; ++j) {
        int32_t const row    = output.load_row(position + lane, value_limit);
        uint64_t const delta = w != 0 ? unpack64(mb_data + j * w * pass_bytes_per_bit, w, lane) : 0;
        acc_t const value =
          carry + lane_min_delta +
          static_cast<acc_t>(inclusive_sum(static_cast<unsigned long long>(delta)));
        output.place(static_cast<uint64_t>(value), position, row, value_limit);
        carry    = __shfl_sync(0xffff'ffffu, value, warp_lanes - 1);
        position = cuda::std::min(position + warp_lanes, value_limit);
      }
      mb_data += static_cast<size_t>(w) * mb_bytes_per_bit;
    }
    p = mb_data;
  }
  if (position < nz_count) {
    return static_cast<kernel_error::value_type>(decode_error::DATA_STREAM_OVERRUN);
  }
  return 0;
}

}  // namespace nz_lean_delta

/**
 * @brief Decodes a mapped page through its rank map.
 *
 * @return 0 or the decode error
 */
__device__ __forceinline__ kernel_error::value_type decode_mapped_page(
  nz_lean_delta::warp_tile const& warp,
  PageInfo& page,
  device_span<ColumnChunkDesc const> chunks,
  size_t min_row,
  size_t num_rows)
{
  __shared__ __align__(16) full_page_decode_state state_g;
  __shared__ volatile uint32_t touch_sink[nz_lean_delta::warp_lanes];
  auto* const s = &state_g;

  [[maybe_unused]] null_count_back_copier _{s, static_cast<int32_t>(warp.thread_rank())};
  if (!setup_local_page_info(s,
                             &page,
                             chunks,
                             min_row,
                             num_rows,
                             mask_filter{decode_kernel_mask::DELTA_BINARY},
                             page_processing_stage::DECODE)) {
    return 0;
  }

  bool const process_nulls = should_process_nulls(s);
  auto const* const nz_idx = page.nz_map->nz_idx;
  auto const nz_count      = page.nz_map->nz_count;

  auto& ni = s->nesting.nesting_info[s->setup.col.max_nesting_depth - 1];
  cg::invoke_one(warp, [&] {
    ni.null_count = process_nulls
                      ? nz_map_null_count(nz_idx, nz_count, s->setup.first_row, s->setup.num_rows)
                      : 0;
  });
  warp.sync();

  if (s->setup.error != 0) { return static_cast<kernel_error::value_type>(s->setup.error); }

  auto const dtype_len = static_cast<uint32_t>(s->output_cvt.dtype_len);
  auto const first_row = s->setup.first_row;
  // Pages with nulls zero the null slots as the values are placed. Writing every row of the range
  // turns the partial-sector stores of a sparse rank map into full-sector ones. Pages without nulls
  // place each value at its own row. Resolve the common output widths at compile time.
  auto decode = [&]<uint32_t Width, bool Mapped>() {
    nz_lean_delta::rank_map_output<Width, Mapped> output{
      warp, ni.data_out, nz_idx, dtype_len, first_row, first_row + s->setup.num_rows};
    auto const error = nz_lean_delta::decode_page(warp,
                                                  s->stream.data_start,
                                                  s->stream.data_end,
                                                  static_cast<uint32_t>(nz_count),
                                                  touch_sink,
                                                  output);
    if (error == 0) { output.fill_tail(static_cast<uint32_t>(nz_count)); }
    return error;
  };
  if (process_nulls) {
    switch (dtype_len) {
      case 8: return decode.template operator()<8, true>();
      case 4: return decode.template operator()<4, true>();
      default: return decode.template operator()<0, true>();
    }
  }
  switch (dtype_len) {
    case 8: return decode.template operator()<8, false>();
    case 4: return decode.template operator()<4, false>();
    default: return decode.template operator()<0, false>();
  }
}

// Decodes flat DELTA_BINARY_PACKED pages, like `decode_delta_binary_kernel`, but places values
// using the nz map's rank map instead of decoding definition levels itself. One warp decodes each
// page. The launch bounds cap registers so that 32 page warps stay resident per SM.
CUDF_KERNEL void __launch_bounds__(decode_delta_binary_with_nz_map_block_size,
                                    decode_delta_binary_with_nz_map_min_blocks)
  decode_delta_binary_kernel_with_nz_map(PageInfo* pages,
                                         device_span<ColumnChunkDesc const> chunks,
                                         size_t min_row,
                                         size_t num_rows,
                                         cudf::device_span<bool const> page_mask,
                                         kernel_error::pointer error_code)
{
  auto const warp     = cg::tiled_partition<cudf::detail::warp_size>(cg::this_thread_block());
  auto const page_idx = cg::this_grid().block_rank();

  if (page_mask.size() > 0 and not page_mask[page_idx]) { return; }
  auto& page = pages[page_idx];
  // Pages with a map are decoded here; the level-decoding kernel takes the rest.
  if (not page.has_nz_map(nz_map_kind::DELTA_FLAT)) { return; }
  auto const error = decode_mapped_page(warp, page, chunks, min_row, num_rows);
  if (error != 0) {
    cg::invoke_one(warp, [&] { set_error(error, error_code); });
  }
}

// Decode page data that is DELTA_BYTE_ARRAY packed. This encoding consists of a DELTA_BINARY_PACKED
// array of prefix lengths, followed by a DELTA_BINARY_PACKED array of suffix lengths, followed by
// the suffixes (technically the suffixes are DELTA_LENGTH_BYTE_ARRAY encoded). The latter two can
// be used to create an offsets array for the suffix data, but then this needs to be combined with
// the prefix lengths to do the final decode for each value. Because the lengths of the prefixes and
// suffixes are not encoded in the header, we're going to have to first do a quick pass through them
// to find the start/end of each structure.
template <typename level_t>
CUDF_KERNEL void __launch_bounds__(decode_block_size)
  decode_delta_byte_array_kernel(PageInfo* pages,
                                 device_span<ColumnChunkDesc const> chunks,
                                 size_t min_row,
                                 size_t num_rows,
                                 cudf::device_span<bool const> page_mask,
                                 cudf::device_span<size_t> initial_str_offsets,
                                 kernel_error::pointer error_code)
{
  __shared__ __align__(16) delta_byte_array_decoder db_state;
  __shared__ __align__(16) full_page_decode_state state_g;
  __shared__ __align__(16) page_state_buffers_s<delta_nz_buf_size, 1, 1> state_buffers;

  auto* const s         = &state_g;
  auto* const sb        = &state_buffers;
  int const page_idx    = cg::this_grid().block_rank();
  auto const block      = cg::this_thread_block();
  auto const warp       = cg::tiled_partition<cudf::detail::warp_size>(block);
  auto* const prefix_db = &db_state.prefixes;
  auto* const suffix_db = &db_state.suffixes;
  auto* const dba       = &db_state;
  if (page_mask.size() > 0 and not page_mask[page_idx]) { return; }
  [[maybe_unused]] null_count_back_copier _{s, static_cast<int>(block.thread_rank())};

  if (!setup_local_page_info(s,
                             &pages[page_idx],
                             chunks,
                             min_row,
                             num_rows,
                             mask_filter{decode_kernel_mask::DELTA_BYTE_ARRAY},
                             page_processing_stage::DECODE)) {
    return;
  }

  if (s->setup.col.logical_type.has_value() &&
      s->setup.col.logical_type->type == LogicalType::DECIMAL) {
    // we cannot read decimal encoded with DELTA_BYTE_ARRAY yet
    if (block.thread_rank() == 0) {
      set_error(static_cast<kernel_error::value_type>(decode_error::INVALID_DATA_TYPE), error_code);
    }
    return;
  }

  bool const has_repetition = s->setup.col.max_level[level_type::REPETITION] > 0;
  bool const process_nulls  = should_process_nulls(s);

  // Capture initial valid_map_offset before any processing that might modify it
  int const init_valid_map_offset =
    s->nesting.nesting_info[s->setup.col.max_nesting_depth - 1].valid_map_offset;

  // choose a character parallel string copy when the average string is longer than a warp
  auto const use_char_ll =
    s->setup.page.num_valids > 0 &&
    (s->setup.page.str_bytes / s->setup.page.num_valids) > cudf::detail::warp_size;

  // copying logic from decode_page_data.
  PageNestingDecodeInfo const* nesting_info_base = s->nesting.nesting_info;

  // Get the level decode buffers for this page
  PageInfo* pp       = &pages[page_idx];
  level_t* const def = !process_nulls
                         ? nullptr
                         : reinterpret_cast<level_t*>(pp->lvl_decode_buf[level_type::DEFINITION]);
  auto* const rep    = reinterpret_cast<level_t*>(pp->lvl_decode_buf[level_type::REPETITION]);

  // skipped_leaf_values will always be 0 for flat hierarchies.
  uint32_t const skipped_leaf_values = s->setup.page.skipped_leaf_values;

  if (block.thread_rank() == 0) {
    // initialize the prefixes and suffixes blocks
    dba->init(s->stream.data_start,
              s->stream.data_end,
              s->setup.page.start_val,
              s->setup.page.temp_string_buf,
              s->setup.page.temp_string_size);
  }
  block.sync();

  // Propagate malformed-header errors from either underlying DELTA_BINARY_PACKED decoder.
  if (prefix_db->error or suffix_db->error) {
    if (block.thread_rank() == 0) {
      set_error(static_cast<kernel_error::value_type>(decode_error::DELTA_PARAMS_UNSUPPORTED),
                error_code);
    }
    return;
  }

  // assert that prefix and suffix have same mini-block size
  if (prefix_db->values_per_mb != suffix_db->values_per_mb or
      prefix_db->block_size != suffix_db->block_size or
      prefix_db->value_count != suffix_db->value_count) {
    set_error(static_cast<kernel_error::value_type>(decode_error::DELTA_PARAM_MISMATCH),
              error_code);
    return;
  }

  // pointer to location to output final strings
  int const leaf_level_index = s->setup.col.max_nesting_depth - 1;
  auto strings_data          = nesting_info_base[leaf_level_index].string_out;

  // if this is a bounds page and nested, then we need to skip up front. non-nested will work
  // its way through the page.
  int string_pos = has_repetition ? s->setup.page.start_val : 0;
  auto const is_bounds_pg =
    is_bounds_page(s->setup.page, s->setup.col.start_row, min_row, num_rows, has_repetition);
  bool const is_skip_resume = is_bounds_pg and string_pos > 0;

  // Number of values produced per main-loop iteration (see decode_delta_binary_kernel for why
  // skip-resume pages must produce a single warp_size pass per iteration).
  uint32_t const batch_size =
    is_skip_resume ? cudf::detail::warp_size
                   : min(prefix_db->values_per_mb, static_cast<uint32_t>(delta_max_batch_size));
  uint32_t const passes_per_batch = batch_size / cudf::detail::warp_size;

  if (is_skip_resume) { dba->skip(use_char_ll, block, warp); }

  while (!s->setup.error && (s->progress.input_value_count < s->setup.num_input_values ||
                             s->progress.src_pos < s->progress.nz_count)) {
    uint32_t target_pos;
    uint32_t const src_pos = s->progress.src_pos;

    if (warp.meta_group_rank() < 3) {  // warp 0..2
      target_pos =
        min(src_pos + 2 * batch_size, s->progress.nz_count + s->setup.first_row + batch_size);
    } else {  // warp 3
      target_pos = min(s->progress.nz_count, src_pos + batch_size);
    }
    // this needs to be here to prevent warp 3 modifying src_pos before all threads have read it
    block.sync();

    // warp0 will decode the rep/def levels, warp1 will unpack a mini-batch of prefixes, warp 2 will
    // unpack a mini-batch of suffixes. warp3 waits one cycle for warps 0-2 to produce a batch, and
    // then stuffs values into the proper location in the output.
    if (warp.meta_group_rank() == 0) {
      // decode repetition and definition levels.
      // - update validity vectors
      // - updates offsets (for nested columns)
      // - produces non-NULL value indices in s->nz_idx for subsequent decoding
      gpuDecodeLevels<delta_nz_buf_size, level_t>(s, sb, target_pos, rep, def, warp);
    } else if (warp.meta_group_rank() == 1) {
      // warp 1
      for (uint32_t i = 0; i < passes_per_batch; i++) {
        // make lane 0's state updates from the previous pass visible to the whole warp; the
        // block-wide sync below covers the last pass of the iteration
        if (i > 0) { warp.sync(); }
        prefix_db->decode_next_pass(warp);
      }
    } else if (warp.meta_group_rank() == 2) {
      // warp 2
      for (uint32_t i = 0; i < passes_per_batch; i++) {
        if (i > 0) { warp.sync(); }
        suffix_db->decode_next_pass(warp);
      }
    } else if (warp.meta_group_rank() == 3 and src_pos < target_pos) {
      // warp 3
      int const nproc = min(batch_size, s->setup.page.end_val - string_pos);
      strings_data +=
        use_char_ll
          ? dba->calculate_string_values_cp(strings_data, string_pos, nproc, warp.thread_rank())
          : dba->calculate_string_values(strings_data, string_pos, nproc, warp.thread_rank());
      string_pos += nproc;

      // Process the mini-block using warp 3
      for (uint32_t sp = src_pos + warp.thread_rank(); sp < src_pos + batch_size;
           sp += warp.size()) {
        // the position in the output column/buffer
        int dst_pos = sb->nz_idx[rolling_index<delta_nz_buf_size>(sp)];

        // handle skip_rows here. flat hierarchies can just skip up to first_row.
        if (!has_repetition) { dst_pos -= s->setup.first_row; }

        if (dst_pos >= 0 && sp < target_pos) {
          auto const offptr =
            reinterpret_cast<size_type*>(nesting_info_base[leaf_level_index].data_out) + dst_pos;
          auto const src_idx = sp + skipped_leaf_values;
          *offptr            = prefix_db->value_at(src_idx) + suffix_db->value_at(src_idx);
        }
        warp.sync();
      }

      if (warp.thread_rank() == 0) { s->progress.src_pos = src_pos + batch_size; }
    }

    block.sync();
  }

  // Zero-fill null positions after decoding valid values
  auto const& ni = s->nesting.nesting_info[leaf_level_index];
  if (ni.valid_map != nullptr) {
    int const num_values = ni.valid_map_offset - init_valid_map_offset;
    zero_fill_null_positions_shared<decode_block_size>(s,
                                                       sizeof(size_type),
                                                       init_valid_map_offset,
                                                       num_values,
                                                       static_cast<int>(block.thread_rank()));
  }

  // For large strings, update the initial string buffer offset to be used during large string
  // column construction. Otherwise, convert string sizes to final offsets.
  if (s->setup.col.is_large_string_col) {
    // page.chunk_idx are ordered by input_col_idx and row_group_idx respectively.
    auto const chunks_per_rowgroup = initial_str_offsets.size();
    auto const input_col_idx       = pages[page_idx].chunk_idx % chunks_per_rowgroup;
    if (has_repetition) {
      compute_initial_large_strings_offset<true>(s, initial_str_offsets[input_col_idx]);
    } else {
      compute_initial_large_strings_offset<false>(s, initial_str_offsets[input_col_idx]);
    }
  } else {
    if (has_repetition) {
      convert_small_string_lengths_to_offsets<decode_block_size, true>(s);
    } else {
      convert_small_string_lengths_to_offsets<decode_block_size, false>(s);
    }
  }

  if (block.thread_rank() == 0 and s->setup.error != 0) { set_error(s->setup.error, error_code); }
}

// Decode page data that is DELTA_LENGTH_BYTE_ARRAY packed. This encoding consists of a
// DELTA_BINARY_PACKED array of string lengths, followed by the string data.
template <typename level_t>
CUDF_KERNEL void __launch_bounds__(decode_block_size)
  decode_delta_length_byte_array_kernel(PageInfo* pages,
                                        device_span<ColumnChunkDesc const> chunks,
                                        size_t min_row,
                                        size_t num_rows,
                                        cudf::device_span<bool const> page_mask,
                                        bool has_flat_nz_map,
                                        cudf::device_span<size_t> initial_str_offsets,
                                        kernel_error::pointer error_code)
{
  __shared__ __align__(16) delta_binary_decoder db_state;
  __shared__ __align__(16) full_page_decode_state state_g;
  __shared__ __align__(16) page_state_buffers_s<delta_nz_buf_size, 1, 1> state_buffers;
  __shared__ __align__(8) uint8_t const* page_string_data;
  __shared__ size_t string_offset;

  auto* const s      = &state_g;
  auto* const sb     = &state_buffers;
  int const page_idx = cg::this_grid().block_rank();
  auto const block   = cg::this_thread_block();
  auto const warp    = cg::tiled_partition<cudf::detail::warp_size>(block);
  auto* const db     = &db_state;
  if (page_mask.size() > 0 and not page_mask[page_idx]) { return; }
  // Skip pages that `decode_delta_length_byte_array_kernel_with_nz_map` decodes. Gated on the same
  // flag that launches that kernel, so the two always agree on which pages it takes.
  if (has_flat_nz_map and pages[page_idx].has_nz_map(nz_map_kind::DELTA_FLAT)) { return; }
  [[maybe_unused]] null_count_back_copier _{s, static_cast<int>(block.thread_rank())};

  auto const mask = decode_kernel_mask::DELTA_LENGTH_BA;
  if (!setup_local_page_info(s,
                             &pages[page_idx],
                             chunks,
                             min_row,
                             num_rows,
                             mask_filter{mask},
                             page_processing_stage::DECODE)) {
    return;
  }

  if (s->setup.col.logical_type.has_value() &&
      s->setup.col.logical_type->type == LogicalType::DECIMAL) {
    // we cannot read decimal encoded with DELTA_LENGTH_BYTE_ARRAY yet
    if (block.thread_rank() == 0) {
      set_error(static_cast<kernel_error::value_type>(decode_error::INVALID_DATA_TYPE), error_code);
    }
    return;
  }

  bool const has_repetition = s->setup.col.max_level[level_type::REPETITION] > 0;
  bool const process_nulls  = should_process_nulls(s);

  // Capture initial valid_map_offset before any processing that might modify it
  int const init_valid_map_offset =
    s->nesting.nesting_info[s->setup.col.max_nesting_depth - 1].valid_map_offset;

  // copying logic from gpuDecodePageData.
  PageNestingDecodeInfo const* nesting_info_base = s->nesting.nesting_info;

  // Get the level decode buffers for this page
  PageInfo* pp       = &pages[page_idx];
  level_t* const def = !process_nulls
                         ? nullptr
                         : reinterpret_cast<level_t*>(pp->lvl_decode_buf[level_type::DEFINITION]);
  auto* const rep    = reinterpret_cast<level_t*>(pp->lvl_decode_buf[level_type::REPETITION]);

  // skipped_leaf_values will always be 0 for flat hierarchies.
  uint32_t const skipped_leaf_values = s->setup.page.skipped_leaf_values;

  // initialize delta state
  if (block.thread_rank() == 0) {
    string_offset    = 0;
    page_string_data = db->find_end_of_block(s->stream.data_start, s->stream.data_end);
  }
  block.sync();

  // The decode loop below sub-batches each mini-block into warp_size-wide passes, so any mini-block
  // size is supported (see decode_next_pass).
  if (db->error) {
    if (block.thread_rank() == 0) {
      set_error(static_cast<kernel_error::value_type>(decode_error::DELTA_PARAMS_UNSUPPORTED),
                error_code);
    }
    return;
  }

  int const leaf_level_index = s->setup.col.max_nesting_depth - 1;

  // if this is a bounds page, then we need to decode up to the first mini-block
  // that has a value we need, and set string_offset to the position of the first value in the
  // string data block.
  auto const is_bounds_pg =
    is_bounds_page(s->setup.page, s->setup.col.start_row, min_row, num_rows, has_repetition);
  bool const is_skip_resume = is_bounds_pg and s->setup.page.start_val > 0;

  // Only nested pages resume the decoder mid-page; flat pages re-init it below and can keep the
  // full batch. Mid-page resumption must produce a single warp_size pass per iteration (see
  // decode_delta_binary_kernel for why).
  bool const resumes_mid_page = is_skip_resume and has_repetition;
  uint32_t const batch_size =
    resumes_mid_page ? cudf::detail::warp_size
                     : min(db->values_per_mb, static_cast<uint32_t>(delta_max_batch_size));
  uint32_t const passes_per_batch = batch_size / cudf::detail::warp_size;

  // db->init_binary_block below resets db->values_per_mb, so make sure every thread has read it
  // for batch_size above before warp 0 re-initializes the decoder
  block.sync();

  if (is_skip_resume) {
    if (warp.meta_group_rank() == 0) {
      // string_off is only valid on thread 0
      auto const string_off = db->skip_values_and_sum(s->setup.page.start_val, warp);
      // Threads in the warp might diverge and read in skip_values_and_sum
      // after lane 0 reinits below.
      warp.sync();
      if (warp.thread_rank() == 0) {
        string_offset = string_off;

        // if there is no repetition, then we need to work through the whole page, so reset the
        // delta decoder to the beginning of the page
        if (not has_repetition) { db->init_binary_block(s->stream.data_start, s->stream.data_end); }
      }
    }
    block.sync();
  }

  int string_pos = has_repetition ? s->setup.page.start_val : 0;

  while (!s->setup.error && (s->progress.input_value_count < s->setup.num_input_values ||
                             s->progress.src_pos < s->progress.nz_count)) {
    uint32_t target_pos;
    uint32_t const src_pos = s->progress.src_pos;

    if (warp.meta_group_rank() < 2) {  // warp0..1
      target_pos = min(src_pos + 2 * batch_size, s->progress.nz_count + batch_size);
    } else {  // warp2
      target_pos = min(s->progress.nz_count, src_pos + batch_size);
    }
    // this needs to be here to prevent warp 2 modifying src_pos before all threads have read it
    __syncthreads();

    // warp0 will decode the rep/def levels, warp1 will unpack a mini-batch of deltas.
    // warp2 waits one cycle for warps 0/1 to produce a batch, and then stuffs string sizes
    // into the proper location in the output. warp 3 does nothing until it's time to copy
    // string data.
    if (warp.meta_group_rank() == 0) {
      // warp 0
      // decode repetition and definition levels.
      // - update validity vectors
      // - updates offsets (for nested columns)
      // - produces non-NULL value indices in s->nz_idx for subsequent decoding
      gpuDecodeLevels<delta_nz_buf_size, level_t>(s, sb, target_pos, rep, def, warp);
    } else if (warp.meta_group_rank() == 1) {
      // warp 1
      for (uint32_t i = 0; i < passes_per_batch; i++) {
        // make lane 0's state updates from the previous pass visible to the whole warp; the
        // block-wide sync below covers the last pass of the iteration
        if (i > 0) { warp.sync(); }
        db->decode_next_pass(warp);
      }
    } else if (warp.meta_group_rank() == 2 && src_pos < target_pos) {
      // warp 2
      int const nproc = min(batch_size, s->setup.page.end_val - string_pos);
      string_pos += nproc;

      // process the mini-block in batches of 32
      for (uint32_t sp = src_pos + warp.thread_rank(); sp < src_pos + batch_size;
           sp += warp.size()) {
        // the position in the output column/buffer
        int dst_pos = sb->nz_idx[rolling_index<delta_nz_buf_size>(sp)];

        // handle skip_rows here. flat hierarchies can just skip up to first_row.
        if (!has_repetition) { dst_pos -= s->setup.first_row; }

        // fill in offsets array
        if (dst_pos >= 0 && sp < target_pos) {
          auto const offptr =
            reinterpret_cast<size_type*>(nesting_info_base[leaf_level_index].data_out) + dst_pos;
          *offptr = db->value_at(sp + skipped_leaf_values);
        }
        warp.sync();
      }

      if (warp.thread_rank() == 0) { s->progress.src_pos = src_pos + batch_size; }
    }
    block.sync();
  }

  // Zero-fill null positions after decoding valid values
  auto const& ni = nesting_info_base[leaf_level_index];
  if (ni.valid_map != nullptr) {
    int const num_values = ni.valid_map_offset - init_valid_map_offset;
    zero_fill_null_positions_shared<decode_block_size>(s,
                                                       sizeof(size_type),
                                                       init_valid_map_offset,
                                                       num_values,
                                                       static_cast<int>(block.thread_rank()));
  }

  // For large strings, update the initial string buffer offset to be used during large string
  // column construction. Otherwise, convert string sizes to final offsets.
  if (s->setup.col.is_large_string_col) {
    // page.chunk_idx are ordered by input_col_idx and row_group_idx respectively.
    auto const chunks_per_rowgroup = initial_str_offsets.size();
    auto const input_col_idx       = pages[page_idx].chunk_idx % chunks_per_rowgroup;
    if (has_repetition) {
      compute_initial_large_strings_offset<true>(s, initial_str_offsets[input_col_idx]);
    } else {
      compute_initial_large_strings_offset<false>(s, initial_str_offsets[input_col_idx]);
    }
  } else {
    // convert string sizes to offsets
    if (has_repetition) {
      convert_small_string_lengths_to_offsets<decode_block_size, true>(s);
    } else {
      convert_small_string_lengths_to_offsets<decode_block_size, false>(s);
    }
  }

  // finally, copy the string data into place
  auto const dst = nesting_info_base[leaf_level_index].string_out;
  auto const src = page_string_data + string_offset;
  memcpy_block<decode_block_size, true>(dst, src, s->setup.page.str_bytes, block);

  if (block.thread_rank() == 0 and s->setup.error != 0) { set_error(s->setup.error, error_code); }
}

// Decodes flat DELTA_LENGTH_BYTE_ARRAY pages like `decode_delta_length_byte_array_kernel`, but
// places values using the nz map instead of decoding definition levels.
CUDF_KERNEL void __launch_bounds__(decode_block_size)
  decode_delta_length_byte_array_kernel_with_nz_map(PageInfo* pages,
                                                    device_span<ColumnChunkDesc const> chunks,
                                                    size_t min_row,
                                                    size_t num_rows,
                                                    cudf::device_span<bool const> page_mask,
                                                    cudf::device_span<size_t> initial_str_offsets,
                                                    kernel_error::pointer error_code)
{
  __shared__ __align__(16) delta_binary_decoder db_state;
  __shared__ __align__(16) full_page_decode_state state_g;
  __shared__ __align__(8) uint8_t const* page_string_data;
  __shared__ size_t string_offset;

  auto* const s      = &state_g;
  int const page_idx = cg::this_grid().block_rank();
  auto const block   = cg::this_thread_block();
  auto const warp    = cg::tiled_partition<cudf::detail::warp_size>(block);
  auto* const db     = &db_state;
  if (page_mask.size() > 0 and not page_mask[page_idx]) { return; }
  // Pages with a map are decoded here; the level-decoding kernel takes the rest.
  if (not pages[page_idx].has_nz_map(nz_map_kind::DELTA_FLAT)) { return; }

  [[maybe_unused]] null_count_back_copier _{s, static_cast<int>(block.thread_rank())};

  if (!setup_local_page_info(s,
                             &pages[page_idx],
                             chunks,
                             min_row,
                             num_rows,
                             mask_filter{decode_kernel_mask::DELTA_LENGTH_BA},
                             page_processing_stage::DECODE)) {
    return;
  }
  PageInfo* const pp = &pages[page_idx];

  if (s->setup.col.logical_type.has_value() &&
      s->setup.col.logical_type->type == LogicalType::DECIMAL) {
    cg::invoke_one(block, [&] {
      set_error(static_cast<kernel_error::value_type>(decode_error::INVALID_DATA_TYPE), error_code);
    });
    return;
  }

  bool const process_nulls = should_process_nulls(s);
  auto const* const nz_idx = pp->nz_map->nz_idx;
  int const nz_count_in    = pp->nz_map->nz_count;

  auto& ni                        = s->nesting.nesting_info[s->setup.col.max_nesting_depth - 1];
  int const init_valid_map_offset = ni.valid_map_offset;

  cg::invoke_one(block, [&] {
    ni.null_count =
      process_nulls ? nz_map_null_count(nz_idx, nz_count_in, s->setup.first_row, s->setup.num_rows)
                    : 0;
    s->progress.nz_count = nz_count_in;
    string_offset        = 0;
    page_string_data     = db->find_end_of_block(s->stream.data_start, s->stream.data_end);
  });
  block.sync();

  if (db->error) {
    cg::invoke_one(block, [&] {
      set_error(static_cast<kernel_error::value_type>(decode_error::DELTA_PARAMS_UNSUPPORTED),
                error_code);
    });
    return;
  }

  // Reject the page if it needs more lengths than the stream declares. The decoder's cursor moves a
  // mini-block at a time and can pass the end of a short stream, so the writer below would read
  // buffer slots this page never wrote. `nz_count` counts from the start of the page, so it is the
  // number of lengths the read needs.
  if (static_cast<uleb128_t>(nz_count_in) > db->value_count) {
    cg::invoke_one(block, [&] {
      set_error(static_cast<kernel_error::value_type>(decode_error::DATA_STREAM_OVERRUN),
                error_code);
    });
    return;
  }

  auto const is_bounds_pg =
    is_bounds_page(s->setup.page, s->setup.col.start_row, min_row, num_rows, false);
  bool const is_skip_resume = is_bounds_pg && s->setup.page.start_val > 0;
  if (is_skip_resume) {
    // Sync so that every thread has read db->error above before warp 0 resets it in
    // init_binary_block below.
    block.sync();
    if (warp.meta_group_rank() == 0) {
      auto const string_off = db->skip_values_and_sum(s->setup.page.start_val, warp);
      warp.sync();
      if (warp.thread_rank() == 0) {
        string_offset = string_off;
        // Restart the length stream at index 0. The skip above was only needed for the starting
        // byte offset; a flat page still decodes every length from the start of the page.
        db->init_binary_block(s->stream.data_start, s->stream.data_end);
      }
    }
    block.sync();
  }

  // Computed after the resume above, which re-initializes the decoder.
  uint32_t const batch_size = min(db->values_per_mb, static_cast<uint32_t>(delta_max_batch_size));
  uint32_t const passes_per_batch = batch_size / cudf::detail::warp_size;

  {
    // A producer/writer pipeline: warp 0 decodes a batch of lengths into the decoder's rolling
    // buffer while warp 1 writes the batch before it. `next_pass_start_idx()` is the first index
    // the producer has not decoded yet; every index below it is still resident because the rolling
    // buffer holds two batches, the one in flight and the one trailing. Reading it only at the
    // barrier keeps the concurrent region free of the decoder's mutable scalars. The other warps
    // only join the barriers here; they take part in the copy below.
    //
    // `offptr` and `first_row` are read into locals once, before the loop, rather than from `ni`
    // and `s->setup` inside it. The compiler cannot rule out the store through `offptr` aliasing
    // that shared state, so it would otherwise reload both for every value.
    auto* const offptr   = reinterpret_cast<size_type*>(ni.data_out);
    auto const first_row = s->setup.first_row;
    uint32_t produced    = db->next_pass_start_idx();
    while (s->setup.error == 0 && s->progress.src_pos < s->progress.nz_count) {
      uint32_t const src_pos = s->progress.src_pos;
      // Capped at one batch past `src_pos`: the rolling buffer holds two batches, so a writer more
      // than one batch behind would read slots the producer has overwritten.
      uint32_t const target_pos =
        min(static_cast<uint32_t>(s->progress.nz_count), min(produced, src_pos + batch_size));
      block.sync();

      if (warp.meta_group_rank() == 0) {
        for (uint32_t i = 0; i < passes_per_batch; ++i) {
          if (i > 0) { warp.sync(); }
          db->decode_next_pass(warp);
        }
      } else if (warp.meta_group_rank() == 1 && src_pos < target_pos) {
        for (uint32_t sp = src_pos + warp.thread_rank(); sp < target_pos; sp += warp.size()) {
          auto dst_pos =
            process_nulls ? static_cast<int32_t>(nz_idx[sp]) : static_cast<int32_t>(sp);
          dst_pos -= first_row;
          if (dst_pos >= 0) { offptr[dst_pos] = db->value_at(sp); }
        }
        if (warp.thread_rank() == 0) { s->progress.src_pos = target_pos; }
      }
      block.sync();

      // Stop once neither warp advances, which only a malformed page can cause.
      uint32_t const prev_produced = produced;
      produced                     = db->next_pass_start_idx();
      if (produced == prev_produced && s->progress.src_pos <= src_pos) { break; }
    }

    // Report DATA_STREAM_OVERRUN and return before the offsets scan if the loop stopped short:
    // those rows are marked valid but their lengths were never written. Every thread reaches the
    // same decision from state that is read-only after the loop, so no barrier is needed.
    if (s->setup.error != 0 or s->progress.src_pos < s->progress.nz_count) {
      cg::invoke_one(block, [&] {
        set_error(s->setup.error != 0
                    ? s->setup.error
                    : static_cast<kernel_error::value_type>(decode_error::DATA_STREAM_OVERRUN),
                  error_code);
      });
      return;
    }
  }

  // Set the counts that `gpuDecodeLevels` sets in the level-decoding kernel. The offsets scan below
  // reads `ni.value_count`.
  cg::invoke_one(block, [&] {
    auto const page_rows =
      min(s->setup.page.num_input_values, s->setup.first_row + s->setup.num_rows);
    ni.value_count                = page_rows;
    s->progress.input_value_count = page_rows;
    s->progress.input_row_count   = page_rows;
  });
  block.sync();

  if (ni.valid_map != nullptr) {
    zero_fill_null_positions_shared<decode_block_size>(s,
                                                       sizeof(size_type),
                                                       init_valid_map_offset,
                                                       s->setup.num_rows,
                                                       static_cast<int>(block.thread_rank()));
  }
  if (s->setup.col.is_large_string_col) {
    auto const chunks_per_rowgroup = initial_str_offsets.size();
    auto const input_col_idx       = pp->chunk_idx % chunks_per_rowgroup;
    compute_initial_large_strings_offset<false>(s, initial_str_offsets[input_col_idx]);
  } else {
    convert_small_string_lengths_to_offsets<decode_block_size, false>(s);
  }
  // TODO: Copy 16 bytes per thread in `memcpy_block` to cut its barriers by four. The Parquet
  // writer shares it, so do that in a separate PR.
  auto const dst = ni.string_out;
  auto const src = page_string_data + string_offset;
  memcpy_block<decode_block_size, true>(dst, src, s->setup.page.str_bytes, block);
}

}  // anonymous namespace

/**
 * @copydoc cudf::io::parquet::detail::decode_delta_binary
 */
void decode_delta_binary(cudf::detail::hostdevice_span<PageInfo> pages,
                         cudf::detail::hostdevice_span<ColumnChunkDesc const> chunks,
                         size_t num_rows,
                         size_t min_row,
                         int level_type_size,
                         cudf::device_span<bool const> page_mask,
                         bool has_flat_nz_map,
                         bool needs_level_decoder,
                         kernel_error::pointer error_code,
                         cuda::stream_ref stream,
                         cuda::stream_ref consumer_stream)
{
  CUDF_EXPECTS(pages.size() > 0, "There is no page to decode");

  dim3 dim_block(decode_delta_binary_block_size, 1);
  dim3 dim_grid(pages.size(), 1);  // 1 threadblock per page
  dim3 dim_block_nz_map(decode_delta_binary_with_nz_map_block_size, 1);

  // `consumer_stream` is ordered after the producer by the caller. The level-decoding kernel below
  // needs no such ordering because it reads only fields set on the host.
  if (has_flat_nz_map) {
    // Not templated on `level_t`: this kernel never reads levels.
    decode_delta_binary_kernel_with_nz_map<<<dim_grid,
                                             dim_block_nz_map,
                                             0,
                                             consumer_stream.get()>>>(
      pages.device_ptr(), chunks, min_row, num_rows, page_mask, error_code);
    CUDF_CUDA_TRY(cudaGetLastError());
  }

  // Skip the launch when every DELTA_BINARY page has a map, since every block would just return.
  if (not needs_level_decoder) { return; }

  if (level_type_size == 1) {
    decode_delta_binary_kernel<uint8_t><<<dim_grid, dim_block, 0, stream.get()>>>(
      pages.device_ptr(), chunks, min_row, num_rows, page_mask, has_flat_nz_map, error_code);
    CUDF_CUDA_TRY(cudaGetLastError());
  } else {
    decode_delta_binary_kernel<uint16_t><<<dim_grid, dim_block, 0, stream.get()>>>(
      pages.device_ptr(), chunks, min_row, num_rows, page_mask, has_flat_nz_map, error_code);
    CUDF_CUDA_TRY(cudaGetLastError());
  }
}

/**
 * @copydoc cudf::io::parquet::gpu::decode_delta_byte_array
 */
void decode_delta_byte_array(cudf::detail::hostdevice_span<PageInfo> pages,
                             cudf::detail::hostdevice_span<ColumnChunkDesc const> chunks,
                             size_t num_rows,
                             size_t min_row,
                             int level_type_size,
                             cudf::device_span<bool const> page_mask,
                             cudf::device_span<size_t> initial_str_offsets,
                             kernel_error::pointer error_code,
                             cuda::stream_ref stream)
{
  CUDF_EXPECTS(pages.size() > 0, "There is no page to decode");

  dim3 const dim_block(decode_block_size, 1);
  dim3 const dim_grid(pages.size(), 1);  // 1 threadblock per page

  if (level_type_size == 1) {
    decode_delta_byte_array_kernel<uint8_t><<<dim_grid, dim_block, 0, stream.get()>>>(
      pages.device_ptr(), chunks, min_row, num_rows, page_mask, initial_str_offsets, error_code);
    CUDF_CUDA_TRY(cudaGetLastError());
  } else {
    decode_delta_byte_array_kernel<uint16_t><<<dim_grid, dim_block, 0, stream.get()>>>(
      pages.device_ptr(), chunks, min_row, num_rows, page_mask, initial_str_offsets, error_code);
    CUDF_CUDA_TRY(cudaGetLastError());
  }
}

/**
 * @copydoc cudf::io::parquet::gpu::decode_delta_length_byte_array
 */
void decode_delta_length_byte_array(cudf::detail::hostdevice_span<PageInfo> pages,
                                    cudf::detail::hostdevice_span<ColumnChunkDesc const> chunks,
                                    size_t num_rows,
                                    size_t min_row,
                                    int level_type_size,
                                    cudf::device_span<bool const> page_mask,
                                    bool has_flat_nz_map,
                                    bool needs_level_decoder,
                                    cudf::device_span<size_t> initial_str_offsets,
                                    kernel_error::pointer error_code,
                                    cuda::stream_ref stream,
                                    cuda::stream_ref consumer_stream)
{
  CUDF_EXPECTS(pages.size() > 0, "There is no page to decode");

  dim3 const dim_block(decode_block_size, 1);
  dim3 const dim_grid(pages.size(), 1);  // 1 threadblock per page

  static_assert(delta_rolling_buf_size >= 2 * delta_max_batch_size + 1,
                "The writer trails the producer by one batch plus the header slot");

  // `consumer_stream` is ordered after the producer by the caller. The level-decoding kernel below
  // needs no such ordering because it reads only fields set on the host.
  if (has_flat_nz_map) {
    decode_delta_length_byte_array_kernel_with_nz_map<<<dim_grid,
                                                        dim_block,
                                                        0,
                                                        consumer_stream.get()>>>(
      pages.device_ptr(), chunks, min_row, num_rows, page_mask, initial_str_offsets, error_code);
    CUDF_CUDA_TRY(cudaGetLastError());
  }

  // Skip the launch when every DELTA_LENGTH_BYTE_ARRAY page has a map, since every block would just
  // return.
  if (not needs_level_decoder) { return; }

  if (level_type_size == 1) {
    decode_delta_length_byte_array_kernel<uint8_t>
      <<<dim_grid, dim_block, 0, stream.get()>>>(pages.device_ptr(),
                                                 chunks,
                                                 min_row,
                                                 num_rows,
                                                 page_mask,
                                                 has_flat_nz_map,
                                                 initial_str_offsets,
                                                 error_code);
    CUDF_CUDA_TRY(cudaGetLastError());
  } else {
    decode_delta_length_byte_array_kernel<uint16_t>
      <<<dim_grid, dim_block, 0, stream.get()>>>(pages.device_ptr(),
                                                 chunks,
                                                 min_row,
                                                 num_rows,
                                                 page_mask,
                                                 has_flat_nz_map,
                                                 initial_str_offsets,
                                                 error_code);
    CUDF_CUDA_TRY(cudaGetLastError());
  }
}

}  // namespace cudf::io::parquet::detail
