/* SPDX-FileCopyrightText: 2026 Daschi
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup gpu
 */

#pragma once

#include <memory>

#include "BLI_function_ref.hh"
#include "BLI_span.hh"
#include "BLI_utility_mixins.hh"
#include "BLI_vector.hh"

#include "GPU_index_buffer.hh"
#include "GPU_vertex_buffer.hh"

#include "vk_buffer.hh"
#include "vk_common.hh"

namespace blender::gpu {

class VKContext;
class VKDevice;

class VKStagingPool : public NonCopyable {
  static constexpr VkDeviceSize CHUNK_SIZE = 16 * 1024 * 1024;
  static constexpr VkDeviceSize COPY_ALIGNMENT = 16;
  static constexpr int64_t WARM_CHUNK_LIMIT = 4;
  static constexpr int64_t FLUSH_CHUNK_THRESHOLD = 2;
  static constexpr int64_t MAX_IN_FLIGHT_CHUNKS = 8;
  static constexpr uint64_t IDLE_TRIM_FLUSHES = 120;
  static constexpr uint64_t IDLE_TRIM_STEP = 10;

  struct ActiveChunk {
    std::unique_ptr<VKBuffer> buffer;
    VkDeviceSize offset = 0;
  };

  struct UsedChunk {
    std::unique_ptr<VKBuffer> buffer;
    VkDeviceSize used_size = 0;
  };

  struct InFlightChunk {
    TimelineValue timeline = 0;
    bool submitted = false;
    std::unique_ptr<VKBuffer> buffer;
  };

  Vector<std::unique_ptr<VKBuffer>> free_chunks_;
  Vector<InFlightChunk> in_flight_chunks_;
  Vector<UsedChunk> used_this_graph_;
  ActiveChunk active_chunk_;
  uint64_t idle_flushes_ = 0;

 public:
  VKStagingPool() = default;
  ~VKStagingPool();

  void copy_to_buffer(VKContext &context,
                      const VKResourceWithHandle<VkBuffer> &dst_buffer,
                      const void *src_data,
                      size_t stride,
                      Span<VertBufCopyRange> ranges);
  void copy_to_buffer(VKContext &context,
                      const VKResourceWithHandle<VkBuffer> &dst_buffer,
                      const void *src_data,
                      size_t stride,
                      Span<IndexBufCopyRange> ranges);

  void copy_to_buffer_staged(VKContext &context,
                             const VKResourceWithHandle<VkBuffer> &dst_buffer,
                             uint src_elem_len,
                             size_t stride,
                             Span<VertBufCopyRange> ranges,
                             FunctionRef<void(void *dst)> write_fn);
  void copy_to_buffer_staged(VKContext &context,
                             const VKResourceWithHandle<VkBuffer> &dst_buffer,
                             uint src_elem_len,
                             size_t stride,
                             Span<IndexBufCopyRange> ranges,
                             FunctionRef<void(void *dst)> write_fn);

  void prepare_submit();

  void on_flush(TimelineValue timeline, bool submitted);

  void free();

 private:
  template<typename RangeT>
  void copy_to_buffer_impl(VKContext &context,
                           const VKResourceWithHandle<VkBuffer> &dst_buffer,
                           const void *src_data,
                           size_t stride,
                           Span<RangeT> ranges);
  template<typename RangeT>
  void copy_to_buffer_staged_impl(VKContext &context,
                                  const VKResourceWithHandle<VkBuffer> &dst_buffer,
                                  uint src_elem_len,
                                  size_t stride,
                                  Span<RangeT> ranges,
                                  FunctionRef<void(void *dst)> write_fn);
  void retire_active_chunk(VKContext &context, bool can_flush);
  void reclaim_completed(const VKDevice &device);
  std::unique_ptr<VKBuffer> acquire_chunk(VKDevice &device, VKContext &context, bool can_flush);
};

}  // namespace blender::gpu
