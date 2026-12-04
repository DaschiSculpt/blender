/* SPDX-FileCopyrightText: 2026 Daschi
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup gpu
 */

#include <algorithm>

#include "MEM_guardedalloc.h"

#include "BLI_math_base_c.hh"

#include "CLG_log.h"

#include "render_graph/nodes/vk_copy_buffer_node.hh"
#include "vk_backend.hh"
#include "vk_context.hh"
#include "vk_device.hh"
#include "vk_framebuffer.hh"
#include "vk_staging_pool.hh"

namespace blender {

static CLG_LogRef LOG = {"gpu.vulkan"};

namespace gpu {

namespace {

inline uint range_source_first(const VertBufCopyRange &range)
{
  return range.source_first_vertex;
}
inline uint range_dest_first(const VertBufCopyRange &range)
{
  return range.dest_first_vertex;
}
inline uint range_len(const VertBufCopyRange &range)
{
  return range.vertex_len;
}

inline uint range_source_first(const IndexBufCopyRange &range)
{
  return range.source_first_index;
}
inline uint range_dest_first(const IndexBufCopyRange &range)
{
  return range.dest_first_index;
}
inline uint range_len(const IndexBufCopyRange &range)
{
  return range.index_len;
}

}  // namespace

VKStagingPool::~VKStagingPool()
{
  free();
}

void VKStagingPool::retire_active_chunk(VKContext &context, const bool can_flush)
{
  if (active_chunk_.buffer == nullptr) {
    return;
  }
  if (active_chunk_.offset > 0) {
    used_this_graph_.append({std::move(active_chunk_.buffer), active_chunk_.offset});
  }
  else {
    free_chunks_.append(std::move(active_chunk_.buffer));
  }
  active_chunk_.offset = 0;

  if (can_flush && used_this_graph_.size() >= FLUSH_CHUNK_THRESHOLD) {
    context.flush();
  }
}

void VKStagingPool::reclaim_completed(const VKDevice &device)
{
  if (in_flight_chunks_.is_empty()) {
    return;
  }
  const TimelineValue finished_timeline = device.submission_finished_timeline_get();
  int64_t write_index = 0;
  for (int64_t read_index : in_flight_chunks_.index_range()) {
    InFlightChunk &entry = in_flight_chunks_[read_index];
    if (entry.timeline <= finished_timeline) {
      free_chunks_.append(std::move(entry.buffer));
    }
    else {
      if (write_index != read_index) {
        in_flight_chunks_[write_index] = std::move(entry);
      }
      write_index++;
    }
  }
  in_flight_chunks_.resize(write_index);
}

std::unique_ptr<VKBuffer> VKStagingPool::acquire_chunk(VKDevice &device,
                                                       VKContext &context,
                                                       const bool can_flush)
{
  reclaim_completed(device);
  if (!free_chunks_.is_empty()) {
    return free_chunks_.pop_last();
  }

  if (in_flight_chunks_.size() >= MAX_IN_FLIGHT_CHUNKS) {
    if (!in_flight_chunks_.first().submitted && can_flush) {
      context.flush();
      if (!free_chunks_.is_empty()) {
        return free_chunks_.pop_last();
      }
    }
    if (!in_flight_chunks_.is_empty() && in_flight_chunks_.first().submitted) {
      device.wait_for_timeline(in_flight_chunks_.first().timeline);
      reclaim_completed(device);
      if (!free_chunks_.is_empty()) {
        return free_chunks_.pop_last();
      }
    }
  }
  if (can_flush && !used_this_graph_.is_empty() &&
      in_flight_chunks_.size() + used_this_graph_.size() >= MAX_IN_FLIGHT_CHUNKS)
  {
    context.flush();
    if (!free_chunks_.is_empty()) {
      return free_chunks_.pop_last();
    }
    if (!in_flight_chunks_.is_empty() && in_flight_chunks_.first().submitted) {
      device.wait_for_timeline(in_flight_chunks_.first().timeline);
      reclaim_completed(device);
      if (!free_chunks_.is_empty()) {
        return free_chunks_.pop_last();
      }
    }
  }

  std::unique_ptr<VKBuffer> buffer = std::make_unique<VKBuffer>();
  if (!buffer->create(CHUNK_SIZE,
                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                      VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
                      0.4f,
                      false,
                      "StagingPoolChunk"))
  {
    return nullptr;
  }
  return buffer;
}

template<typename RangeT>
void VKStagingPool::copy_to_buffer_impl(VKContext &context,
                                        const VKResourceWithHandle<VkBuffer> &dst_buffer,
                                        const void *src_data,
                                        const size_t stride,
                                        Span<RangeT> ranges)
{
  if (ranges.is_empty()) {
    return;
  }

  VKDevice &device = VKBackend::get().device;
  const bool can_flush = !context.has_active_framebuffer() ||
                         !context.active_framebuffer_get()->is_rendering();

  auto emit_copy = [&](const VKBuffer &src_buf, Vector<VkBufferCopy> &regions) {
    if (regions.is_empty()) {
      return;
    }
    render_graph::VKRenderGraph &render_graph = context.render_graph();
    render_graph::VKNodeData<render_graph::VKCopyBufferNode> node =
        render_graph.alloc_node<render_graph::VKCopyBufferNode>();
    node.data.src_buffer = src_buf.resource();
    node.data.dst_buffer = dst_buffer;
    node.data.regions = std::move(regions);
    node.finalize(render_graph, node.data);
    regions.clear();
  };

  const uint8_t *src_bytes = static_cast<const uint8_t *>(src_data);
  Vector<VkBufferCopy> regions;
  regions.reserve(ranges.size());

  for (const RangeT &range : ranges) {
    VkDeviceSize remaining = VkDeviceSize(range_len(range)) * stride;
    if (remaining == 0) {
      continue;
    }
    const uint8_t *src_ptr = src_bytes + size_t(range_source_first(range)) * stride;
    VkDeviceSize dst_offset = VkDeviceSize(range_dest_first(range)) * stride;

    while (remaining > 0) {
      if (active_chunk_.buffer != nullptr) {
        const VkDeviceSize aligned_offset = ceil_to_multiple_ul(active_chunk_.offset,
                                                                COPY_ALIGNMENT);
        if (aligned_offset >= CHUNK_SIZE) {
          emit_copy(*active_chunk_.buffer, regions);
          retire_active_chunk(context, can_flush);
        }
        else {
          active_chunk_.offset = aligned_offset;
        }
      }
      if (active_chunk_.buffer == nullptr) {
        active_chunk_.buffer = acquire_chunk(device, context, can_flush);
        active_chunk_.offset = 0;
        if (active_chunk_.buffer == nullptr) {
          CLOG_ERROR(&LOG,
                     "Unable to allocate staging pool chunk for buffer update. "
                     "The previous contents of the remaining ranges are kept.");
          return;
        }
      }

      const VkDeviceSize avail = CHUNK_SIZE - active_chunk_.offset;
      const VkDeviceSize copy_size = std::min(remaining, avail);
      active_chunk_.buffer->update_sub_immediately(active_chunk_.offset, copy_size, src_ptr);
      regions.append(VkBufferCopy{
          .srcOffset = active_chunk_.offset,
          .dstOffset = dst_offset,
          .size = copy_size,
      });

      active_chunk_.offset += copy_size;
      src_ptr += copy_size;
      dst_offset += copy_size;
      remaining -= copy_size;
    }
  }

  if (active_chunk_.buffer != nullptr) {
    emit_copy(*active_chunk_.buffer, regions);
  }
}

template<typename RangeT>
void VKStagingPool::copy_to_buffer_staged_impl(VKContext &context,
                                               const VKResourceWithHandle<VkBuffer> &dst_buffer,
                                               const uint src_elem_len,
                                               const size_t stride,
                                               Span<RangeT> ranges,
                                               FunctionRef<void(void *dst)> write_fn)
{
  if (ranges.is_empty() || src_elem_len == 0) {
    return;
  }

  const size_t total_bytes = size_t(src_elem_len) * stride;
  if (total_bytes == 0) {
    return;
  }

  if (total_bytes > CHUNK_SIZE) {
    void *temp = MEM_new_uninitialized_aligned(total_bytes, COPY_ALIGNMENT, __func__);
    write_fn(temp);
    this->copy_to_buffer_impl(context, dst_buffer, temp, stride, ranges);
    MEM_delete_void(temp);
    return;
  }

  VKDevice &device = VKBackend::get().device;
  const bool can_flush = !context.has_active_framebuffer() ||
                         !context.active_framebuffer_get()->is_rendering();

  if (active_chunk_.buffer != nullptr) {
    const VkDeviceSize aligned_offset = ceil_to_multiple_ul(active_chunk_.offset, COPY_ALIGNMENT);
    if (aligned_offset + total_bytes > CHUNK_SIZE) {
      retire_active_chunk(context, can_flush);
    }
    else {
      active_chunk_.offset = aligned_offset;
    }
  }
  if (active_chunk_.buffer == nullptr) {
    active_chunk_.buffer = acquire_chunk(device, context, can_flush);
    active_chunk_.offset = 0;
    if (active_chunk_.buffer == nullptr) {
      CLOG_ERROR(&LOG,
                 "Unable to allocate staging pool chunk for buffer update. "
                 "The previous contents of the updated ranges are kept.");
      return;
    }
  }

  const VkDeviceSize base_offset = active_chunk_.offset;
  uint8_t *dst_ptr = static_cast<uint8_t *>(active_chunk_.buffer->mapped_memory_get()) +
                     base_offset;
  write_fn(dst_ptr);

  Vector<VkBufferCopy> regions;
  regions.reserve(ranges.size());
  for (const RangeT &range : ranges) {
    const VkDeviceSize copy_size = VkDeviceSize(range_len(range)) * stride;
    if (copy_size == 0) {
      continue;
    }
    regions.append(VkBufferCopy{
        .srcOffset = base_offset + VkDeviceSize(range_source_first(range)) * stride,
        .dstOffset = VkDeviceSize(range_dest_first(range)) * stride,
        .size = copy_size,
    });
  }

  active_chunk_.offset = base_offset + total_bytes;

  if (!regions.is_empty()) {
    render_graph::VKRenderGraph &render_graph = context.render_graph();
    render_graph::VKNodeData<render_graph::VKCopyBufferNode> node =
        render_graph.alloc_node<render_graph::VKCopyBufferNode>();
    node.data.src_buffer = active_chunk_.buffer->resource();
    node.data.dst_buffer = dst_buffer;
    node.data.regions = std::move(regions);
    node.finalize(render_graph, node.data);
  }
}

void VKStagingPool::copy_to_buffer(VKContext &context,
                                   const VKResourceWithHandle<VkBuffer> &dst_buffer,
                                   const void *src_data,
                                   const size_t stride,
                                   Span<VertBufCopyRange> ranges)
{
  this->copy_to_buffer_impl(context, dst_buffer, src_data, stride, ranges);
}

void VKStagingPool::copy_to_buffer(VKContext &context,
                                   const VKResourceWithHandle<VkBuffer> &dst_buffer,
                                   const void *src_data,
                                   const size_t stride,
                                   Span<IndexBufCopyRange> ranges)
{
  this->copy_to_buffer_impl(context, dst_buffer, src_data, stride, ranges);
}

void VKStagingPool::copy_to_buffer_staged(VKContext &context,
                                          const VKResourceWithHandle<VkBuffer> &dst_buffer,
                                          const uint src_elem_len,
                                          const size_t stride,
                                          Span<VertBufCopyRange> ranges,
                                          FunctionRef<void(void *dst)> write_fn)
{
  this->copy_to_buffer_staged_impl(context, dst_buffer, src_elem_len, stride, ranges, write_fn);
}

void VKStagingPool::copy_to_buffer_staged(VKContext &context,
                                          const VKResourceWithHandle<VkBuffer> &dst_buffer,
                                          const uint src_elem_len,
                                          const size_t stride,
                                          Span<IndexBufCopyRange> ranges,
                                          FunctionRef<void(void *dst)> write_fn)
{
  this->copy_to_buffer_staged_impl(context, dst_buffer, src_elem_len, stride, ranges, write_fn);
}

void VKStagingPool::prepare_submit()
{
  if (active_chunk_.buffer != nullptr) {
    if (active_chunk_.offset > 0) {
      used_this_graph_.append({std::move(active_chunk_.buffer), active_chunk_.offset});
    }
    else {
      free_chunks_.append(std::move(active_chunk_.buffer));
    }
    active_chunk_.offset = 0;
  }
  for (UsedChunk &chunk : used_this_graph_) {
    chunk.buffer->flush_mapped_memory(0, chunk.used_size);
  }
}

void VKStagingPool::on_flush(const TimelineValue timeline, const bool submitted)
{
  const VKDevice &device = VKBackend::get().device;
  if (submitted) {
    for (InFlightChunk &entry : in_flight_chunks_) {
      entry.submitted = true;
    }
  }
  const bool had_uploads = !used_this_graph_.is_empty();
  if (had_uploads) {
    for (UsedChunk &chunk : used_this_graph_) {
      in_flight_chunks_.append({timeline, submitted, std::move(chunk.buffer)});
    }
    used_this_graph_.clear();
  }

  reclaim_completed(device);

  if (had_uploads) {
    idle_flushes_ = 0;
    return;
  }

  if (free_chunks_.size() > WARM_CHUNK_LIMIT) {
    idle_flushes_++;
    if (idle_flushes_ >= IDLE_TRIM_FLUSHES) {
      free_chunks_.pop_last();
      idle_flushes_ = IDLE_TRIM_FLUSHES - IDLE_TRIM_STEP;
    }
  }
  else {
    idle_flushes_ = 0;
  }
}

void VKStagingPool::free()
{
  active_chunk_.buffer.reset();
  active_chunk_.offset = 0;
  used_this_graph_.clear();
  in_flight_chunks_.clear();
  free_chunks_.clear();
  idle_flushes_ = 0;
}

}  // namespace gpu
}  // namespace blender
