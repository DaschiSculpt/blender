/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup draw
 */

#include <algorithm>
#include <limits>

#include "draw_sculpt.hh"

#include "DNA_mesh_types.h"
#include "DNA_scene_types.h"
#include "draw_attributes.hh"
#include "draw_context_private.hh"
#include "draw_view.hh"

#include "BKE_attribute.hh"
#include "BKE_attribute_legacy_convert.hh"
#include "BKE_customdata.hh"
#include "BKE_material.hh"
#include "BKE_multiresolution.hh"
#include "BKE_object.hh"
#include "BKE_object_types.hh"
#include "BKE_paint.hh"
#include "BKE_view3d_runtime.hh"

#include "BLI_math_matrix.hh"

#include "bmesh_class.hh"

#include "DEG_depsgraph_query.hh"
#include "DRW_pbvh.hh"
#include "DRW_render.hh"

namespace blender::draw {

float3 SculptBatch::debug_color()
{
  static float3 colors[9] = {
      {1.0f, 0.2f, 0.2f},
      {0.2f, 1.0f, 0.2f},
      {0.2f, 0.2f, 1.0f},
      {1.0f, 1.0f, 0.2f},
      {0.2f, 1.0f, 1.0f},
      {1.0f, 0.2f, 1.0f},
      {1.0f, 0.7f, 0.2f},
      {0.2f, 1.0f, 0.7f},
      {0.7f, 0.2f, 1.0f},
  };

  return colors[debug_index % 9];
}

static void coalesce_index_ranges(Vector<uint2> &ranges, const bool is_sorted)
{
  if (ranges.size() <= 1) {
    return;
  }
  if (!is_sorted) {
    std::ranges::sort(ranges, [](const uint2 a, const uint2 b) { return a.x < b.x; });
  }
  int write = 0;
  for (const int read : ranges.index_range()) {
    const uint2 curr = ranges[read];
    if (write > 0) {
      uint2 &prev = ranges[write - 1];
      if (uint64_t(prev.x) + prev.y == curr.x &&
          uint64_t(prev.y) + curr.y <= std::numeric_limits<uint32_t>::max())
      {
        prev.y += curr.y;
        continue;
      }
    }
    ranges[write++] = curr;
  }
  ranges.resize(write);
}

static Vector<SculptBatch> sculpt_batches_get_ex(const Object *ob,
                                                 const bool use_wire,
                                                 const bool use_wire_internal,
                                                 const bool per_node,
                                                 const Span<pbvh::AttributeRequest> attrs)
{
  /* pbvh::Tree should always exist for non-empty meshes, created by depsgraph eval. */
  bke::pbvh::Tree *pbvh = ob->runtime->sculpt_session ?
                              const_cast<bke::pbvh::Tree *>(bke::object::pbvh_get(*ob)) :
                              nullptr;
  if (!pbvh) {
    return {};
  }

  /* TODO(Miguel Pozo): Don't use global context. */
  const DRWContext *drwctx = DRW_context_get();
  RegionView3D *rv3d = drwctx->rv3d;
  const bool navigating = rv3d && (rv3d->runtime->tags & bke::RV3D_TAG_NAVIGATING);

  Paint *paint = nullptr;
  if (drwctx->evil_C != nullptr) {
    paint = BKE_paint_get_active_from_context(drwctx->evil_C);
  }

  /* TODO: take into account partial redraw for clipping planes. */
  /* Frustum planes to show only visible pbvh::Tree nodes. */
  std::array<float4, 6> draw_frustum_planes = View::default_get().frustum_planes_get();
  /* Transform clipping planes to object space. Transforming a plane with a
   * 4x4 matrix is done by multiplying with the transpose inverse.
   * The inverse cancels out here since we transform by inverse(obmat). */
  float4x4 tmat = math::transpose(ob->object_to_world());
  for (int i : IndexRange(draw_frustum_planes.size())) {
    draw_frustum_planes[i] = tmat * draw_frustum_planes[i];
  }

  /* Fast mode to show low poly multires while navigating. */
  bool fast_mode = false;
  if (paint && (paint->flags & PAINT_FAST_NAVIGATE)) {
    fast_mode = navigating;
  }

  /* Update draw buffers only for visible nodes while painting.
   * But do update them otherwise so navigating stays smooth. */
  bool update_only_visible = rv3d && !(rv3d->runtime->tags & bke::RV3D_TAG_PAINTING);
  if (paint && (paint->flags & PAINT_SCULPT_DELAY_UPDATES)) {
    update_only_visible = true;
  }

  bke::pbvh::update_normals_from_eval(*const_cast<Object *>(ob), *pbvh);

  if (fast_mode && pbvh->type() == bke::pbvh::Type::Multires) {
    const Object &object_orig = *DEG_get_original(ob);
    const Mesh &base_mesh = *id_cast<const Mesh *>(object_orig.data);
    if (base_mesh.multires && base_mesh.multires->runtime) {
      if (bke::multiresolution::MultiresCoarseView *coarse =
              base_mesh.multires->runtime->ensure_coarse_view(base_mesh, *pbvh))
      {
        pbvh = coarse->tree.get();
      }
    }
  }

  pbvh::DrawCache &draw_data = pbvh::ensure_draw_data(pbvh->draw_data);

  IndexMaskMemory memory;
  const IndexMask visible_nodes = bke::pbvh::search_nodes(
      *pbvh, memory, [&](const bke::pbvh::Node &node) {
        return !BKE_pbvh_node_fully_hidden_get(node) &&
               bke::pbvh::node_frustum_contain_aabb(node, draw_frustum_planes);
      });

  /* In the future we expect that update_only_visible nodes will be removed to support GPU driven
   * pipelines better. Only visible nodes is an CPU based optimization but does not provide the GPU
   * with the actual data it needs. */
  const IndexMask nodes_to_update = update_only_visible ? visible_nodes :
                                                          bke::pbvh::all_leaf_nodes(*pbvh, memory);

  pbvh::DrawData gpu_data;
  if (use_wire) {
    gpu_data = draw_data.ensure_lines_batch(*ob, *pbvh, {{}, fast_mode}, nodes_to_update);
  }
  else if (use_wire_internal) {
    gpu_data = draw_data.ensure_lines_internal_batch(*ob, *pbvh, {{}, fast_mode}, nodes_to_update);
  }
  else {
    gpu_data = draw_data.ensure_tris_batch(*ob, *pbvh, {attrs, fast_mode}, nodes_to_update);
  }

  if (gpu_data.batch == nullptr || gpu_data.batch->gpu_batch()->elem_() == nullptr ||
      visible_nodes.is_empty())
  {
    return {};
  }

  const Span<int> material_indices = draw_data.ensure_material_indices(*ob, *pbvh);
  const int max_material = std::max(0, BKE_object_material_count_eval(ob) - 1);

  if (per_node) {
    Vector<SculptBatch> result_batches;
    result_batches.reserve(visible_nodes.size());
    visible_nodes.foreach_index([&](const int i, const int pos) {
      if (i >= gpu_data.sizes.size() || gpu_data.sizes[i] <= 0) {
        return;
      }
      SculptBatch batch = {};
      batch.batch = gpu_data.batch;
      batch.ranges.append(uint2(gpu_data.offsets[i], uint32_t(gpu_data.sizes[i])));
      batch.material_slot = material_indices.is_empty() ?
                                0 :
                                std::clamp(material_indices[i], 0, max_material);
      batch.debug_index = pos;
      result_batches.append(std::move(batch));
    });
    return result_batches;
  }

  if (material_indices.is_empty() || max_material == 0) {
    Vector<uint2> ranges;
    ranges.reserve(visible_nodes.size());
    bool is_sorted = true;
    uint32_t prev_offset = 0;
    visible_nodes.foreach_index([&](const int i) {
      if (i >= gpu_data.sizes.size() || gpu_data.sizes[i] <= 0) {
        return;
      }
      const uint32_t offset = gpu_data.offsets[i];
      if (!ranges.is_empty() && offset < prev_offset) {
        is_sorted = false;
      }
      prev_offset = offset;
      ranges.append(uint2(offset, uint32_t(gpu_data.sizes[i])));
    });
    if (ranges.is_empty()) {
      return {};
    }
    coalesce_index_ranges(ranges, is_sorted);
    Vector<SculptBatch> result_batches;
    result_batches.append(SculptBatch{gpu_data.batch, std::move(ranges), 0, 0});
    return result_batches;
  }

  const int mat_slots_num = max_material + 1;
  Array<Vector<uint2>> per_mat_ranges(mat_slots_num);
  Array<bool> per_mat_sorted(mat_slots_num, true);
  Array<uint32_t> per_mat_prev_offset(mat_slots_num, 0);

  visible_nodes.foreach_index([&](const int i) {
    if (i >= gpu_data.sizes.size() || gpu_data.sizes[i] <= 0) {
      return;
    }
    const int slot = std::clamp(material_indices[i], 0, max_material);
    Vector<uint2> &ranges = per_mat_ranges[slot];
    const uint32_t offset = gpu_data.offsets[i];
    if (!ranges.is_empty() && offset < per_mat_prev_offset[slot]) {
      per_mat_sorted[slot] = false;
    }
    per_mat_prev_offset[slot] = offset;
    ranges.append(uint2(offset, uint32_t(gpu_data.sizes[i])));
  });

  Vector<SculptBatch> result_batches;
  for (const int slot : IndexRange(mat_slots_num)) {
    Vector<uint2> &ranges = per_mat_ranges[slot];
    if (ranges.is_empty()) {
      continue;
    }
    coalesce_index_ranges(ranges, per_mat_sorted[slot]);
    result_batches.append(SculptBatch{gpu_data.batch, std::move(ranges), slot, slot});
  }
  return result_batches;
}

Vector<SculptBatch> sculpt_batches_get(const Object *ob, SculptBatchFeature features)
{
  Vector<pbvh::AttributeRequest, 16> attrs;

  attrs.append(pbvh::CustomRequest::Position);
  attrs.append(pbvh::CustomRequest::Normal);
  if (features & SCULPT_BATCH_MASK) {
    attrs.append(pbvh::CustomRequest::Mask);
  }
  if (features & SCULPT_BATCH_FACE_SET) {
    attrs.append(pbvh::CustomRequest::FaceSet);
  }

  const Mesh *mesh = BKE_object_get_original_mesh(ob);
  if (features & SCULPT_BATCH_VERTEX_COLOR) {
    if (const char *name = mesh->active_color_attribute) {
      attrs.append(pbvh::GenericRequest(name));
    }
  }

  if (features & SCULPT_BATCH_UV) {
    const StringRef uv_name = mesh->active_uv_map_name();
    if (!uv_name.is_empty()) {
      attrs.append(pbvh::GenericRequest(uv_name));
    }
  }

  return sculpt_batches_get_ex(ob,
                               bool(features & SCULPT_BATCH_WIREFRAME),
                               bool(features & SCULPT_BATCH_WIREFRAME_INTERNAL),
                               bool(features & SCULPT_BATCH_PER_NODE),
                               attrs);
}

Vector<SculptBatch> sculpt_batches_per_material_get(const Object *ob,
                                                    Span<const GPUMaterial *> materials)
{
  BLI_assert(ob->type == OB_MESH);
  const Mesh &mesh = DRW_object_get_data_for_drawing<Mesh>(*ob);

  VectorSet<std::string> draw_attrs;
  DRW_MeshCDMask cd_needed;
  DRW_mesh_get_attributes(*ob, mesh, materials, &draw_attrs, &cd_needed);

  Vector<pbvh::AttributeRequest, 16> attrs;

  attrs.append(pbvh::CustomRequest::Position);
  attrs.append(pbvh::CustomRequest::Normal);

  for (const StringRef name : draw_attrs) {
    attrs.append(pbvh::GenericRequest(name));
  }

  for (const StringRef name : cd_needed.uv) {
    attrs.append(pbvh::GenericRequest(name));
  }

  return sculpt_batches_get_ex(ob, false, false, false, attrs);
}

}  // namespace blender::draw
