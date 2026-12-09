/* SPDX-FileCopyrightText: 2026 Daschi
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup bke
 */

#include <algorithm>

#include "MEM_guardedalloc.h"

#include "DNA_attribute_types.h"
#include "DNA_object_types.h"

#include "BLI_array.hh"
#include "BLI_assert.hh"
#include "BLI_color.hh"
#include "BLI_index_mask.hh"
#include "BLI_math_base.hh"
#include "BLI_math_color.hh"
#include "BLI_math_vector.hh"
#include "BLI_string_utf8.hh"
#include "BLI_string_utils.hh"
#include "BLI_task.hh"

#include "BKE_attribute.h"
#include "BKE_mesh.hh"
#include "BKE_multiresolution.hh"
#include "BKE_object_types.hh"
#include "BKE_paint.hh"
#include "BKE_paint_bvh.hh"
#include "BKE_sculpt_layer.hh"

#include "IMB_imbuf.hh"

#include "DEG_depsgraph_query.hh"

#include "attribute_storage_access.hh"

namespace blender {

namespace bke {

namespace sculpt_layer {

static std::string get_unique_layer_name(const Mesh &mesh,
                                         const StringRef layer_name,
                                         const StringRefNull skip = {})
{
  return BLI_uniquename_cb(
      [&](const StringRef name) {
        for (const SculptLayer &layer : mesh.sculpt_layers_as_span()) {
          if (StringRef(layer.name) == skip) {
            continue;
          }
          if (StringRef(layer.name) == name) {
            return true;
          }
        }
        return false;
      },
      '.',
      layer_name);
}

std::string attr_name_from_layer_name(const StringRef layer_name)
{
  return ".sculpt_layer_" + layer_name;
}

std::string active_layer_attr_name(const Mesh &mesh)
{
  const int index = mesh.active_layer_index;
  BLI_assert(index >= 0 && index < mesh.sculpt_layers_len);
  return attr_name_from_layer_name(mesh.sculpt_layers[index].name);
}

std::string color_attr_name_from_layer_name(const StringRef layer_name)
{
  return ".sculpt_color_layer_" + layer_name;
}

std::string active_layer_color_attr_name(const Mesh &mesh)
{
  const int index = mesh.active_layer_index;
  BLI_assert(index >= 0 && index < mesh.sculpt_layers_len);
  return color_attr_name_from_layer_name(mesh.sculpt_layers[index].name);
}

bool is_color_layer_attr_name(const StringRef attr_name)
{
  return attr_name.startswith(".sculpt_color_layer_");
}

bool mesh_has_visible_layers(const Mesh &base_mesh)
{
  for (const SculptLayer &layer : base_mesh.sculpt_layers_as_span()) {
    if (effective_displacement_weight(layer) != 0.0f || effective_color_weight(layer) != 0.0f) {
      return true;
    }
  }
  return false;
}

bool mesh_has_color_layers(const Mesh &mesh)
{
  for (const SculptLayer &layer : mesh.sculpt_layers_as_span()) {
    if (!layer_colors(mesh, layer.name).is_empty()) {
      return true;
    }
  }
  return false;
}

bool mesh_has_visible_color_layers(const Mesh &mesh)
{
  for (const SculptLayer &layer : mesh.sculpt_layers_as_span()) {
    if (effective_color_weight(layer) != 0.0f && !layer_colors(mesh, layer.name).is_empty()) {
      return true;
    }
  }
  return false;
}

bool ensure_base_color_placeholder(Mesh &mesh)
{
  if (BKE_id_attributes_color_find(&mesh.id, mesh.active_color_attribute)) {
    return false;
  }

  const AttributeOwner owner = AttributeOwner::from_id(&mesh.id);
  const std::string unique_name = BKE_attribute_calc_unique_name(owner, "Color");
  const ColorGeometry4f white(1.0f, 1.0f, 1.0f, 1.0f);
  GList data(CPPType::get<ColorGeometry4f>(),
             GList::SingleData::ForValue(GPointer(&white)),
             mesh.verts_num);
  mesh.attribute_storage.wrap().add(unique_name, bke::AttrDomain::Point, std::move(data));

  BKE_id_attributes_active_color_set(&mesh.id, unique_name);
  BKE_id_attributes_default_color_set(&mesh.id, unique_name);
  return true;
}

std::optional<float4> base_color_single(const Mesh &mesh)
{
  const StringRef name = mesh.active_color_attribute;
  if (name.is_empty()) {
    return std::nullopt;
  }
  const bke::Attribute *attr = mesh.attribute_storage.wrap().lookup(name);
  if (attr == nullptr || attr->storage_type() != GList::StorageType::Single) {
    return std::nullopt;
  }
  const GPointer ptr = std::get<GPointer>(attr->data().values());
  if (attr->data_type() == bke::AttrType::ColorFloat) {
    const ColorGeometry4f &color = *static_cast<const ColorGeometry4f *>(ptr.get());
    return float4(color.r, color.g, color.b, color.a);
  }
  if (attr->data_type() == bke::AttrType::ColorByte) {
    const ColorGeometry4b &color = *static_cast<const ColorGeometry4b *>(ptr.get());
    const ColorGeometry4f linear = color::decode(color);
    return float4(linear.r, linear.g, linear.b, linear.a);
  }
  return std::nullopt;
}

static void add_visible_layers_to_positions(const Mesh &mesh,
                                            const Span<int> verts,
                                            const MutableSpan<float3> positions)
{
  for (const SculptLayer &layer : mesh.sculpt_layers_as_span()) {
    const float weight = effective_displacement_weight(layer);
    if (weight == 0.0f) {
      continue;
    }
    const Span<float3> displacement = layer_displacements(mesh, layer.name);
    if (displacement.is_empty()) {
      continue;
    }
    if (weight == 1.0f) {
      for (const int vert : verts) {
        positions[vert] += displacement[vert];
      }
    }
    else {
      for (const int vert : verts) {
        positions[vert] += displacement[vert] * weight;
      }
    }
  }
}

void apply_layer_displacements(const Mesh &mesh,
                               const Span<int> verts,
                               const MutableSpan<float3> positions)
{
  add_visible_layers_to_positions(mesh, verts, positions);
}

void apply_layer_displacements(const Mesh &mesh,
                               const IndexRange range,
                               const MutableSpan<float3> positions)
{
  for (const SculptLayer &layer : mesh.sculpt_layers_as_span()) {
    const float weight = effective_displacement_weight(layer);
    if (weight == 0.0f) {
      continue;
    }
    const Span<float3> displacement = layer_displacements(mesh, layer.name);
    if (displacement.is_empty()) {
      continue;
    }
    if (weight == 1.0f) {
      for (const int vert : range) {
        positions[vert] += displacement[vert];
      }
    }
    else {
      for (const int vert : range) {
        positions[vert] += displacement[vert] * weight;
      }
    }
  }
}

void evaluate_deform(const Mesh &orig_mesh, Mesh &mesh_deform)
{
  if (!mesh_has_visible_layers(orig_mesh)) {
    return;
  }
  BLI_assert(mesh_deform.verts_num == orig_mesh.verts_num);

  MutableSpan<float3> positions = mesh_deform.vert_positions_for_write();

  threading::parallel_for(IndexRange(mesh_deform.verts_num), 4096, [&](IndexRange range) {
    apply_layer_displacements(orig_mesh, range, positions);
  });

  mesh_deform.tag_positions_changed();
}

static void composite_color_layers_into_attr(const Mesh &mesh,
                                             bke::GSpanAttributeWriter &dst_attr,
                                             const Span<ColorLayerEvalInput> layers)
{
  if (!ELEM(dst_attr.domain, bke::AttrDomain::Point, bke::AttrDomain::Corner)) {
    return;
  }
  const bke::AttrType dst_type = bke::cpp_type_to_attribute_type(dst_attr.span.type());
  const bool is_corner = (dst_attr.domain == bke::AttrDomain::Corner);
  const Span<int> corner_verts = is_corner ? mesh.corner_verts() : Span<int>();
  constexpr int CHUNK_SIZE = 4096;

  auto eval_chunk = [&](const MutableSpan<float4> chunk, const IndexRange range) {
    if (is_corner) {
      eval_color_layers(chunk, corner_verts.slice(range), layers);
    }
    else {
      eval_color_layers(chunk, range, layers);
    }
  };

  if (dst_type == bke::AttrType::ColorFloat) {
    MutableSpan<float4> dst = dst_attr.span.typed<ColorGeometry4f>().cast<float4>();
    threading::parallel_for(dst.index_range(), CHUNK_SIZE, [&](const IndexRange range) {
      eval_chunk(dst.slice(range), range);
    });
  }
  else if (dst_type == bke::AttrType::ColorByte) {
    MutableSpan<ColorGeometry4b> dst = dst_attr.span.typed<ColorGeometry4b>();
    threading::parallel_for(dst.index_range(), CHUNK_SIZE, [&](const IndexRange range) {
      Array<float4, CHUNK_SIZE> scratch_buffer(std::min<int64_t>(CHUNK_SIZE, range.size()));
      for (int64_t offset = 0; offset < range.size(); offset += CHUNK_SIZE) {
        const IndexRange sub_range = range.slice(
            offset, std::min<int64_t>(CHUNK_SIZE, range.size() - offset));
        const MutableSpan<float4> scratch = scratch_buffer.as_mutable_span().take_front(
            sub_range.size());
        for (const int i : sub_range.index_range()) {
          const ColorGeometry4f linear = color::decode(dst[sub_range[i]]);
          scratch[i] = float4(linear.r, linear.g, linear.b, linear.a);
        }
        eval_chunk(scratch, sub_range);
        for (const int i : sub_range.index_range()) {
          const float4 &color = scratch[i];
          dst[sub_range[i]] = color::encode(ColorGeometry4f(color.x, color.y, color.z, color.w));
        }
      }
    });
  }
}

static void evaluate_final_colors(const Mesh &orig_mesh, Mesh &eval_mesh)
{
  const StringRef active_color_name = orig_mesh.active_color_attribute;
  if (active_color_name.is_empty()) {
    return;
  }

  const bool topology_matches = (orig_mesh.verts_num == eval_mesh.verts_num);
  Vector<ColorLayerEvalInput> layers;
  for (const SculptLayer &layer : orig_mesh.sculpt_layers_as_span()) {
    const float weight = effective_color_weight(layer);
    if (weight == 0.0f) {
      continue;
    }
    Span<float4> colors = layer_colors(eval_mesh, layer.name);
    if ((colors.is_empty() || colors.size() != eval_mesh.verts_num) && topology_matches) {
      colors = layer_colors(orig_mesh, layer.name);
    }
    if (colors.is_empty() || colors.size() != eval_mesh.verts_num) {
      continue;
    }
    layers.append({colors, weight, int(layer.color_blend_mode)});
  }
  if (layers.is_empty()) {
    return;
  }

  bke::MutableAttributeAccessor eval_attrs = eval_mesh.attributes_for_write();
  if (!eval_attrs.contains(active_color_name)) {
    const float4 single_col = base_color_single(orig_mesh).value_or(float4(1.0f));
    const ColorGeometry4f init_col(single_col.x, single_col.y, single_col.z, single_col.w);
    eval_attrs.add(active_color_name,
                   bke::AttrDomain::Point,
                   bke::AttrType::ColorFloat,
                   bke::AttributeInitValue(init_col));
  }

  bke::GSpanAttributeWriter dst_attr = eval_attrs.lookup_for_write_span(active_color_name);
  if (!dst_attr) {
    return;
  }

  composite_color_layers_into_attr(eval_mesh, dst_attr, layers.as_span());
  dst_attr.finish();
}

void evaluate_final(const Mesh &orig_mesh, Mesh &eval_mesh)
{
  if (!mesh_has_visible_layers(orig_mesh)) {
    return;
  }

  const bool topology_matches = (orig_mesh.verts_num == eval_mesh.verts_num);
  bool any_disp = false;
  for (const SculptLayer &layer : orig_mesh.sculpt_layers_as_span()) {
    if (effective_displacement_weight(layer) == 0.0f) {
      continue;
    }
    Span<float3> disp = layer_displacements(eval_mesh, layer.name);
    if ((disp.is_empty() || disp.size() != eval_mesh.verts_num) && topology_matches) {
      disp = layer_displacements(orig_mesh, layer.name);
    }
    if (!disp.is_empty()) {
      any_disp = true;
      break;
    }
  }

  if (any_disp) {
    MutableSpan<float3> positions = eval_mesh.vert_positions_for_write();

    threading::parallel_for(IndexRange(eval_mesh.verts_num), 4096, [&](IndexRange range) {
      for (const SculptLayer &layer : orig_mesh.sculpt_layers_as_span()) {
        const float weight = effective_displacement_weight(layer);
        if (weight == 0.0f) {
          continue;
        }

        Span<float3> disp = layer_displacements(eval_mesh, layer.name);
        if ((disp.is_empty() || disp.size() != eval_mesh.verts_num) && topology_matches) {
          disp = layer_displacements(orig_mesh, layer.name);
        }
        if (disp.is_empty()) {
          continue;
        }
        if (weight == 1.0f) {
          for (const int vert : range) {
            positions[vert] += disp[vert];
          }
        }
        else {
          for (const int vert : range) {
            positions[vert] += disp[vert] * weight;
          }
        }
      }
    });

    eval_mesh.tag_positions_changed();
  }

  evaluate_final_colors(orig_mesh, eval_mesh);
}

void calc_eval_positions(const Mesh &mesh, MutableSpan<float3> positions)
{
  BLI_assert(positions.size() == mesh.verts_num);
  positions.copy_from(mesh.vert_positions());
  apply_layer_displacements(mesh, positions.index_range(), positions);
}

static void calc_eval_positions_range(const Mesh &mesh,
                                      const Span<int> verts,
                                      const MutableSpan<float3> positions)
{
  const Span<float3> orig_pos = mesh.vert_positions();
  for (const int v : verts) {
    positions[v] = orig_pos[v];
  }
  add_visible_layers_to_positions(mesh, verts, positions);
}

SculptLayer *active_layer(const Mesh &mesh)
{
  const int index = mesh.active_layer_index;
  if (index == -1) {
    return nullptr;
  }

  BLI_assert(index >= 0 && index < mesh.sculpt_layers_len);
  return &mesh.sculpt_layers[index];
}

Span<float3> layer_displacements(const Mesh &mesh, StringRef layer_name)
{
  const std::string attr_name = attr_name_from_layer_name(layer_name);
  if (mesh.multires == nullptr || mesh.multires->curr_level == 0) {
    return bke::get_span_attribute<float3>(
               mesh.attribute_storage.wrap(), bke::AttrDomain::Point, attr_name, mesh.verts_num)
        .value_or(Span<float3>());
  }
  else {
    return mesh.multires->attribute<float3>(attr_name);
  }
}

MutableSpan<float3> layer_displacements_for_write(Mesh &mesh, StringRef layer_name)
{
  const std::string attr_name = attr_name_from_layer_name(layer_name);
  if (mesh.multires == nullptr || mesh.multires->curr_level == 0) {
    return bke::get_mutable_attribute<float3>(
        mesh.attribute_storage.wrap(), bke::AttrDomain::Point, attr_name, mesh.verts_num);
  }
  else {
    return mesh.multires->attribute_for_write<float3>(attr_name);
  }
}

Span<float3> layer_top_displacements(const Mesh &mesh, StringRef layer_name)
{
  const std::string attr_name = attr_name_from_layer_name(layer_name);
  return mesh.multires->top_attribute<float3>(attr_name);
}

MutableSpan<float3> layer_top_displacements_for_write(Mesh &mesh, StringRef layer_name)
{
  const std::string attr_name = attr_name_from_layer_name(layer_name);
  return mesh.multires->top_attribute_for_write<float3>(attr_name);
}

Span<float3> active_layer_displacements(const Mesh &mesh)
{
  const int index = mesh.active_layer_index;
  BLI_assert(index >= 0 && index < mesh.sculpt_layers_len);

  return layer_displacements(mesh, mesh.sculpt_layers[index].name);
}

MutableSpan<float3> active_layer_displacements_for_write(Mesh &mesh)
{
  BLI_assert(mesh.active_layer_index >= 0 && mesh.active_layer_index < mesh.sculpt_layers_len);

  const std::string attr_name = active_layer_attr_name(mesh);
  if (mesh.multires == nullptr || mesh.multires->curr_level == 0) {
    return bke::get_mutable_attribute<float3>(
        mesh.attribute_storage.wrap(), bke::AttrDomain::Point, attr_name, mesh.verts_num);
  }
  else {
    return mesh.multires->attribute_for_write<float3>(attr_name);
  }
}

Span<float4> layer_colors(const Mesh &mesh, const StringRef layer_name)
{
  const std::string attr_name = color_attr_name_from_layer_name(layer_name);
  if (mesh.multires == nullptr || mesh.multires->curr_level == 0) {
    return bke::get_span_attribute<ColorGeometry4f>(
               mesh.attribute_storage.wrap(), bke::AttrDomain::Point, attr_name, mesh.verts_num)
        .value_or(Span<ColorGeometry4f>())
        .cast<float4>();
  }
  else {
    return mesh.multires->attribute<ColorGeometry4f>(attr_name).cast<float4>();
  }
}

MutableSpan<float4> layer_colors_for_write(Mesh &mesh, const StringRef layer_name)
{
  const std::string attr_name = color_attr_name_from_layer_name(layer_name);
  if (mesh.multires == nullptr || mesh.multires->curr_level == 0) {
    return bke::get_mutable_attribute<ColorGeometry4f>(mesh.attribute_storage.wrap(),
                                                       bke::AttrDomain::Point,
                                                       attr_name,
                                                       mesh.verts_num,
                                                       ColorGeometry4f(0.0f, 0.0f, 0.0f, 0.0f))
        .cast<float4>();
  }
  else {
    return mesh.multires->attribute_for_write<ColorGeometry4f>(attr_name).cast<float4>();
  }
}

Span<float4> layer_top_colors(const Mesh &mesh, const StringRef layer_name)
{
  const std::string attr_name = color_attr_name_from_layer_name(layer_name);
  return mesh.multires->top_attribute<ColorGeometry4f>(attr_name).cast<float4>();
}

MutableSpan<float4> layer_top_colors_for_write(Mesh &mesh, const StringRef layer_name)
{
  const std::string attr_name = color_attr_name_from_layer_name(layer_name);
  return mesh.multires->top_attribute_for_write<ColorGeometry4f>(attr_name).cast<float4>();
}

Span<float4> active_layer_colors(const Mesh &mesh)
{
  const int index = mesh.active_layer_index;
  BLI_assert(index >= 0 && index < mesh.sculpt_layers_len);

  return layer_colors(mesh, mesh.sculpt_layers[index].name);
}

MutableSpan<float4> active_layer_colors_for_write(Mesh &mesh)
{
  const int index = mesh.active_layer_index;
  BLI_assert(index >= 0 && index < mesh.sculpt_layers_len);

  return layer_colors_for_write(mesh, mesh.sculpt_layers[index].name);
}

float effective_displacement_weight(const SculptLayer &layer)
{
  return (layer.is_visible && layer.is_displacement_visible) ?
             layer.opacity * layer.displacement_weight :
             0.0f;
}

float effective_color_weight(const SculptLayer &layer)
{
  return (layer.is_visible && layer.is_color_visible) ? layer.opacity * layer.color_weight : 0.0f;
}

Vector<ColorLayerEvalInput> gather_visible_color_layers(const Mesh &mesh)
{
  Vector<ColorLayerEvalInput> layers;
  for (const SculptLayer &layer : mesh.sculpt_layers_as_span()) {
    const float weight = effective_color_weight(layer);
    if (weight == 0.0f) {
      continue;
    }
    const Span<float4> colors = layer_colors(mesh, layer.name);
    if (colors.is_empty()) {
      continue;
    }
    layers.append({colors, weight, int(layer.color_blend_mode)});
  }
  return layers;
}

void premultiply_colors(const MutableSpan<float4> colors)
{
  for (float4 &color : colors) {
    color = premultiply_color(color);
  }
}

void unpremultiply_and_clamp_colors(const MutableSpan<float4> colors)
{
  for (float4 &color : colors) {
    const float a = math::clamp(color.w, 0.0f, 1.0f);
    const float inv_a = (a > 0.0f) ? (1.0f / a) : 0.0f;
    color = float4(math::clamp(color.x * inv_a, 0.0f, 1.0f),
                   math::clamp(color.y * inv_a, 0.0f, 1.0f),
                   math::clamp(color.z * inv_a, 0.0f, 1.0f),
                   a);
  }
}

void clamp_premultiplied_colors(const MutableSpan<float4> colors)
{
  threading::parallel_for(colors.index_range(), 8192, [&](const IndexRange range) {
    for (const int i : range) {
      float4 &color = colors[i];
      color.w = math::clamp(color.w, 0.0f, 1.0f);
      const float3 clamped_rgb = math::clamp(color.xyz(), float3(0.0f), float3(color.w));
      color = float4(clamped_rgb, color.w);
    }
  });
}

template<typename GetSrcFn>
static void blend_color_layer_impl(const MutableSpan<float4> dst,
                                   const GetSrcFn &get_src,
                                   const float weight,
                                   const int blend_mode)
{
  if (weight <= 0.0f || dst.is_empty()) {
    return;
  }

  auto blend_unpremultiplied = [&](auto &&rgb_op) {
    for (const int i : dst.index_range()) {
      const float4 raw_s = get_src(i);
      if (raw_s.w <= 0.0f) {
        continue;
      }
      const float4 d = dst[i];
      if (d.w <= 0.0f) {
        continue;
      }
      const float as = raw_s.w * weight;
      const float3 cb = d.xyz() * (1.0f / d.w);
      const float3 cs = raw_s.xyz() * (1.0f / raw_s.w);
      const float3 blended = rgb_op(cb, cs);
      dst[i] = float4((1.0f - as) * d.xyz() + (d.w * as) * blended, d.w);
    }
  };

  auto blend_separable = [&](auto &&channel_op) {
    blend_unpremultiplied([&](const float3 &cb, const float3 &cs) {
      return float3(channel_op(cb.x, cs.x), channel_op(cb.y, cs.y), channel_op(cb.z, cs.z));
    });
  };

  auto blend_hsv = [&](auto &&hsv_op) {
    blend_unpremultiplied([&](const float3 &cb, const float3 &cs) {
      float3 hsv1, hsv2, rgb;
      rgb_to_hsv_v(cb, hsv1);
      rgb_to_hsv_v(cs, hsv2);
      hsv_op(hsv1, hsv2);
      hsv_to_rgb_v(hsv1, rgb);
      return rgb;
    });
  };

  switch (IMB_BlendMode(blend_mode)) {
    case IMB_BLEND_MIX:
      for (const int i : dst.index_range()) {
        const float4 s = get_src(i) * weight;
        const float mt = 1.0f - s.w;
        dst[i] = dst[i] * mt + s;
      }
      break;
    case IMB_BLEND_ADD:
      for (const int i : dst.index_range()) {
        const float4 s = get_src(i) * weight;
        const float4 d = dst[i];
        dst[i] = float4(d.x + s.x * d.w, d.y + s.y * d.w, d.z + s.z * d.w, d.w);
      }
      break;
    case IMB_BLEND_SUB:
      for (const int i : dst.index_range()) {
        const float4 s = get_src(i) * weight;
        const float4 d = dst[i];
        dst[i] = float4(math::max(d.x - s.x * d.w, 0.0f),
                        math::max(d.y - s.y * d.w, 0.0f),
                        math::max(d.z - s.z * d.w, 0.0f),
                        d.w);
      }
      break;
    case IMB_BLEND_MUL:
      for (const int i : dst.index_range()) {
        const float4 s = get_src(i) * weight;
        const float4 d = dst[i];
        const float mt = 1.0f - s.w;
        dst[i] = float4(d.x * (mt + s.x), d.y * (mt + s.y), d.z * (mt + s.z), d.w);
      }
      break;
    case IMB_BLEND_SCREEN:
      for (const int i : dst.index_range()) {
        const float4 s = get_src(i) * weight;
        const float4 d = dst[i];
        dst[i] = float4(d.x + d.w * s.x - d.x * s.x,
                        d.y + d.w * s.y - d.y * s.y,
                        d.z + d.w * s.z - d.z * s.z,
                        d.w);
      }
      break;
    case IMB_BLEND_LIGHTEN:
      for (const int i : dst.index_range()) {
        const float4 s = get_src(i) * weight;
        const float4 d = dst[i];
        const float as = s.w;
        const float mt = 1.0f - as;
        dst[i] = float4(mt * d.x + math::max(as * d.x, d.w * s.x),
                        mt * d.y + math::max(as * d.y, d.w * s.y),
                        mt * d.z + math::max(as * d.z, d.w * s.z),
                        d.w);
      }
      break;
    case IMB_BLEND_DARKEN:
      for (const int i : dst.index_range()) {
        const float4 s = get_src(i) * weight;
        const float4 d = dst[i];
        const float as = s.w;
        const float mt = 1.0f - as;
        dst[i] = float4(mt * d.x + math::min(as * d.x, d.w * s.x),
                        mt * d.y + math::min(as * d.y, d.w * s.y),
                        mt * d.z + math::min(as * d.z, d.w * s.z),
                        d.w);
      }
      break;
    case IMB_BLEND_DIFFERENCE:
      for (const int i : dst.index_range()) {
        const float4 s = get_src(i) * weight;
        const float4 d = dst[i];
        const float as = s.w;
        const float mt = 1.0f - as;
        dst[i] = float4(mt * d.x + math::abs(as * d.x - d.w * s.x),
                        mt * d.y + math::abs(as * d.y - d.w * s.y),
                        mt * d.z + math::abs(as * d.z - d.w * s.z),
                        d.w);
      }
      break;
    case IMB_BLEND_EXCLUSION:
      for (const int i : dst.index_range()) {
        const float4 s = get_src(i) * weight;
        const float4 d = dst[i];
        dst[i] = float4(d.x + d.w * s.x - 2.0f * d.x * s.x,
                        d.y + d.w * s.y - 2.0f * d.y * s.y,
                        d.z + d.w * s.z - 2.0f * d.z * s.z,
                        d.w);
      }
      break;
    case IMB_BLEND_LINEARBURN:
      for (const int i : dst.index_range()) {
        const float4 s = get_src(i) * weight;
        const float4 d = dst[i];
        const float as = s.w;
        const float mt = 1.0f - as;
        const float ab_as = d.w * as;
        dst[i] = float4(mt * d.x + math::max(as * d.x + d.w * s.x - ab_as, 0.0f),
                        mt * d.y + math::max(as * d.y + d.w * s.y - ab_as, 0.0f),
                        mt * d.z + math::max(as * d.z + d.w * s.z - ab_as, 0.0f),
                        d.w);
      }
      break;
    case IMB_BLEND_LINEARLIGHT:
      for (const int i : dst.index_range()) {
        const float4 s = get_src(i) * weight;
        const float4 d = dst[i];
        const float as = s.w;
        const float mt = 1.0f - as;
        const float ab_as = d.w * as;
        dst[i] = float4(mt * d.x + math::clamp(as * d.x + 2.0f * d.w * s.x - ab_as, 0.0f, ab_as),
                        mt * d.y + math::clamp(as * d.y + 2.0f * d.w * s.y - ab_as, 0.0f, ab_as),
                        mt * d.z + math::clamp(as * d.z + 2.0f * d.w * s.z - ab_as, 0.0f, ab_as),
                        d.w);
      }
      break;
    case IMB_BLEND_OVERLAY:
      blend_separable([](const float b, const float s) {
        return (b > 0.5f) ? (1.0f - (1.0f - 2.0f * (b - 0.5f)) * (1.0f - s)) : (2.0f * b * s);
      });
      break;
    case IMB_BLEND_HARDLIGHT:
      blend_separable([](const float b, const float s) {
        return (s > 0.5f) ? (1.0f - (1.0f - 2.0f * (s - 0.5f)) * (1.0f - b)) : (2.0f * s * b);
      });
      break;
    case IMB_BLEND_SOFTLIGHT:
      blend_separable([](const float b, const float s) {
        const float screen = 1.0f - (1.0f - b) * (1.0f - s);
        return ((1.0f - b) * s + screen) * b;
      });
      break;
    case IMB_BLEND_PINLIGHT:
      blend_separable([](const float b, const float s) {
        return (s > 0.5f) ? math::max(2.0f * (s - 0.5f), b) : math::min(2.0f * s, b);
      });
      break;
    case IMB_BLEND_COLORBURN:
      blend_separable([](const float b, const float s) {
        return (s <= 0.0f) ? 0.0f : math::max(1.0f - (1.0f - b) / s, 0.0f);
      });
      break;
    case IMB_BLEND_COLORDODGE:
      blend_separable([](const float b, const float s) {
        return (s >= 1.0f) ? 1.0f : math::min(b / (1.0f - s), 1.0f);
      });
      break;
    case IMB_BLEND_VIVIDLIGHT:
      blend_separable([](const float b, const float s) {
        if (s >= 1.0f) {
          return (b == 0.0f) ? 0.5f : 1.0f;
        }
        if (s <= 0.0f) {
          return (b == 1.0f) ? 0.5f : 0.0f;
        }
        return (s > 0.5f) ? math::min(b / (2.0f * (1.0f - s)), 1.0f) :
                            math::max(1.0f - (1.0f - b) / (2.0f * s), 0.0f);
      });
      break;
    case IMB_BLEND_HUE:
      blend_hsv([](float3 &b, const float3 &s) { b.x = s.x; });
      break;
    case IMB_BLEND_SATURATION:
      blend_hsv([](float3 &b, const float3 &s) {
        if (b.y > 0.0005f) {
          b.y = s.y;
        }
      });
      break;
    case IMB_BLEND_COLOR:
      blend_hsv([](float3 &b, const float3 &s) {
        b.x = s.x;
        b.y = s.y;
      });
      break;
    case IMB_BLEND_LUMINOSITY:
      blend_hsv([](float3 &b, const float3 &s) { b.z = s.z; });
      break;
    default:
      break;
  }
}

void blend_color_layer(const MutableSpan<float4> dst,
                       const Span<float4> src,
                       const float weight,
                       const int blend_mode)
{
  BLI_assert(dst.size() == src.size());
  blend_color_layer_impl(dst, [&](const int i) { return src[i]; }, weight, blend_mode);
}

void blend_color_layer(const MutableSpan<float4> dst,
                       const Span<float4> src,
                       const Span<int> indices,
                       const float weight,
                       const int blend_mode)
{
  BLI_assert(dst.size() == indices.size());
  blend_color_layer_impl(dst, [&](const int i) { return src[indices[i]]; }, weight, blend_mode);
}

void composite_color_layers(const MutableSpan<float4> dst,
                            const IndexRange range,
                            const Span<ColorLayerEvalInput> layers)
{
  for (const ColorLayerEvalInput &layer : layers) {
    blend_color_layer(dst, layer.colors.slice(range), layer.weight, layer.blend_mode);
  }
}

void composite_color_layers(const MutableSpan<float4> dst,
                            const Span<int> indices,
                            const Span<ColorLayerEvalInput> layers)
{
  for (const ColorLayerEvalInput &layer : layers) {
    blend_color_layer(dst, layer.colors, indices, layer.weight, layer.blend_mode);
  }
}

void eval_color_layers(const MutableSpan<float4> colors,
                       const IndexRange range,
                       const Span<ColorLayerEvalInput> layers)
{
  premultiply_colors(colors);
  composite_color_layers(colors, range, layers);
  unpremultiply_and_clamp_colors(colors);
}

void eval_color_layers(const MutableSpan<float4> colors,
                       const Span<int> indices,
                       const Span<ColorLayerEvalInput> layers)
{
  premultiply_colors(colors);
  composite_color_layers(colors, indices, layers);
  unpremultiply_and_clamp_colors(colors);
}

float4 composite_color_at_vert(const float4 &base_color,
                               const int vert,
                               const Span<ColorLayerEvalInput> layers)
{
  float4 color = base_color;
  eval_color_layers(MutableSpan<float4>(&color, 1), Span<int>(&vert, 1), layers);
  return color;
}

void combine_displacements(const float src_weight,
                           const float dst_weight,
                           const Span<float3> src,
                           const MutableSpan<float3> dst)
{
  if (dst.is_empty()) {
    return;
  }
  BLI_assert(src.is_empty() || src.size() == dst.size());

  if (src.is_empty() || src_weight == 0.0f) {
    if (dst_weight == 1.0f) {
      return;
    }
    threading::parallel_for(dst.index_range(), 4096, [&](const IndexRange range) {
      for (const int i : range) {
        dst[i] *= dst_weight;
      }
    });
    return;
  }
  threading::parallel_for(dst.index_range(), 4096, [&](const IndexRange range) {
    for (const int i : range) {
      dst[i] = dst[i] * dst_weight + src[i] * src_weight;
    }
  });
}

void combine_colors(const float src_weight,
                    const float dst_weight,
                    const int src_blend_mode,
                    const Span<float4> src,
                    const MutableSpan<float4> dst)
{
  if (dst.is_empty()) {
    return;
  }
  BLI_assert(src.is_empty() || src.size() == dst.size());

  threading::parallel_for(dst.index_range(), 4096, [&](const IndexRange range) {
    MutableSpan<float4> dst_slice = dst.slice(range);
    if (dst_weight != 1.0f) {
      for (float4 &color : dst_slice) {
        color *= dst_weight;
      }
    }
    if (!src.is_empty() && src_weight != 0.0f) {
      blend_color_layer(dst_slice, src.slice(range), src_weight, src_blend_mode);
    }
  });
}

static void copy_layer_attributes(Mesh &mesh, const StringRef src_name, const StringRef dst_name)
{
  const Span<float3> src = layer_displacements(mesh, src_name);
  if (!src.is_empty()) {
    layer_displacements_for_write(mesh, dst_name).copy_from(src);
  }
  const Span<float4> src_colors = layer_colors(mesh, src_name);
  if (!src_colors.is_empty()) {
    layer_colors_for_write(mesh, dst_name).copy_from(src_colors);
  }
  if (mesh.multires != nullptr && mesh.multires->curr_level != mesh.multires->top_level) {
    const Span<float3> top_src = layer_top_displacements(mesh, src_name);
    if (!top_src.is_empty()) {
      layer_top_displacements_for_write(mesh, dst_name).copy_from(top_src);
    }
    const Span<float4> top_src_colors = layer_top_colors(mesh, src_name);
    if (!top_src_colors.is_empty()) {
      layer_top_colors_for_write(mesh, dst_name).copy_from(top_src_colors);
    }
  }
}

static void resize_sculpt_layers(Mesh &mesh, const int new_len)
{
  SculptLayer *new_layers = MEM_new_array_uninitialized<SculptLayer>(new_len, __func__);
  const int copy_count = std::min(mesh.sculpt_layers_len, new_len);
  if (copy_count > 0 && mesh.sculpt_layers != nullptr) {
    std::copy_n(mesh.sculpt_layers, copy_count, new_layers);
  }
  MEM_SAFE_DELETE(mesh.sculpt_layers);
  mesh.sculpt_layers = new_layers;
}

void duplicate_active_layer(Mesh &mesh)
{
  const int src_index = mesh.active_layer_index;
  BLI_assert(src_index >= 0 && src_index < mesh.sculpt_layers_len);

  const std::string unique_name = get_unique_layer_name(
      mesh, std::string(mesh.sculpt_layers[src_index].name));

  const int new_len = mesh.sculpt_layers_len + 1;
  resize_sculpt_layers(mesh, new_len);

  for (int i = mesh.sculpt_layers_len - 1; i > src_index; --i) {
    mesh.sculpt_layers[i + 1] = mesh.sculpt_layers[i];
  }

  SculptLayer &copy = mesh.sculpt_layers[src_index + 1];
  copy = mesh.sculpt_layers[src_index];
  STRNCPY_UTF8(copy.name, unique_name.c_str());
  mesh.sculpt_layers_len = new_len;
  mesh.active_layer_index = src_index + 1;

  copy_layer_attributes(mesh, mesh.sculpt_layers[src_index].name, copy.name);
}

void apply_displacement(const Span<float3> disp,
                        const float weight,
                        const MutableSpan<float3> base)
{
  if (weight == 0.0f || disp.is_empty()) {
    return;
  }
  BLI_assert(disp.size() == base.size());

  threading::parallel_for(base.index_range(), 4096, [&](const IndexRange range) {
    for (const int i : range) {
      base[i] += weight * disp[i];
    }
  });
}

void apply_color_to_base(const Span<float4> src,
                         const float weight,
                         const int blend_mode,
                         const MutableSpan<float4> base)
{
  if (weight == 0.0f || src.is_empty()) {
    return;
  }
  BLI_assert(src.size() == base.size());

  threading::parallel_for(base.index_range(), 4096, [&](const IndexRange range) {
    MutableSpan<float4> chunk = base.slice(range);
    premultiply_colors(chunk);
    blend_color_layer(chunk, src.slice(range), weight, blend_mode);
    unpremultiply_and_clamp_colors(chunk);
  });
}

static void apply_color_to_base(Mesh &mesh,
                                const Span<float4> src,
                                const float weight,
                                const int blend_mode)
{
  if (weight == 0.0f || src.is_empty()) {
    return;
  }
  ensure_base_color_placeholder(mesh);
  const StringRef active_color_name = mesh.active_color_attribute;
  if (active_color_name.is_empty()) {
    return;
  }

  bke::GSpanAttributeWriter dst_attr = mesh.attributes_for_write().lookup_for_write_span(
      active_color_name);
  if (!dst_attr) {
    return;
  }

  const ColorLayerEvalInput layer{src, weight, blend_mode};
  composite_color_layers_into_attr(mesh, dst_attr, Span<ColorLayerEvalInput>(&layer, 1));
  dst_attr.finish();
}

void merge_active_layer_to_base(Mesh &mesh)
{
  const int index = mesh.active_layer_index;
  BLI_assert(index >= 0 && index < mesh.sculpt_layers_len);

  const SculptLayer &src = mesh.sculpt_layers[index];
  const float disp_weight = effective_displacement_weight(src);
  const float color_weight = effective_color_weight(src);
  const int blend_mode = int(src.color_blend_mode);
  const int curr_lvl = mesh.multires == nullptr ? 0 : mesh.multires->curr_level;

  if (disp_weight != 0.0f) {
    const Span<float3> disp = layer_displacements(mesh, src.name);
    if (!disp.is_empty()) {
      const MutableSpan<float3> base = curr_lvl == 0 ? mesh.vert_positions_for_write() :
                                                       mesh.multires->base_positions_for_write();
      apply_displacement(disp, disp_weight, base);
    }

    if (mesh.multires && mesh.multires->curr_level < mesh.multires->top_level) {
      const Span<float3> top_disp = layer_top_displacements(mesh, src.name);
      if (!top_disp.is_empty()) {
        apply_displacement(top_disp, disp_weight, mesh.multires->top_base_positions_for_write());
      }
    }

    mesh.tag_positions_changed();
  }

  if (color_weight != 0.0f) {
    const Span<float4> colors = layer_colors(mesh, src.name);
    const float4 single_base_color = base_color_single(mesh).value_or(float4(1.0f));
    if (!colors.is_empty()) {
      if (curr_lvl == 0) {
        apply_color_to_base(mesh, colors, color_weight, blend_mode);
      }
      else {
        if (mesh.multires->colors().is_empty()) {
          mesh.multires->colors_for_write().fill(single_base_color);
        }
        apply_color_to_base(colors, color_weight, blend_mode, mesh.multires->colors_for_write());
      }
    }

    if (mesh.multires && mesh.multires->curr_level < mesh.multires->top_level) {
      const Span<float4> top_colors = layer_top_colors(mesh, src.name);
      if (!top_colors.is_empty()) {
        if (mesh.multires->top_colors().is_empty()) {
          mesh.multires->top_colors_for_write().fill(single_base_color);
        }
        apply_color_to_base(
            top_colors, color_weight, blend_mode, mesh.multires->top_colors_for_write());
      }
    }
  }

  remove_active_layer(mesh);
  mesh.active_layer_index = -1;
}

void merge_active_layer_down(Mesh &mesh)
{
  const int index = mesh.active_layer_index;
  BLI_assert(index >= 0 && index < mesh.sculpt_layers_len);
  if (index == 0) {
    merge_active_layer_to_base(mesh);
    return;
  }
  const SculptLayer &src_layer = mesh.sculpt_layers[index];
  SculptLayer &dst_layer = mesh.sculpt_layers[index - 1];

  const float src_disp_weight = effective_displacement_weight(src_layer);
  const float dst_disp_weight = effective_displacement_weight(dst_layer);
  const float src_color_weight = effective_color_weight(src_layer);
  const float dst_color_weight = effective_color_weight(dst_layer);
  const int src_blend_mode = int(src_layer.color_blend_mode);
  const StringRef src_name = src_layer.name;
  const StringRef dst_name = dst_layer.name;

  const Span<float3> src_disp = layer_displacements(mesh, src_name);
  const Span<float3> dst_disp = layer_displacements(mesh, dst_name);
  if (!src_disp.is_empty() || !dst_disp.is_empty()) {
    combine_displacements(
        src_disp_weight, dst_disp_weight, src_disp, layer_displacements_for_write(mesh, dst_name));
  }

  auto merge_color_spans =
      [&](const Span<float4> src_colors, const Span<float4> dst_colors, auto &&get_dst_mut) {
        const bool dst_had_colors = !dst_colors.is_empty();
        if (src_colors.is_empty() && !dst_had_colors) {
          return false;
        }
        MutableSpan<float4> dst_mut = get_dst_mut();
        if (!dst_had_colors) {
          threading::parallel_for(dst_mut.index_range(), 4096, [&](const IndexRange range) {
            for (const int i : range) {
              dst_mut[i] = src_colors[i] * src_color_weight;
            }
          });
          return true;
        }
        combine_colors(src_color_weight, dst_color_weight, src_blend_mode, src_colors, dst_mut);
        return false;
      };

  if (merge_color_spans(layer_colors(mesh, src_name),
                        layer_colors(mesh, dst_name),
                        [&]() { return layer_colors_for_write(mesh, dst_name); }))
  {
    dst_layer.color_blend_mode = src_layer.color_blend_mode;
  }

  if (mesh.multires != nullptr && mesh.multires->curr_level != mesh.multires->top_level) {
    const Span<float3> top_src = layer_top_displacements(mesh, src_name);
    const Span<float3> top_dst = layer_top_displacements(mesh, dst_name);
    if (!top_src.is_empty() || !top_dst.is_empty()) {
      combine_displacements(src_disp_weight,
                            dst_disp_weight,
                            top_src,
                            layer_top_displacements_for_write(mesh, dst_name));
    }

    merge_color_spans(layer_top_colors(mesh, src_name), layer_top_colors(mesh, dst_name), [&]() {
      return layer_top_colors_for_write(mesh, dst_name);
    });
  }

  dst_layer.opacity = 1.0f;
  dst_layer.displacement_weight = 1.0f;
  dst_layer.color_weight = 1.0f;
  dst_layer.is_visible = true;
  dst_layer.is_displacement_visible = true;
  dst_layer.is_color_visible = true;

  mesh.active_layer_index = index;
  remove_active_layer(mesh);
  mesh.active_layer_index = index - 1;
}

void add_layer(Mesh &mesh, const StringRef layer_name)
{
  const int new_len = mesh.sculpt_layers_len + 1;
  resize_sculpt_layers(mesh, new_len);

  std::string unique_name = get_unique_layer_name(mesh, layer_name);

  SculptLayer &layer = mesh.sculpt_layers[mesh.sculpt_layers_len];
  layer = {};
  STRNCPY_UTF8(layer.name, unique_name.c_str());
  layer.opacity = 1.0f;
  layer.displacement_weight = 1.0f;
  layer.color_weight = 1.0f;
  layer.is_visible = true;
  layer.is_displacement_visible = true;
  layer.is_color_visible = true;
  layer.color_blend_mode = IMB_BLEND_MIX;

  mesh.sculpt_layers_len = new_len;
  mesh.active_layer_index = new_len - 1;
}

void remove_active_layer(Mesh &mesh)
{
  const int index = mesh.active_layer_index;
  const std::string name = active_layer_attr_name(mesh);
  const std::string color_name = active_layer_color_attr_name(mesh);

  mesh.attributes_for_write().remove(name);
  mesh.attributes_for_write().remove(color_name);
  if (mesh.multires) {
    mesh.multires->curr_attribute_storage.wrap().remove(name);
    mesh.multires->top_attribute_storage.wrap().remove(name);
    mesh.multires->curr_attribute_storage.wrap().remove(color_name);
    mesh.multires->top_attribute_storage.wrap().remove(color_name);
    if (mesh.multires->runtime) {
      mesh.multires->runtime->curr_dirty_layers.remove(name);
      mesh.multires->runtime->curr_dirty_layers.remove(color_name);
    }
  }

  const int new_len = mesh.sculpt_layers_len - 1;
  for (int i = index; i < new_len; i++) {
    mesh.sculpt_layers[i] = mesh.sculpt_layers[i + 1];
  }
  mesh.sculpt_layers_len = new_len;

  if (new_len == 0) {
    MEM_SAFE_DELETE(mesh.sculpt_layers);
    mesh.active_layer_index = -1;
  }
  else {
    resize_sculpt_layers(mesh, new_len);
    mesh.active_layer_index = std::min(index, new_len - 1);
  }
}

static void rename_attr_across_storages(Mesh &mesh,
                                        const StringRef old_attr_name,
                                        const StringRef new_attr_name)
{
  bke::AttributeStorage &base_storage = mesh.attribute_storage.wrap();
  if (base_storage.lookup(old_attr_name) != nullptr) {
    base_storage.rename(old_attr_name, new_attr_name);
  }
  if (mesh.multires) {
    bke::AttributeStorage &curr_storage = mesh.multires->curr_attribute_storage.wrap();
    if (curr_storage.lookup(old_attr_name) != nullptr) {
      curr_storage.rename(old_attr_name, new_attr_name);
    }
    bke::AttributeStorage &top_storage = mesh.multires->top_attribute_storage.wrap();
    if (top_storage.lookup(old_attr_name) != nullptr) {
      top_storage.rename(old_attr_name, new_attr_name);
    }
    if (mesh.multires->runtime) {
      if (mesh.multires->runtime->curr_dirty_layers.remove(old_attr_name)) {
        mesh.multires->runtime->curr_dirty_layers.add(std::string(new_attr_name));
      }
    }
  }
}

void rename_layer(Mesh &mesh, SculptLayer &layer, const StringRef new_name)
{
  const std::string old_attr_name = attr_name_from_layer_name(layer.name);
  const std::string old_color_attr_name = color_attr_name_from_layer_name(layer.name);
  const std::string new_name_unique = get_unique_layer_name(mesh, new_name, layer.name);
  const std::string new_attr_name = attr_name_from_layer_name(new_name_unique);
  const std::string new_color_attr_name = color_attr_name_from_layer_name(new_name_unique);

  rename_attr_across_storages(mesh, old_attr_name, new_attr_name);
  rename_attr_across_storages(mesh, old_color_attr_name, new_color_attr_name);

  STRNCPY_UTF8(layer.name, new_name_unique.c_str());
}

bool is_layers_only_eval(const Object &object)
{
  if ((object.mode & OB_MODE_SCULPT) == 0) {
    return false;
  }
  const SculptSession *ss = object.runtime->sculpt_session;
  return ss != nullptr && ss->bm == nullptr && ss->layers_only_eval && !ss->layers_cos.is_empty();
}

bool can_use_fast_path_update(const Object &object)
{
  const Mesh &mesh = *id_cast<const Mesh *>(object.data);
  const SculptSession *ss = object.runtime->sculpt_session;
  if (ss == nullptr) {
    return false;
  }
  if (ss->bm != nullptr) {
    return false;
  }
  const bke::pbvh::Tree *pbvh = bke::object::pbvh_get(object);
  if (pbvh == nullptr || !ELEM(pbvh->type(), bke::pbvh::Type::Mesh, bke::pbvh::Type::Multires)) {
    return false;
  }

  if (mesh.multires == nullptr || mesh.multires->curr_level == 0) {
    if (ss->shapekey_active != nullptr || ss->deform_modifiers_active) {
      return false;
    }
  }
  return true;
}

template<typename T, typename Predicate>
static Vector<int> calc_non_zero_leaf_nodes(const bke::pbvh::Tree &pbvh,
                                            const Span<T> data,
                                            const int grid_size,
                                            Predicate &&is_non_zero)
{
  if (data.is_empty()) {
    return {};
  }
  Vector<int> non_zero_nodes;
  switch (pbvh.type()) {
    case bke::pbvh::Type::Mesh: {
      const Span<bke::pbvh::MeshNode> nodes = pbvh.nodes<bke::pbvh::MeshNode>();
      Array<bool> dirty(nodes.size(), false);
      threading::parallel_for(nodes.index_range(), 8, [&](const IndexRange range) {
        for (const int i : range) {
          for (const int v : nodes[i].verts()) {
            if (is_non_zero(data[v])) {
              dirty[i] = true;
              break;
            }
          }
        }
      });
      for (const int i : nodes.index_range()) {
        if (dirty[i]) {
          non_zero_nodes.append(i);
        }
      }
      break;
    }
    case bke::pbvh::Type::Multires: {
      const Span<bke::pbvh::MultiresNode> nodes = pbvh.nodes<bke::pbvh::MultiresNode>();
      Array<bool> dirty(nodes.size(), false);
      threading::parallel_for(nodes.index_range(), 8, [&](const IndexRange range) {
        for (const int i : range) {
          const IndexRange node_range = nodes[i].range(grid_size);
          for (const T &val : data.slice(node_range)) {
            if (is_non_zero(val)) {
              dirty[i] = true;
              break;
            }
          }
        }
      });
      for (const int i : nodes.index_range()) {
        if (dirty[i]) {
          non_zero_nodes.append(i);
        }
      }
      break;
    }
    case bke::pbvh::Type::Grids:
    case bke::pbvh::Type::BMesh: {
      BLI_assert_unreachable();
      break;
    }
  }
  return non_zero_nodes;
}

static Span<int> get_or_calc_layer_non_zero_nodes(bke::pbvh::Tree &pbvh,
                                                  const StringRef layer_name,
                                                  const Span<float3> displacements,
                                                  const int grid_size)
{
  return pbvh.layer_non_zero_nodes_ensure(layer_name, [&]() {
    return calc_non_zero_leaf_nodes(
        pbvh, displacements, grid_size, [](const float3 &d) { return d != float3(0.0f); });
  });
}

static void calc_positions_masked(const Mesh &mesh,
                                  const MutableSpan<float3> positions,
                                  const Span<bke::pbvh::MeshNode> nodes,
                                  const IndexMask &node_mask)
{
  node_mask.foreach_index(
      [&](const int i) { calc_eval_positions_range(mesh, nodes[i].verts(), positions); },
      exec_mode::grain_size(1));
}

bool update_eval_positions(Object &object, Depsgraph &depsgraph, const SculptLayer &changed_layer)
{
  Mesh &mesh = *id_cast<Mesh *>(object.data);
  if (!can_use_fast_path_update(object)) {
    return false;
  }

  bke::pbvh::Tree &pbvh = *bke::object::pbvh_get(object);
  const Span<float3> changed_disp = layer_displacements(mesh, changed_layer.name);
  const int grid_size = (pbvh.type() == bke::pbvh::Type::Multires) ? mesh.multires->grid_size() :
                                                                     0;

  const Span<int> non_zero_nodes = get_or_calc_layer_non_zero_nodes(
      pbvh, changed_layer.name, changed_disp, grid_size);
  if (non_zero_nodes.is_empty()) {
    return true;
  }

  IndexMaskMemory memory;
  const IndexMask node_mask = IndexMask::from_indices<int>(non_zero_nodes, memory);

  switch (pbvh.type()) {
    case bke::pbvh::Type::Mesh: {
      const Span<bke::pbvh::MeshNode> nodes = pbvh.nodes<bke::pbvh::MeshNode>();

      if (is_layers_only_eval(object)) {
        SculptSession &ss = *object.runtime->sculpt_session;
        BLI_assert(ss.layers_cos.size() == mesh.verts_num);
        calc_positions_masked(mesh, ss.layers_cos.as_mutable_span(), nodes, node_mask);
        break;
      }

      MutableSpan<float3> eval_pos = bke::pbvh::vert_positions_eval_for_write(depsgraph, object);
      calc_positions_masked(mesh, eval_pos, nodes, node_mask);
      break;
    }
    case bke::pbvh::Type::Multires: {
      const Span<bke::pbvh::MultiresNode> nodes = pbvh.nodes<bke::pbvh::MultiresNode>();
      const Span<float3> base_positions = mesh.multires->base_positions();
      node_mask.foreach_index(
          [&](const int i) {
            mesh.multires->runtime->calc_eval_positions(
                mesh, base_positions, nodes[i].range(grid_size));
          },
          exec_mode::grain_size(1));
      break;
    }
    case bke::pbvh::Type::Grids:
    case bke::pbvh::Type::BMesh: {
      BLI_assert_unreachable();
      return false;
    }
  }

  pbvh.tag_positions_changed(node_mask, true);
  pbvh.update_bounds(depsgraph, object);
  bke::pbvh::store_bounds_orig(pbvh);
  return true;
}

bool update_eval_colors(Object &object, const SculptLayer &changed_layer)
{
  Mesh &mesh = *id_cast<Mesh *>(object.data);
  if (!can_use_fast_path_update(object)) {
    return false;
  }
  if (StringRef(mesh.active_color_attribute).is_empty()) {
    return true;
  }

  const Span<float4> changed_colors = layer_colors(mesh, changed_layer.name);
  if (changed_colors.is_empty()) {
    return true;
  }

  bke::pbvh::Tree &pbvh = *bke::object::pbvh_get(object);
  const int grid_size = (pbvh.type() == bke::pbvh::Type::Multires) ? mesh.multires->grid_size() :
                                                                     0;
  const std::string cache_key = color_attr_name_from_layer_name(changed_layer.name);
  const Span<int> non_zero_nodes = pbvh.layer_non_zero_nodes_ensure(cache_key, [&]() {
    return calc_non_zero_leaf_nodes(
        pbvh, changed_colors, grid_size, [](const float4 &color) { return color.w != 0.0f; });
  });

  if (non_zero_nodes.is_empty()) {
    return true;
  }

  IndexMaskMemory memory;
  const IndexMask node_mask = IndexMask::from_indices<int>(non_zero_nodes, memory);
  pbvh.tag_attribute_changed(node_mask, mesh.active_color_attribute);
  return true;
}

void clear_layer_non_zero_nodes_cache(Object &object)
{
  if (bke::pbvh::Tree *pbvh = bke::object::pbvh_get(object)) {
    pbvh->clear_layer_non_zero_nodes_cache();
  }
  const Mesh &mesh = *id_cast<const Mesh *>(object.data);
  if (mesh.multires != nullptr && mesh.multires->runtime && mesh.multires->runtime->coarse_view) {
    mesh.multires->runtime->coarse_view->colors_dirty = true;
  }
}

}  // namespace sculpt_layer

}  // namespace bke

}  // namespace blender
