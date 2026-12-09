/* SPDX-FileCopyrightText: 2026 Daschi
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include <optional>

#include "DNA_mesh_types.h"
#include "DNA_meshdata_types.h"

#include "BKE_attribute.hh"

#include "BLI_index_mask.hh"
#include "BLI_span.hh"
#include "BLI_vector.hh"

namespace blender {

struct Depsgraph;
struct Object;

namespace bke::pbvh {
class Tree;
}

namespace bke {

namespace sculpt_layer {

struct ColorLayerEvalInput {
  Span<float4> colors;
  float weight;
  int blend_mode;
};

std::string attr_name_from_layer_name(const StringRef layer_name);

std::string active_layer_attr_name(const Mesh &mesh);

std::string color_attr_name_from_layer_name(const StringRef layer_name);

std::string active_layer_color_attr_name(const Mesh &mesh);

bool is_color_layer_attr_name(const StringRef attr_name);

bool mesh_has_visible_layers(const Mesh &base_mesh);

bool mesh_has_color_layers(const Mesh &mesh);

bool mesh_has_visible_color_layers(const Mesh &mesh);

bool ensure_base_color_placeholder(Mesh &mesh);

std::optional<float4> base_color_single(const Mesh &mesh);

void apply_layer_displacements(const Mesh &mesh,
                               const Span<int> verts,
                               const MutableSpan<float3> positions);

void apply_layer_displacements(const Mesh &mesh,
                               const IndexRange range,
                               const MutableSpan<float3> positions);

void evaluate_deform(const Mesh &orig_mesh, Mesh &mesh_deform);

void evaluate_final(const Mesh &orig_mesh, Mesh &eval_mesh);

void calc_eval_positions(const Mesh &mesh, MutableSpan<float3> positions);

Vector<ColorLayerEvalInput> gather_visible_color_layers(const Mesh &mesh);

void blend_color_layer(MutableSpan<float4> dst, Span<float4> src, float weight, int blend_mode);

void blend_color_layer(
    MutableSpan<float4> dst, Span<float4> src, Span<int> indices, float weight, int blend_mode);

void composite_color_layers(MutableSpan<float4> dst,
                            IndexRange range,
                            Span<ColorLayerEvalInput> layers);

void composite_color_layers(MutableSpan<float4> dst,
                            Span<int> indices,
                            Span<ColorLayerEvalInput> layers);

inline float4 premultiply_color(const float4 &color)
{
  return float4(color.x * color.w, color.y * color.w, color.z * color.w, color.w);
}

void premultiply_colors(MutableSpan<float4> colors);

void unpremultiply_and_clamp_colors(MutableSpan<float4> colors);

void clamp_premultiplied_colors(MutableSpan<float4> colors);

void eval_color_layers(MutableSpan<float4> colors,
                       IndexRange range,
                       Span<ColorLayerEvalInput> layers);

void eval_color_layers(MutableSpan<float4> colors,
                       Span<int> indices,
                       Span<ColorLayerEvalInput> layers);

float4 composite_color_at_vert(const float4 &base_color,
                               int vert,
                               Span<ColorLayerEvalInput> layers);

bool is_layers_only_eval(const Object &object);

bool can_use_fast_path_update(const Object &object);

bool update_eval_positions(Object &object, Depsgraph &depsgraph, const SculptLayer &changed_layer);

bool update_eval_colors(Object &object, const SculptLayer &changed_layer);

SculptLayer *active_layer(const Mesh &mesh);

Span<float3> layer_displacements(const Mesh &mesh, StringRef layer_name);

MutableSpan<float3> layer_displacements_for_write(Mesh &mesh, StringRef layer_name);

Span<float3> layer_top_displacements(const Mesh &mesh, StringRef layer_name);

MutableSpan<float3> layer_top_displacements_for_write(Mesh &mesh, StringRef layer_name);

Span<float3> active_layer_displacements(const Mesh &mesh);

MutableSpan<float3> active_layer_displacements_for_write(Mesh &mesh);

Span<float4> layer_colors(const Mesh &mesh, StringRef layer_name);

MutableSpan<float4> layer_colors_for_write(Mesh &mesh, StringRef layer_name);

Span<float4> layer_top_colors(const Mesh &mesh, StringRef layer_name);

MutableSpan<float4> layer_top_colors_for_write(Mesh &mesh, StringRef layer_name);

Span<float4> active_layer_colors(const Mesh &mesh);

MutableSpan<float4> active_layer_colors_for_write(Mesh &mesh);

void add_layer(Mesh &mesh, const StringRef layer_name);

void remove_active_layer(Mesh &mesh);

float effective_displacement_weight(const SculptLayer &layer);

float effective_color_weight(const SculptLayer &layer);

void combine_displacements(const float src_weight,
                           const float dst_weight,
                           const Span<float3> src,
                           const MutableSpan<float3> dst);

void combine_colors(const float src_weight,
                    const float dst_weight,
                    const int src_blend_mode,
                    const Span<float4> src,
                    const MutableSpan<float4> dst);

void apply_displacement(const Span<float3> disp,
                        const float weight,
                        const MutableSpan<float3> base);

void apply_color_to_base(const Span<float4> src,
                         const float weight,
                         const int blend_mode,
                         const MutableSpan<float4> base);

void duplicate_active_layer(Mesh &mesh);

void merge_active_layer_to_base(Mesh &mesh);

void merge_active_layer_down(Mesh &mesh);

void rename_layer(Mesh &mesh, SculptLayer &layer, const StringRef new_name);

void clear_layer_non_zero_nodes_cache(Object &object);

}  // namespace sculpt_layer

}  // namespace bke

}  // namespace blender
