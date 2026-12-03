/* SPDX-FileCopyrightText: 2026 Daschi
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "testing/testing.h"

#include "BKE_gtest_base.hh"
#include "BKE_lib_id.hh"
#include "BKE_mesh.hh"
#include "BKE_multiresolution.hh"
#include "BKE_object.hh"
#include "BKE_object_types.hh"
#include "BKE_paint.hh"
#include "BKE_sculpt_layer.hh"

#include "DNA_mesh_types.h"
#include "DNA_multires_types.h"
#include "DNA_object_types.h"

#include "GEO_mesh_primitive_cuboid.hh"
#include "GEO_mesh_primitive_grid.hh"

#include "BLI_array.hh"
#include "BLI_time.hh"

#include "sculpt_multires.hh"

#include <algorithm>
#include <cstdio>

namespace blender::ed::sculpt_paint::multires::tests {

class SculptMultiresTest : public bke::BlenderGTestBase {
 public:
  Object *ob = nullptr;
  Mesh *mesh = nullptr;

  void SetUp() override
  {
    ob = BKE_object_add_only_object(nullptr, OB_MESH, "MultiresTestObject");
    ob->mode = OB_MODE_SCULPT;
    ob->runtime->sculpt_session = MEM_new<SculptSession>(__func__);
  }

  void free_mesh()
  {
    if (ob != nullptr) {
      if (ob->runtime->sculpt_session != nullptr) {
        BKE_sculptsession_free(ob);
      }
      ob->data = nullptr;
    }
    if (mesh != nullptr) {
      if (mesh->multires != nullptr) {
        mesh->multires->free();
        MEM_delete(mesh->multires);
        mesh->multires = nullptr;
      }
      BKE_id_free(nullptr, mesh);
      mesh = nullptr;
    }
  }

  void TearDown() override
  {
    free_mesh();
    if (ob != nullptr) {
      BKE_id_free(nullptr, ob);
      ob = nullptr;
    }
  }

  void setup_mesh(Mesh *new_mesh)
  {
    mesh = new_mesh;
    ob->data = id_cast<ID *>(mesh);
  }

  void setup_grid_for_benchmark(const int grid_faces)
  {
    const int grid_verts = grid_faces + 1;
    setup_mesh(geometry::create_grid_mesh(grid_verts, grid_verts, 2.0f, 2.0f, {}));
    ASSERT_NE(mesh, nullptr);
    mesh->multires_use_linear = 0;

    if (ob->runtime->sculpt_session == nullptr) {
      ob->runtime->sculpt_session = MEM_new<SculptSession>(__func__);
    }
  }

  void run_subdivide_grid_benchmark(const char *label,
                                    const int grid_faces,
                                    const int target_levels)
  {
    constexpr int warmup_iterations = 1;
    constexpr int measured_iterations = 5;

    Array<double> sum_times(target_levels, 0.0);
    Array<double> min_times(target_levels, 1e30);

    for (int iter = 0; iter < warmup_iterations + measured_iterations; iter++) {
      setup_grid_for_benchmark(grid_faces);

      for (int lvl = 0; lvl < target_levels; lvl++) {
        const double t0 = BLI_time_now_seconds();
        subdivide(*ob);
        const double dt = BLI_time_now_seconds() - t0;

        if (iter >= warmup_iterations) {
          sum_times[lvl] += dt;
          min_times[lvl] = std::min(min_times[lvl], dt);
        }
      }

      ASSERT_NE(mesh->multires, nullptr);
      EXPECT_EQ(mesh->multires->top_level, target_levels);
      EXPECT_EQ(mesh->multires->curr_level, target_levels);

      free_mesh();
    }

    double total_avg = 0.0;
    double total_min = 0.0;
    for (int lvl = 0; lvl < target_levels; lvl++) {
      const double avg_ms = (sum_times[lvl] / measured_iterations) * 1000.0;
      const double min_ms = min_times[lvl] * 1000.0;
      total_avg += avg_ms;
      total_min += min_ms;
      std::printf("Subdivide %s (%d -> %d): avg %.2f ms | min %.2f ms\n",
                  label,
                  lvl,
                  lvl + 1,
                  avg_ms,
                  min_ms);
    }
    std::printf("Subdivide %s (0 -> %d total): avg %.2f ms | min %.2f ms\n",
                label,
                target_levels,
                total_avg,
                total_min);
  }

  void run_switch_grid_benchmark(const char *label, const int grid_faces, const int top_level)
  {
    constexpr int warmup_iterations = 1;
    constexpr int measured_iterations = 5;

    setup_grid_for_benchmark(grid_faces);
    for (int lvl = 0; lvl < top_level; lvl++) {
      subdivide(*ob);
    }
    ASSERT_NE(mesh->multires, nullptr);
    ASSERT_EQ(mesh->multires->top_level, top_level);

    double down_sum = 0.0;
    double down_min = 1e30;
    double up_sum = 0.0;
    double up_min = 1e30;

    for (int iter = 0; iter < warmup_iterations + measured_iterations; iter++) {
      const double down_t0 = BLI_time_now_seconds();
      switch_level(*ob, top_level - 1);
      const double down_dt = BLI_time_now_seconds() - down_t0;
      EXPECT_EQ(mesh->multires->curr_level, top_level - 1);

      mesh->multires->base_positions_for_write()[0].z += 0.01f;

      const double up_t0 = BLI_time_now_seconds();
      switch_level(*ob, top_level);
      const double up_dt = BLI_time_now_seconds() - up_t0;
      EXPECT_EQ(mesh->multires->curr_level, top_level);

      if (iter >= warmup_iterations) {
        down_sum += down_dt;
        down_min = std::min(down_min, down_dt);
        up_sum += up_dt;
        up_min = std::min(up_min, up_dt);
      }
    }

    free_mesh();

    const double down_avg_ms = (down_sum / measured_iterations) * 1000.0;
    const double down_min_ms = down_min * 1000.0;
    const double up_avg_ms = (up_sum / measured_iterations) * 1000.0;
    const double up_min_ms = up_min * 1000.0;
    std::printf("Switch %s (%d -> %d down): avg %.2f ms | min %.2f ms\n",
                label,
                top_level,
                top_level - 1,
                down_avg_ms,
                down_min_ms);
    std::printf("Switch %s (%d -> %d up):   avg %.2f ms | min %.2f ms\n",
                label,
                top_level - 1,
                top_level,
                up_avg_ms,
                up_min_ms);
    std::printf("Switch %s (roundtrip total): avg %.2f ms | min %.2f ms\n",
                label,
                down_avg_ms + up_avg_ms,
                down_min_ms + up_min_ms);
  }
};

TEST_F(SculptMultiresTest, SubdivideCubeLevels)
{
  setup_mesh(geometry::create_cuboid_mesh(float3(2.0f, 2.0f, 2.0f), 2, 2, 2));
  ASSERT_NE(mesh, nullptr);
  EXPECT_EQ(mesh->multires, nullptr);

  subdivide(*ob);

  ASSERT_NE(mesh->multires, nullptr);
  Multiresolution &multires = *mesh->multires;
  EXPECT_EQ(multires.top_level, 1);
  EXPECT_EQ(multires.sculpt_level, 1);

  EXPECT_EQ(multires.top_base_positions().size(), 26);

  subdivide(*ob);
  EXPECT_EQ(multires.top_level, 2);
  EXPECT_EQ(multires.sculpt_level, 2);

  EXPECT_EQ(multires.top_base_positions().size(), 98);

  subdivide(*ob);
  EXPECT_EQ(multires.top_level, 3);
  EXPECT_EQ(multires.sculpt_level, 3);

  EXPECT_EQ(multires.top_base_positions().size(), 386);
}

TEST_F(SculptMultiresTest, SwitchLevelRoundtrip)
{
  setup_mesh(geometry::create_cuboid_mesh(float3(2.0f, 2.0f, 2.0f), 2, 2, 2));

  subdivide(*ob);
  subdivide(*ob);
  subdivide(*ob);

  Multiresolution &multires = *mesh->multires;
  EXPECT_EQ(multires.top_level, 3);
  const int level3_verts = multires.top_base_positions().size();
  EXPECT_EQ(level3_verts, 386);

  switch_level(*ob, 1);
  EXPECT_EQ(multires.curr_level, 1);
  EXPECT_EQ(multires.sculpt_level, 1);

  EXPECT_EQ(multires.top_base_positions().size(), 386);

  switch_level(*ob, 0);
  EXPECT_EQ(multires.curr_level, 0);
  EXPECT_EQ(multires.sculpt_level, 0);
  EXPECT_EQ(mesh->verts_num, 8);

  switch_level(*ob, 3);
  EXPECT_EQ(multires.curr_level, 3);
  EXPECT_EQ(multires.sculpt_level, 3);
  EXPECT_EQ(multires.top_base_positions().size(), 386);
}

TEST_F(SculptMultiresTest, SubdivideWithLayers)
{
  setup_mesh(geometry::create_cuboid_mesh(float3(2.0f, 2.0f, 2.0f), 2, 2, 2));

  bke::sculpt_layer::add_layer(*mesh, "FineDetails");
  EXPECT_EQ(mesh->sculpt_layers_len, 1);

  MutableSpan<float3> disp = bke::sculpt_layer::layer_displacements_for_write(*mesh,
                                                                              "FineDetails");
  disp[0] = float3(0.1f, 0.2f, 0.3f);

  subdivide(*ob);

  Multiresolution &multires = *mesh->multires;
  EXPECT_EQ(multires.top_level, 1);

  Span<float3> layer_top_disp = bke::sculpt_layer::layer_top_displacements(*mesh, "FineDetails");
  EXPECT_EQ(layer_top_disp.size(), 26);

  subdivide(*ob);
  EXPECT_EQ(multires.top_level, 2);

  layer_top_disp = bke::sculpt_layer::layer_top_displacements(*mesh, "FineDetails");
  EXPECT_EQ(layer_top_disp.size(), 98);
}

TEST_F(SculptMultiresTest, LinearSubdividePlanar)
{
  setup_mesh(geometry::create_grid_mesh(2, 2, 2.0f, 2.0f, {}));

  mesh->multires_use_linear = 1;
  subdivide(*ob);

  Multiresolution &multires = *mesh->multires;
  EXPECT_EQ(multires.top_level, 1);

  const Span<float3> top_positions = multires.top_base_positions();
  EXPECT_EQ(top_positions.size(), 9);

  for (const float3 &pos : top_positions) {
    EXPECT_NEAR(pos.z, 0.0f, 1e-6f);
  }
}

TEST_F(SculptMultiresTest, FlushUpdatesBase)
{
  setup_mesh(geometry::create_cuboid_mesh(float3(2.0f, 2.0f, 2.0f), 2, 2, 2));

  subdivide(*ob);
  subdivide(*ob);

  Multiresolution &multires = *mesh->multires;
  EXPECT_EQ(multires.top_level, 2);

  flush(*ob);

  EXPECT_EQ(mesh->verts_num, 8);
  for (const float3 &pos : mesh->vert_positions()) {
    EXPECT_GE(pos.x, -1.01f);
    EXPECT_LE(pos.x, 1.01f);
  }
}

TEST_F(SculptMultiresTest, FlushUpdatesBaseWithDisplacement)
{
  setup_mesh(geometry::create_cuboid_mesh(float3(2.0f, 2.0f, 2.0f), 2, 2, 2));

  subdivide(*ob);
  subdivide(*ob);

  Multiresolution &multires = *mesh->multires;
  EXPECT_EQ(multires.top_level, 2);

  const bke::multiresolution::BaseTopology top_base = multires.get_base_topology(
      *mesh, multires.top_level);
  const bke::multiresolution::Offsets top_offsets = Multiresolution::build_table_offsets(
      multires, top_base, multires.top_level);

  const int top_v0_idx = top_offsets.verts[0];
  const float3 displacement(5.0f, -3.0f, 2.0f);
  multires.top_base_positions_for_write()[top_v0_idx] += displacement;
  const float3 expected_new_pos0 = multires.top_base_positions()[top_v0_idx];

  flush(*ob);

  EXPECT_EQ(mesh->verts_num, 8);
  EXPECT_FLOAT_EQ(mesh->vert_positions()[0].x, expected_new_pos0.x);
  EXPECT_FLOAT_EQ(mesh->vert_positions()[0].y, expected_new_pos0.y);
  EXPECT_FLOAT_EQ(mesh->vert_positions()[0].z, expected_new_pos0.z);

  for (int i = 1; i < 8; i++) {
    const int top_idx = top_offsets.verts[i];
    EXPECT_FLOAT_EQ(mesh->vert_positions()[i].x, multires.top_base_positions()[top_idx].x);
    EXPECT_FLOAT_EQ(mesh->vert_positions()[i].y, multires.top_base_positions()[top_idx].y);
    EXPECT_FLOAT_EQ(mesh->vert_positions()[i].z, multires.top_base_positions()[top_idx].z);
  }
}

TEST_F(SculptMultiresTest, SwitchLevelPreservesEdits)
{
  setup_mesh(geometry::create_cuboid_mesh(float3(2.0f, 2.0f, 2.0f), 2, 2, 2));

  subdivide(*ob);
  subdivide(*ob);

  Multiresolution &multires = *mesh->multires;
  EXPECT_EQ(multires.top_level, 2);

  MutableSpan<float3> top_pos = multires.top_base_positions_for_write();
  for (int i = 0; i < top_pos.size(); i++) {
    top_pos[i] += float3(float(i) * 0.1f, float(i) * -0.2f, float(i) * 0.05f);
  }

  Array<float3> snapshot(top_pos.size());
  snapshot.as_mutable_span().copy_from(top_pos);

  switch_level(*ob, 1);
  EXPECT_EQ(multires.curr_level, 1);

  switch_level(*ob, 0);
  EXPECT_EQ(multires.curr_level, 0);

  switch_level(*ob, 2);
  EXPECT_EQ(multires.curr_level, 2);

  EXPECT_EQ_SPAN(snapshot.as_span(), multires.top_base_positions());
}

TEST_F(SculptMultiresTest, SubdivideMultipleLayersWithDisplacements)
{
  setup_mesh(geometry::create_cuboid_mesh(float3(2.0f, 2.0f, 2.0f), 2, 2, 2));

  bke::sculpt_layer::add_layer(*mesh, "LayerA");
  bke::sculpt_layer::add_layer(*mesh, "LayerB");

  MutableSpan<float3> dispA = bke::sculpt_layer::layer_displacements_for_write(*mesh, "LayerA");
  MutableSpan<float3> dispB = bke::sculpt_layer::layer_displacements_for_write(*mesh, "LayerB");

  for (int i = 0; i < 8; i++) {
    dispA[i] = float3(float(i + 1), 0.0f, 0.0f);
    dispB[i] = float3(0.0f, float(i + 1) * 2.0f, 0.0f);
  }

  mesh->multires_use_linear = 1;

  subdivide(*ob);

  Multiresolution &multires = *mesh->multires;
  EXPECT_EQ(multires.top_level, 1);

  const bke::multiresolution::BaseTopology top_base_1 = multires.get_base_topology(
      *mesh, multires.top_level);
  const bke::multiresolution::Offsets offsets_1 = Multiresolution::build_table_offsets(
      multires, top_base_1, multires.top_level);

  Span<float3> top_dispA = bke::sculpt_layer::layer_top_displacements(*mesh, "LayerA");
  Span<float3> top_dispB = bke::sculpt_layer::layer_top_displacements(*mesh, "LayerB");

  ASSERT_EQ(top_dispA.size(), 26);
  ASSERT_EQ(top_dispB.size(), 26);

  for (int i = 0; i < 8; i++) {
    const int vert_idx = offsets_1.verts[i];
    EXPECT_FLOAT_EQ(top_dispA[vert_idx].x, dispA[i].x);
    EXPECT_FLOAT_EQ(top_dispB[vert_idx].y, dispB[i].y);
  }

  subdivide(*ob);
  EXPECT_EQ(multires.top_level, 2);

  const bke::multiresolution::BaseTopology top_base_2 = multires.get_base_topology(
      *mesh, multires.top_level);
  const bke::multiresolution::Offsets offsets_2 = Multiresolution::build_table_offsets(
      multires, top_base_2, multires.top_level);

  top_dispA = bke::sculpt_layer::layer_top_displacements(*mesh, "LayerA");
  top_dispB = bke::sculpt_layer::layer_top_displacements(*mesh, "LayerB");

  ASSERT_EQ(top_dispA.size(), 98);
  ASSERT_EQ(top_dispB.size(), 98);

  for (int i = 0; i < 8; i++) {
    const int vert_idx = offsets_2.verts[i];
    EXPECT_FLOAT_EQ(top_dispA[vert_idx].x, dispA[i].x);
    EXPECT_FLOAT_EQ(top_dispB[vert_idx].y, dispB[i].y);
  }
}

TEST_F(SculptMultiresTest, TangentSpacePlaneRotateScaleLevel8)
{
  setup_mesh(geometry::create_grid_mesh(2, 2, 2.0f, 2.0f, {}));

  for (int lvl = 0; lvl < 8; lvl++) {
    subdivide(*ob);
  }

  Multiresolution &multires = *mesh->multires;
  ASSERT_EQ(multires.top_level, 8);

  Array<float3> orig_top(multires.top_base_positions().size());
  orig_top.as_mutable_span().copy_from(multires.top_base_positions());

  switch_level(*ob, 0);
  mesh->multires_use_tangent_space = 1;

  MutableSpan<float3> base_pos = mesh->vert_positions_for_write();
  for (float3 &pos : base_pos) {
    pos = float3(pos.z, pos.y, -pos.x) * 0.1f;
  }

  for (int lvl = 1; lvl <= 8; lvl++) {
    switch_level(*ob, lvl);
    if (lvl == 6) {
      for (const float3 &pos : multires.base_positions()) {
        EXPECT_NEAR(pos.x, 0.0f, 1e-4f);
      }
    }
  }

  const Span<float3> final_top = multires.top_base_positions();
  ASSERT_EQ(final_top.size(), orig_top.size());
  for (const int i : orig_top.index_range()) {
    const float3 expected = float3(orig_top[i].z, orig_top[i].y, -orig_top[i].x) * 0.1f;
    EXPECT_NEAR(final_top[i].x, expected.x, 1e-4f);
    EXPECT_NEAR(final_top[i].y, expected.y, 1e-4f);
    EXPECT_NEAR(final_top[i].z, expected.z, 1e-4f);
  }
}

TEST_F(SculptMultiresTest, TangentSpacePlaneCornerEditNoSpikes)
{
  setup_mesh(geometry::create_grid_mesh(2, 2, 2.0f, 2.0f, {}));

  for (int lvl = 0; lvl < 8; lvl++) {
    subdivide(*ob);
  }

  Multiresolution &multires = *mesh->multires;
  ASSERT_EQ(multires.top_level, 8);

  switch_level(*ob, 0);
  mesh->multires_use_tangent_space = 1;
  mesh->vert_positions_for_write()[0].z += 0.5f;

  auto check_corner_monotonic = [&](const int lvl, const Span<float3> positions) {
    const bke::multiresolution::BaseTopology base_topo = multires.get_base_topology(*mesh, lvl);
    const bke::multiresolution::Offsets offsets = Multiresolution::build_table_offsets(
        multires, base_topo, lvl);
    const int grid_size = Multiresolution::grid_size(lvl - multires.base_level(lvl));
    const float z0 = positions[offsets.verts[0]].z;

    const Span<int> corner_edges = base_topo.vert_to_edge_map[0];
    ASSERT_EQ(corner_edges.size(), 2);
    for (const int edge_idx : corner_edges) {
      const int2 edge = base_topo.edges[edge_idx];
      const bool start_at_v0 = (edge[0] == 0);
      const int idx1 = offsets.edges[edge_idx] + (start_at_v0 ? 0 : (grid_size - 1));
      const int idx2 = offsets.edges[edge_idx] + (start_at_v0 ? 1 : (grid_size - 2));
      const float z1 = positions[idx1].z;
      const float z2 = positions[idx2].z;

      EXPECT_GE(z0, z1 - 2e-3f);
      EXPECT_GE(z1, z2 - 2e-3f);
      EXPECT_NEAR(z0, z1, 5e-3f);
      EXPECT_NEAR(z1, z2, 5e-3f);
    }
  };

  for (int lvl = 1; lvl <= 8; lvl++) {
    switch_level(*ob, lvl);
    if (lvl == 6) {
      check_corner_monotonic(6, multires.base_positions());
    }
  }
  check_corner_monotonic(8, multires.top_base_positions());
}

TEST_F(SculptMultiresTest, DISABLED_BenchmarkSubdivideGrid128)
{
  run_subdivide_grid_benchmark("128x128 grid", 128, 5);
}

TEST_F(SculptMultiresTest, DISABLED_BenchmarkSubdivideGrid32)
{
  run_subdivide_grid_benchmark("32x32 grid", 32, 7);
}

TEST_F(SculptMultiresTest, DISABLED_BenchmarkSwitchGrid128)
{
  run_switch_grid_benchmark("128x128 grid", 128, 5);
}

TEST_F(SculptMultiresTest, DISABLED_BenchmarkSwitchGrid32)
{
  run_switch_grid_benchmark("32x32 grid", 32, 7);
}

}  // namespace blender::ed::sculpt_paint::multires::tests
