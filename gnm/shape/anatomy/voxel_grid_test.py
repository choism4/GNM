# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import numpy as np

from absl.testing import absltest
from absl.testing import parameterized
from gnm.shape.anatomy import surface_closing
from gnm.shape.anatomy import voxel_grid
import trimesh


class SurfaceClosingTest(absltest.TestCase):

  def test_open_box_is_closed_without_moving_vertices(self):
    box = trimesh.creation.box(extents=(2, 2, 2))
    top = np.isclose(box.triangles_center[:, 1], 1)
    self.assertFalse(surface_closing.is_closed(box.faces[~top]))
    closed = surface_closing.close_surface(box.faces[~top], len(box.vertices))
    vertices = closed.vertices(box.vertices)
    self.assertTrue(surface_closing.is_closed(closed.triangles))
    np.testing.assert_array_equal(vertices[:-1], box.vertices)
    self.assertAlmostEqual(
        surface_closing.signed_volume(vertices, closed.triangles), 8.0)
    self.assertEqual(closed.is_cap.sum(), 4)


class VoxelGridTest(parameterized.TestCase):

  def test_winding_number_matches_analytic_sphere(self):
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=0.02)
    grid = voxel_grid.VoxelGrid.covering([-0.025] * 3, [0.025] * 3, 1e-3)
    winding = voxel_grid.winding_number(sphere.vertices, sphere.faces, grid)
    points = grid.points(np.arange(winding.size))
    radius = np.linalg.norm(points, axis=1).reshape(winding.shape)
    self.assertTrue((winding[radius < 0.0199] == 1).all())
    self.assertTrue((winding[radius > 0.0200] == 0).all())

  def test_winding_number_of_inverted_and_nested_meshes(self):
    outer = trimesh.creation.box(extents=[0.02] * 3)
    inner = trimesh.creation.box(extents=[0.01] * 3)
    grid = voxel_grid.VoxelGrid.covering([-0.012] * 3, [0.012] * 3, 1e-3)
    vertices = np.concatenate([outer.vertices, inner.vertices])
    faces = np.concatenate([outer.faces, inner.faces[:, ::-1] + 8])
    winding = voxel_grid.winding_number(vertices, faces, grid)
    self.assertEqual((winding == 1).sum(), 20**3 - 10**3)
    self.assertEqual(winding[12, 12, 12], 0)

  def test_crop_starting_inside_the_mesh(self):
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.02)
    full = voxel_grid.VoxelGrid.covering([-0.025] * 3, [0.025] * 3, 1e-3)
    crop = voxel_grid.VoxelGrid.covering([0] * 3, [0.01] * 3, 1e-3)
    a = voxel_grid.winding_number(sphere.vertices, sphere.faces, full)
    b = voxel_grid.winding_number(sphere.vertices, sphere.faces, crop)
    np.testing.assert_array_equal(a[25:35, 25:35, 25:35], b)

  def test_surface_samples_are_dense_and_on_the_triangle(self):
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.0]])
    points, owner, weight = voxel_grid.sample_surface(
        vertices, np.array([[0, 1, 2]]), 0.1)
    self.assertTrue((owner == 0).all())
    np.testing.assert_allclose(weight @ vertices, points, atol=1e-12)
    distance, _ = voxel_grid.nearest(points, np.array([[0.33, 0.33, 0.0]]))
    self.assertLess(distance[0], 0.1)

  def test_limited_search_equals_brute_force(self):
    rng = np.random.default_rng(1)
    samples, points = rng.uniform(0, 1, (300, 3)), rng.uniform(-1, 2, (4000, 3))
    exact = np.linalg.norm(points[:, None] - samples[None], axis=2)
    distance, index = voxel_grid.nearest_within(samples, points, 0.2)
    close = exact.min(axis=1) < 0.2
    self.assertGreater(close.sum(), 20)
    np.testing.assert_array_equal(np.isfinite(distance), close)
    np.testing.assert_array_equal(index[close], exact.argmin(axis=1)[close])

  def test_interpolate_reproduces_a_linear_field(self):
    grid = voxel_grid.VoxelGrid.covering([0] * 3, [1, 1.2, 1.4], 0.1)
    points = grid.points(np.arange(np.prod(grid.shape)))
    field = (points @ [1, 2, 3]).astype(np.float32).reshape(grid.shape)
    query = np.random.default_rng(0).uniform(0.1, 0.9, (50, 3))
    np.testing.assert_allclose(
        voxel_grid.interpolate(field, grid, query), query @ [1, 2, 3],
        atol=1e-5)

  def test_empty_box_is_rejected(self):
    with self.assertRaises(ValueError):
      voxel_grid.VoxelGrid.covering([0] * 3, [0, 1, 1], 0.1)


if __name__ == '__main__':
  absltest.main()
