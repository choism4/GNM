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


import functools
import os

from absl.testing import absltest
from absl.testing import parameterized
from gnm.shape import gnm_numpy
from gnm.shape.anatomy import controlled_pairs
from gnm.shape.anatomy import head_anatomy
from gnm.shape.anatomy import pose_sequences
from gnm.shape.anatomy import surface_closing
from gnm.shape.anatomy import tissue_meshes
from gnm.shape.anatomy import validation
import numpy as np


@functools.cache
def _anatomy() -> head_anatomy.HeadAnatomy:
  return head_anatomy.HeadAnatomy(gnm_numpy.GNM.from_remote(
      gnm_numpy.GNMMajorVersion.V4, gnm_numpy.GNMVariant.HEAD))


@functools.cache
def _meshes() -> tissue_meshes.TissueMeshes:
  return tissue_meshes.TissueMeshes(_anatomy())


class ExtractSurfaceTest(absltest.TestCase):

  def test_sphere_is_closed_and_has_the_right_volume(self):
    axis = np.linspace(-1.2, 1.2, 49)
    radius = np.sqrt(sum(c**2 for c in np.meshgrid(axis, axis, axis)))
    vertices, triangles = tissue_meshes.extract_surface(
        1 - radius, 0.0, np.full(3, -1.2), axis[1] - axis[0])
    self.assertTrue(surface_closing.is_closed(triangles))
    self.assertAlmostEqual(
        surface_closing.signed_volume(vertices, triangles), 4 / 3 * np.pi,
        delta=0.02)

  def test_random_mask_is_closed(self):
    mask = np.pad(np.random.default_rng(0).random((12, 12, 12)) > 0.5, 1)
    _, triangles = tissue_meshes.extract_surface(
        mask.astype(np.float32), 0.5, np.zeros(3), 1.0)
    self.assertTrue(surface_closing.is_closed(triangles))

  def test_surface_at_the_border_is_rejected(self):
    with self.assertRaises(ValueError):
      tissue_meshes.extract_surface(np.ones((3, 3, 3)), 0.5, np.zeros(3), 1.0)


class PoseSequencesTest(parameterized.TestCase):

  @parameterized.parameters(*controlled_pairs.PAIR_SPECS)
  def test_small_motions_scale_with_the_amplitude(self, name):
    rest = _meshes().pose(_anatomy().instance())
    moved = []
    # The tongue is linear until it comes near the palate.
    is_tongue = name.startswith('tongue')
    for amount in (0.01, 0.1) if is_tongue else (0.1, 1.0):
      expression = controlled_pairs.motion_expression(
          _anatomy(), name, amount)
      pose = _meshes().pose(_anatomy().instance(None, expression))
      part = 'tongue' if is_tongue else 'skin'
      moved.append(pose[part][0] - rest[part][0])
    self.assertGreater(
        np.abs(moved[0]).max(), 0.3e-5 if is_tongue else 0.3e-4)
    # Single precision of the model limits this to about 0.1 micrometre.
    np.testing.assert_allclose(10 * moved[0], moved[1], atol=1e-6)

  def test_tongue_mesh_keeps_its_volume(self):
    _, swallow = pose_sequences.swallow_curves(steps=5)
    heads = pose_sequences.pose_sequence(_anatomy(), swallow)
    heads += pose_sequences.pose_sequence(
        _anatomy(), {'jaw_open': [10.0, 20.0], 'tongue_up': [0.0, 5.0],
                     'head_yaw': [0.0, 25.0]})
    volumes = [surface_closing.signed_volume(h.tongue,
                                             _anatomy().tongue_triangles)
               for h in heads]
    np.testing.assert_allclose(volumes, volumes[0], rtol=1e-3)

  def test_all_meshes_are_closed_in_every_pose(self):
    _, swallow = pose_sequences.swallow_curves(steps=3)
    _, turn = pose_sequences.head_turn_curves(steps=5)
    heads = pose_sequences.pose_sequence(_anatomy(), swallow)
    heads += pose_sequences.pose_sequence(_anatomy(), turn)[1:2]
    first = _meshes().pose(heads[0])
    for head in heads:
      for name, (vertices, triangles) in _meshes().pose(head).items():
        with self.subTest(name):
          self.assertTrue(surface_closing.is_closed(triangles))
          self.assertGreater(
              surface_closing.signed_volume(vertices, triangles), 0)
          np.testing.assert_array_equal(triangles, first[name][1])

  def test_bone_meshes_match_the_voxel_volumes(self):
    volumes = _anatomy().voxelize(spacing_m=1e-3).volumes_cm3()
    pose = _meshes().pose(_anatomy().instance())
    for name in ('skull', 'brain', 'mandible', 'tongue'):
      with self.subTest(name):
        volume = 1e6 * surface_closing.signed_volume(*pose[name])
        self.assertLess(abs(volume / volumes[name] - 1), 0.03)

  def test_head_turn_is_rigid_for_the_skull(self):
    head = pose_sequences.pose_sequence(_anatomy(), {'head_yaw': [25.0]})[0]
    cosine = (np.trace(head.skull.rotation) - 1) / 2
    self.assertAlmostEqual(np.degrees(np.arccos(cosine)), 25, places=2)
    volume = _anatomy().voxelize(head, 2e-3)
    report = validation.unlabelled_inside(_anatomy(), head, volume)
    self.assertEqual(report['background_inside_skin'], 0)
    straight = _anatomy().voxelize(spacing_m=2e-3).volumes_cm3()
    for name in ('brain', 'skull', 'mandible'):
      self.assertLess(
          abs(volume.volumes_cm3()[name] / straight[name] - 1), 0.02)

  def test_throat_closes_and_reopens(self):
    _, curves = pose_sequences.swallow_curves(steps=9)
    heads = pose_sequences.pose_sequence(_anatomy(), curves)
    volume = [surface_closing.signed_volume(*_anatomy().pharynx_tube(h))
              for h in heads]
    self.assertLess(min(volume), 0.75 * volume[0])
    self.assertAlmostEqual(volume[-1], volume[0])

  def test_save_sequence(self):
    path = os.path.join(self.create_tempdir().full_path, 'meshes.npz')
    heads = pose_sequences.pose_sequence(
        _anatomy(), {'jaw_open': [0.0, 0.1, 0.2]})
    _meshes().save_sequence(path, heads, [0.0, 0.5, 1.0])
    with np.load(path, allow_pickle=False) as data:
      self.assertEqual(data['mandible_vertices_m'].shape[0], 3)
      self.assertEqual(data['skull_vertices_m'].shape[0], 1)
      self.assertIn('skin', data['tissue_names'])

  def test_bad_curves_are_rejected(self):
    for curves in ({}, {'wink': [1.0]},
                   {'jaw_open': [1.0], 'tongue_up': [1.0, 2.0]}):
      with self.assertRaises(ValueError):
        pose_sequences.pose_sequence(_anatomy(), curves)


if __name__ == '__main__':
  absltest.main()
