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
import json
import os

from absl.testing import absltest
from absl.testing import parameterized
from gnm.shape import gnm_numpy
from gnm.shape.anatomy import anatomy_params
from gnm.shape.anatomy import controlled_pairs
from gnm.shape.anatomy import head_anatomy
from gnm.shape.anatomy import make_voxels
from gnm.shape.anatomy import slice_images
from gnm.shape.anatomy import surface_closing
from gnm.shape.anatomy import validation
import numpy as np

Label = anatomy_params.Label
_TONGUE_PAIRS = tuple(name for name, spec in controlled_pairs.PAIR_SPECS.items()
                      if spec.moves == 'tongue')


@functools.cache
def _anatomy() -> head_anatomy.HeadAnatomy:
  return head_anatomy.HeadAnatomy(gnm_numpy.GNM.from_remote(
      gnm_numpy.GNMMajorVersion.V4, gnm_numpy.GNMVariant.HEAD))


@functools.cache
def _plain_anatomy() -> head_anatomy.HeadAnatomy:
  return head_anatomy.HeadAnatomy(
      _anatomy().gnm, anatomy_params.AnatomyParams(correct_tongue=False))


@functools.cache
def _neutral(spacing_mm: float) -> head_anatomy.LabelVolume:
  return _anatomy().voxelize(spacing_m=spacing_mm * 1e-3)


@functools.cache
def _pair(name: str):
  return validation.make_pair(_anatomy(), name, 2e-3)


def _sampled_head(seed: int) -> head_anatomy.HeadInstance:
  rng = np.random.default_rng(seed)
  gnm = _anatomy().gnm
  names = np.array([str(name) for name in gnm.expression_names])
  moving = np.char.startswith(names, 'lower_face') | np.char.startswith(
      names, 'tongue_0')
  return _anatomy().instance(
      rng.normal(size=gnm.identity_dim),
      0.7 * rng.normal(size=gnm.expression_dim) * moving)


class HeadAnatomyTest(parameterized.TestCase):

  def test_capped_surfaces_are_closed(self):
    report = validation.surface_report(_anatomy(), _anatomy().template)
    for name, (closed, volume_cm3) in report.items():
      with self.subTest(name):
        self.assertTrue(closed)
        self.assertGreater(volume_cm3, 0)

  def test_caps_keep_existing_vertices(self):
    template = _anatomy().template
    for surface in _anatomy().surfaces.values():
      np.testing.assert_array_equal(
          surface.vertices(template)[:len(template)], template)

  def test_no_unlabelled_voxels(self):
    report = validation.unlabelled_inside(
        _anatomy(), _anatomy().instance(), _neutral(2))
    self.assertEqual(report, {'background_inside_skin': 0,
                              'enclosed_background': 0})

  def test_every_label_is_present(self):
    self.assertSetEqual(set(np.unique(_neutral(2).labels)), set(Label))
    self.assertEqual(_neutral(2).labels.dtype, np.uint8)

  def test_volumes_are_in_the_published_range(self):
    flags = validation.volume_flags(_neutral(1).volumes_cm3())
    for name in ('brain', 'ear_canal_air', 'tongue', 'oral_air'):
      with self.subTest(name):
        self.assertTrue(flags[name]['in_range'], flags[name])

  def test_uncorrected_tongue_stays_available(self):
    head = _plain_anatomy().instance()
    tongue = np.flatnonzero(_plain_anatomy().group('tongue'))
    np.testing.assert_array_equal(
        head.tongue[:len(tongue)], head.vertices[tongue])
    volumes = _plain_anatomy().voxelize(head, 2e-3).volumes_cm3()
    # Values of the version without a correction.
    self.assertAllCloseRelative(volumes['tongue'], 28.4, 0.05)
    self.assertAllCloseRelative(volumes['oral_air'], 51.9, 0.05)

  def test_correction_changes_only_the_mouth(self):
    before = _plain_anatomy().voxelize(spacing_m=2e-3).labels
    after = _neutral(2).labels
    changed = np.stack([before, after])[:, before != after]
    self.assertTrue(np.isin(changed, (
        Label.TONGUE, Label.ORAL_AIR, Label.MUSCLE)).all())

  def test_volumes_converge(self):
    fine, coarse = _neutral(1).volumes_cm3(), _neutral(2).volumes_cm3()
    for name, volume in fine.items():
      with self.subTest(name):
        self.assertAllCloseRelative(coarse[name], volume, 0.08)

  def assertAllCloseRelative(self, actual, expected, tolerance):
    self.assertLess(abs(actual - expected), tolerance * expected)

  def test_neutral_head_is_nearly_symmetric(self):
    report = validation.symmetry(_neutral(1))
    self.assertGreater(report['equal_fraction'], 0.97)

  def test_crop_equals_the_full_grid(self):
    full = _neutral(2)
    crop = _anatomy().voxelize(
        spacing_m=2e-3, crop_m=([-0.04, 0.2, 0.03], [0.05, 0.28, 0.14]))
    start = np.array(crop.grid.start) - full.grid.start
    window = tuple(slice(s, s + n) for s, n in zip(start, crop.grid.shape))
    np.testing.assert_array_equal(full.labels[window], crop.labels)

  def test_blocks_do_not_change_the_labels(self):
    with absltest.mock.patch.object(head_anatomy, '_MAX_BLOCK_VOXELS', 500_000):
      blocks = _anatomy().voxelize(spacing_m=2e-3)
    np.testing.assert_array_equal(blocks.labels, _neutral(2).labels)

  def test_tongue_rests_on_soft_tissue(self):
    report = validation.tongue_attachment(_neutral(2))
    self.assertGreater(report['largest_fraction'], 0.99)
    self.assertGreater(report['root_contact_cm2'], 5)

  @parameterized.parameters(range(1, 7))
  def test_mouth_volumes_of_sampled_identities(self, seed):
    identity = np.random.default_rng(seed).normal(
        size=_anatomy().gnm.identity_dim)
    volume = _anatomy().voxelize(_anatomy().instance(identity), 2e-3)
    flags = validation.volume_flags(volume.volumes_cm3())
    for name in ('tongue', 'oral_air'):
      self.assertTrue(flags[name]['in_range'], flags[name])

  @parameterized.parameters(range(6))
  def test_sampled_identities_and_expressions(self, seed):
    head = _sampled_head(seed)
    volume = _anatomy().voxelize(head, 2e-3)
    report = validation.unlabelled_inside(_anatomy(), head, volume)
    self.assertEqual(report['background_inside_skin'], 0)
    self.assertEqual(report['enclosed_background'], 0)
    self.assertSetEqual(set(np.unique(volume.labels)), set(Label))

  def test_save_volume_keeps_the_file_format(self):
    path = os.path.join(self.create_tempdir().full_path, 'head.npz')
    make_voxels.save_volume(path, _neutral(2))
    with np.load(path, allow_pickle=False) as data:
      self.assertEqual(data['labels'].dtype, np.uint8)
      self.assertEqual(data['labels'].ndim, 3)
      self.assertEqual(data['origin_m'].shape, (3,))
      self.assertEqual(float(data['spacing_m']), 2e-3)
      self.assertEqual(data['label_names'].tolist(),
                       list(anatomy_params.LABEL_NAMES))
      self.assertEqual(json.loads(str(data['params_json']))['skin_mm'], 1.5)

  def test_slice_sheet_is_an_rgb_image(self):
    sheet = slice_images.slice_sheet(_neutral(2), 0, [0.0, 0.02])
    self.assertEqual(sheet.dtype, np.uint8)
    self.assertEqual(sheet.shape[2], 3)


class ControlledPairsTest(parameterized.TestCase):

  def test_mandible_follows_the_lower_teeth(self):
    base, moved, volume_a, volume_b = _pair('jaw_open')
    report = validation.mandible_motion(
        _anatomy(), base, moved, volume_a, volume_b)
    self.assertLess(report['centroid_error_mm'], 0.5)
    self.assertLess(report['outside_fraction'], 0.01)
    self.assertAlmostEqual(report['volume_ratio'], 1, delta=0.05)

  @parameterized.parameters(*controlled_pairs.PAIR_SPECS)
  def test_tongue_keeps_its_volume(self, name):
    _, _, volume_a, volume_b = _pair(name)
    before, after = volume_a.volumes_cm3(), volume_b.volumes_cm3()
    self.assertLess(abs(after['tongue'] / before['tongue'] - 1), 0.02)
    if name == 'jaw_open':
      self.assertGreater(after['oral_air'], before['oral_air'] + 10)

  def test_jaw_opening_amount(self):
    base, moved, _, _ = _pair('jaw_open')
    report = controlled_pairs.displacement_report(_anatomy(), base, moved)
    self.assertAlmostEqual(
        report['inner']['lower_incisors']['vector_mm'][1], -10, delta=0.1)
    self.assertEqual(report['inner']['upper_teeth']['max_mm'], 0)
    self.assertLess(abs(report['jaw']['condyle_vector_mm'][1]), 1)

  @parameterized.parameters('lips_part', 'lips_protrude')
  def test_lips_only_keeps_the_jaw(self, name):
    expression = controlled_pairs.solve_expression(
        _anatomy(), controlled_pairs.PAIR_SPECS[name])
    report = controlled_pairs.displacement_report(
        _anatomy(), _anatomy().instance(),
        _anatomy().instance(None, expression))
    self.assertLess(report['inner']['lower_teeth']['max_mm'], 0.02)
    self.assertGreater(report['outer_skin']['lips']['max_mm'], 1.4)

  @parameterized.parameters(*_TONGUE_PAIRS)
  def test_tongue_only_changes_nothing_else(self, name):
    base, moved, volume_a, volume_b = _pair(name)
    report = validation.tongue_only_changes(
        _anatomy(), base, volume_a, volume_b)
    self.assertGreater(report['changed'], 0)
    self.assertEqual(report['not_allowed'], 0)
    vector = controlled_pairs.displacement_report(
        _anatomy(), base, moved)['inner']['tongue_tip']['vector_mm']
    wanted = np.array(controlled_pairs.PAIR_SPECS[name].direction) * 5
    if name == 'tongue_up':
      # The tip meets the palate shortly before the full amount.
      self.assertBetween(vector[1], 4.4, 5.0)
      vector[1] = wanted[1]
    np.testing.assert_allclose(vector, wanted, atol=0.1)

  def test_outer_skin_is_closed_and_shares_its_topology(self):
    skin = controlled_pairs.outer_skin(_anatomy())
    base, moved, _, _ = _pair('jaw_open')
    before, after = skin.vertices(base), skin.vertices(moved)
    self.assertTrue(surface_closing.is_closed(skin.triangles))
    self.assertEqual(before.shape, after.shape)
    self.assertGreater(
        surface_closing.signed_volume(before, skin.triangles), 0)
    known = skin.gnm_index >= 0
    np.testing.assert_array_equal(
        before[known], base.vertices[skin.gnm_index[known]])


if __name__ == '__main__':
  absltest.main()
