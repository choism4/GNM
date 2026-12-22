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


"""Checks of the labelled volumes, shared by the tests and the report tool."""

from collections.abc import Mapping
import types

from gnm.shape.anatomy import anatomy_params
from gnm.shape.anatomy import controlled_pairs
from gnm.shape.anatomy import head_anatomy
from gnm.shape.anatomy import surface_closing
from gnm.shape.anatomy import voxel_grid
import numpy as np
from scipy import ndimage

Label = anatomy_params.Label

# Published adult ranges in cm3 as (low, high, source). Means +- 2 SD, pooled
# over the sexes. Labels without a usable published range are left out.
VOLUME_RANGES_CM3 = types.MappingProxyType({
    'brain': (1167.4, 1701.6,
              'Cranial capacity by CT, Neurosciences (Riyadh) 28(3):184-189, '
              '2023'),
    'tongue': (32.9, 61.2,
               'Ding et al., CBCT, Odontology 106(3):266-273, 2018'),
    'oral_air': (0.0, 10.0,
                 'Oral cavity air at rest, Ding et al., Odontology '
                 '106(3):266-273, 2018'),
    'ear_canal_air': (1.21, 2.87,
                      'Two canals, Cao et al., J Otol 21(4):222-230, 2026'),
    'eye': (7.05, 14.07,
            'Two globes, Igbinedion and Ogbeide, Niger J Clin Pract '
            '16(3):315-319, 2013'),
})


# Pharynx between palate and chin; compare with `pharynx_volume_cm3`.
PHARYNX_RANGE_CM3 = (
    2.2, 21.5, 'Controls, Celikoglu et al., Angle Orthod 84(5):782-787, 2014')


def surface_report(
    anatomy: head_anatomy.HeadAnatomy, vertices: np.ndarray
) -> dict[str, tuple[bool, float]]:
  """Whether each capped surface is closed, and its volume in cm3."""
  return {
      name: (surface_closing.is_closed(surface.triangles),
             1e6 * surface_closing.signed_volume(
                 surface.vertices(vertices), surface.triangles))
      for name, surface in anatomy.surfaces.items()}


def unlabelled_inside(
    anatomy: head_anatomy.HeadAnatomy,
    head: head_anatomy.HeadInstance,
    volume: head_anatomy.LabelVolume,
) -> dict[str, int]:
  """Counts background voxels in the closed head, and enclosed holes."""
  surface = anatomy.surfaces['skin']
  inside = voxel_grid.winding_number(
      surface.vertices(head.vertices), surface.triangles, volume.grid) > 0
  empty = volume.labels == Label.BACKGROUND
  components, _ = ndimage.label(np.pad(empty, 1, constant_values=True))
  holes = (components > 0) & (components != components[0, 0, 0])
  return {'background_inside_skin': int((inside & empty).sum()),
          'enclosed_background': int(holes.sum())}


def volume_flags(volumes: Mapping[str, float]) -> dict[str, dict[str, object]]:
  """Compares label volumes with the published ranges."""
  return {
      name: {'cm3': volumes[name], 'low': low, 'high': high, 'source': source,
             'in_range': bool(low <= volumes[name] <= high)}
      for name, (low, high, source) in VOLUME_RANGES_CM3.items()}


def symmetry(volume: head_anatomy.LabelVolume) -> dict[str, object]:
  """Agreement of a volume with its mirror image about x = 0."""
  labels, mirrored = volume.labels, volume.labels[::-1]
  grid = volume.grid
  if 2 * grid.start[0] + grid.shape[0] != 0:
    raise ValueError('The grid must be symmetric about x = 0.')
  head = (labels > 0) | (mirrored > 0)
  dice = {}
  for i, name in enumerate(anatomy_params.LABEL_NAMES[1:], 1):
    a, b = labels == i, mirrored == i
    dice[name] = float(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))
  return {'equal_fraction': float((labels == mirrored)[head].mean()),
          'dice': dice}


def mandible_motion(
    anatomy: head_anatomy.HeadAnatomy,
    base: head_anatomy.HeadInstance,
    moved: head_anatomy.HeadInstance,
    volume_a: head_anatomy.LabelVolume,
    volume_b: head_anatomy.LabelVolume,
) -> dict[str, float]:
  """Compares the motion of the mandible voxels with the lower teeth.

  The rigid motion is fitted to the lower-teeth vertices. The voxel centres of
  the moved mandible are taken back by it and looked up in the first volume.

  Args:
    anatomy: Head anatomy that made both instances.
    base: Reference pose.
    moved: Changed pose.
    volume_a: Voxels of the reference pose.
    volume_b: Voxels of the changed pose on the same grid.
  """
  lower = anatomy.group('lower_teeth_and_gums')
  motion = head_anatomy.fit_rigid(base.vertices[lower], moved.vertices[lower])
  grid = volume_a.grid
  index_a = np.flatnonzero(volume_a.labels == Label.MANDIBLE)
  index_b = np.flatnonzero(volume_b.labels == Label.MANDIBLE)
  points_a, points_b = grid.points(index_a), grid.points(index_b)
  back = motion.apply_inverse(points_b)
  # Distance from each moved-back voxel to the nearest reference voxel, less the
  # rounding of at most half a voxel diagonal.
  distance, _ = voxel_grid.nearest(points_a, back)
  expected = motion.apply(points_a).mean(axis=0) - points_a.mean(axis=0)
  measured = points_b.mean(axis=0) - points_a.mean(axis=0)
  return {
      'expected_centroid_mm': (expected * 1e3).tolist(),
      'measured_centroid_mm': (measured * 1e3).tolist(),
      'centroid_error_mm': float(np.linalg.norm(expected - measured) * 1e3),
      'volume_ratio': len(index_b) / len(index_a),
      'outside_fraction': float(
          (distance > np.sqrt(3) / 2 * grid.spacing_m).mean()),
      'teeth_fit_residual_mm': motion.max_residual_m * 1e3}


def tongue_only_changes(
    anatomy: head_anatomy.HeadAnatomy,
    base: head_anatomy.HeadInstance,
    volume_a: head_anatomy.LabelVolume,
    volume_b: head_anatomy.LabelVolume,
) -> dict[str, int]:
  """Counts changed voxels, and those that are not allowed to change.

  Allowed are tongue, oral air and soft tissue in the tongue root zone, in both
  volumes. The background is allowed only where the tongue leaves the mouth.

  Args:
    anatomy: Head anatomy that made both volumes.
    base: Reference pose.
    volume_a: Voxels of the reference pose.
    volume_b: Voxels of the tongue-only pose on the same grid.
  """
  a, b = volume_a.labels.reshape(-1), volume_b.labels.reshape(-1)
  index = np.flatnonzero(a != b)
  zone = anatomy.tongue_root_zone(base, volume_a.grid.points(index))
  allowed = np.ones(len(index), bool)
  for labels in (a[index], b[index]):
    allowed &= np.isin(labels, (Label.TONGUE, Label.ORAL_AIR)) | (
        (labels == Label.MUSCLE) & zone)
  return {'changed': len(index), 'not_allowed': int((~allowed).sum())}


def tongue_attachment(volume: head_anatomy.LabelVolume) -> dict[str, float]:
  """Checks that the tongue is one piece that rests on soft tissue."""
  tongue = volume.labels == Label.TONGUE
  components, count = ndimage.label(tongue)
  sizes = np.bincount(components.reshape(-1))[1:]
  below = np.zeros_like(tongue)
  below[:, 1:] = (volume.labels[:, :-1] == Label.MUSCLE)
  area = (volume.grid.spacing_m * 100) ** 2
  return {'components': int(count),
          'largest_fraction': float(sizes.max() / sizes.sum()),
          'root_contact_cm2': float((tongue & below).sum() * area)}


def pharynx_volume_cm3(
    head: head_anatomy.HeadInstance, volume: head_anatomy.LabelVolume
) -> float:
  """Pharyngeal air between the palate and the lower border of the chin."""
  q = head.resting.points
  y = volume.grid.origin_m[1] + (
      np.arange(volume.grid.shape[1]) * volume.grid.spacing_m)
  keep = (y > q['menton'][1]) & (y < q['mouth_high'][1])
  count = (volume.labels[:, keep] == Label.PHARYNGEAL_AIR).sum()
  return float(count * (volume.grid.spacing_m * 100) ** 3)


def make_pair(
    anatomy: head_anatomy.HeadAnatomy, name: str, spacing_m: float,
    identity: np.ndarray | None = None,
):
  """Voxelizes a controlled pair on a shared grid.

  Returns:
    Reference pose, changed pose, and the two volumes.
  """
  base = anatomy.instance(identity)
  expression = controlled_pairs.solve_expression(
      anatomy, controlled_pairs.PAIR_SPECS[name])
  moved = anatomy.instance(identity, expression)
  grid = anatomy.default_grid(base, moved, spacing_m=spacing_m)
  return (base, moved, anatomy.voxelize(base, grid=grid),
          anatomy.voxelize(moved, grid=grid))
