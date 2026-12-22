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


"""Closed surface meshes of the tissues with the same topology for every pose.

Voxels cannot show motion much smaller than their spacing. These meshes can,
because every pose moves the same vertices by continuous amounts.

Three kinds of surfaces are used:
  * GNM surfaces with caps: outer skin, teeth with gums, oral cavity and eyes.
    The outer borders of fat and muscle are the outer skin moved inwards. The
    tongue is the one of `tongue_model`, or the GNM tongue with a cap.
  * An analytic tube: the pharynx and trachea.
  * Bones and cavities extracted once from the resting labels of an identity.
    They then move rigidly with the skull or the mandible. So do `mouth_floor`
    and `cheek_lining`, the tissue that fills the oral cavity beside the tongue.
    It lies above oral air and below the tongue in the label priority.

Each mesh is the outer border of its tissue. Where meshes nest or overlap, the
label priority of `head_anatomy` decides, as it does for voxels.
"""

from collections.abc import Mapping, Sequence

from gnm.shape.anatomy import anatomy_params
from gnm.shape.anatomy import controlled_pairs
from gnm.shape.anatomy import head_anatomy
from gnm.shape.anatomy import surface_closing
from gnm.shape.anatomy import voxel_grid
import numpy as np
from scipy import ndimage

Label = anatomy_params.Label

# Six tetrahedra that split a cube the same way in every cell.
_TETRAHEDRA = np.array([
    [0, 1, 3, 7], [0, 3, 2, 7], [0, 2, 6, 7],
    [0, 6, 4, 7], [0, 4, 5, 7], [0, 5, 1, 7]])
_CUBE = np.array([[i >> 2 & 1, i >> 1 & 1, i & 1] for i in range(8)])
_GNM_SURFACES = ('upper_teeth', 'lower_teeth', 'mouth_cavity', 'eyes')
_SKULL_LABELS = ('skull', 'brain', 'nasal_air', 'ear_canal_air')
_EXTRACTION_SPACING_M = 2e-3


def extract_surface(
    field: np.ndarray, level: float, origin: np.ndarray, spacing: float
) -> tuple[np.ndarray, np.ndarray]:
  """Extracts a closed level surface with marching tetrahedra.

  Args:
    field: Samples on a regular lattice; the border must be below `level`.
    level: Value on the surface. Larger values are inside.
    origin: Position of the first sample.
    spacing: Distance between samples.

  Returns:
    Vertices and outward-facing triangles without open edges.
  """
  inside = field > level
  if any(np.take(inside, side, axis).any()
         for axis in range(3) for side in (0, -1)):
    raise ValueError('The surface touches the border of the lattice.')
  count = np.zeros(np.array(field.shape) - 1, np.int8)
  for dx, dy, dz in _CUBE:
    count += inside[dx:field.shape[0] - 1 + dx, dy:field.shape[1] - 1 + dy,
                    dz:field.shape[2] - 1 + dz]
  cells = np.argwhere((count > 0) & (count < 8))
  strides = np.array([field.shape[1] * field.shape[2], field.shape[2], 1])
  nodes = (cells @ strides)[:, None] + _CUBE @ strides
  tets = nodes[:, _TETRAHEDRA].reshape(-1, 4)
  is_in = inside.reshape(-1)[tets]
  number = is_in.sum(axis=1)
  # Put the inside corners first.
  order = np.argsort(~is_in, axis=1, kind='stable')
  tets = np.take_along_axis(tets, order, axis=1)
  edges = []
  for n, triangles in (
      (1, [[(0, 1), (0, 2), (0, 3)]]),
      (3, [[(0, 3), (1, 3), (2, 3)]]),
      (2, [[(0, 2), (0, 3), (1, 3)], [(0, 2), (1, 3), (1, 2)]])):
    selected = tets[number == n]
    for triangle in triangles:
      edges.append(np.stack(
          [selected[:, list(pair)] for pair in triangle], axis=1))
  edges = np.concatenate(edges)
  keys = edges[..., 0] * field.size + edges[..., 1]
  _, first, triangles = np.unique(keys, return_index=True, return_inverse=True)
  triangles = triangles.reshape(-1, 3)
  ends = edges.reshape(-1, 2)[first]
  values = field.reshape(-1)[ends].astype(np.float64)
  # Staying off the lattice points avoids triangles without an area.
  t = np.clip((level - values[:, 0]) / (values[:, 1] - values[:, 0]),
              0.01, 0.99)
  position = np.stack(np.unravel_index(ends, field.shape), axis=-1)
  start, stop = position[:, 0].astype(float), position[:, 1].astype(float)
  vertices = start + t[:, None] * (stop - start)
  # Orient each triangle from its inside corner to its outside corner.
  corner = vertices[triangles]
  normal = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
  outwards = (stop - start)[triangles].sum(axis=1)
  flip = (normal * outwards).sum(axis=1) < 0
  triangles[flip] = triangles[flip][:, ::-1]
  return origin + vertices * spacing, triangles


def _smooth_surface(
    mask: np.ndarray, origin: np.ndarray, spacing: float
) -> tuple[np.ndarray, np.ndarray]:
  """Closed surface of a voxel mask without its steps, with the same volume.

  Smoothing alone would shrink thin parts, so the level is searched that keeps
  the volume.

  Args:
    mask: Mask as float32 with an empty border.
    origin: Position of the first voxel centre.
    spacing: Voxel edge length.
  """
  smooth = ndimage.gaussian_filter(mask, 0.7)
  target = float(mask.sum()) * spacing**3
  low, high = 0.2, 0.8
  for _ in range(7):
    level = (low + high) / 2
    surface = extract_surface(smooth, level, origin, spacing)
    if surface_closing.signed_volume(*surface) > target:
      low = level
    else:
      high = level
  return surface


class TissueMeshes:
  """Closed tissue meshes of one identity in any pose."""

  def __init__(
      self,
      anatomy: head_anatomy.HeadAnatomy,
      identity: np.ndarray | None = None,
  ):
    """Extracts the fixed topology from the resting head.

    Args:
      anatomy: Head anatomy of a GNM Head model.
      identity: Identity parameters; zero if omitted.
    """
    self._anatomy = anatomy
    rest = anatomy.instance(identity)
    self._identity = rest.identity
    self._skin = controlled_pairs.outer_skin(anatomy)
    self._offsets = self._inner_offsets(rest)
    volume = anatomy.voxelize(rest, _EXTRACTION_SPACING_M)
    self._bones = {}
    for name in (*_SKULL_LABELS, 'mandible'):
      mask = volume.labels == Label[name.upper()]
      box = ndimage.find_objects(mask.astype(np.uint8))[0]
      first = np.array([side.start for side in box])
      mask = np.pad(mask[box], 3).astype(np.float32)
      origin = volume.grid.origin_m + (first - 3) * _EXTRACTION_SPACING_M
      self._bones[name] = _smooth_surface(mask, origin, _EXTRACTION_SPACING_M)
    mouth = rest.resting.mouth
    if mouth is not None:
      origin = mouth.grid.origin_m - mouth.grid.spacing_m
      for name, field in (('mouth_floor', mouth.floor),
                          ('cheek_lining', mouth.cheek)):
        self._bones[name] = extract_surface(
            np.pad(field, 1), 0.5, origin, mouth.grid.spacing_m)

  def _inner_offsets(self, rest) -> dict[str, np.ndarray]:
    """Depth of the fat and muscle borders below each GNM vertex.

    The full depth would turn thin parts such as the ears inside out. There it
    is reduced to what fits between the two sides.
    """
    anatomy = self._anatomy
    surface = anatomy.surfaces['outer_skin']
    normals = self._normals(rest.vertices)
    used = self._skin.gnm_index[self._skin.gnm_index >= 0]
    samples, _, _ = voxel_grid.sample_surface(
        surface.vertices(rest.vertices), surface.triangles, 1e-3)
    fits = np.zeros(len(anatomy.template))
    alive = np.ones(len(used), bool)
    for depth in np.arange(0.25e-3, 11e-3, 0.25e-3):
      points = rest.vertices[used] - depth * normals[used]
      distance, _ = voxel_grid.nearest(samples, points)
      alive &= distance > 0.8 * depth - 0.1e-3
      fits[used[alive]] = depth
    skin = anatomy.skin_thickness_m
    return {'fat': np.minimum(skin, 0.5 * fits),
            'muscle': np.minimum(skin + anatomy.fat_thickness_m, 0.8 * fits)}

  def _normals(self, vertices) -> np.ndarray:
    """Vertex normals of the outer skin without its caps."""
    surface = self._anatomy.surfaces['outer_skin']
    triangles = surface.triangles[~surface.is_cap]
    corner = vertices[triangles]
    face = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    normals = np.zeros_like(vertices)
    for k in range(3):
      np.add.at(normals, triangles[:, k], face)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.maximum(length, 1e-20)

  @property
  def names(self) -> tuple[str, ...]:
    """Names of the meshes in the order of `pose`."""
    return ('skin', 'fat', 'muscle', 'tongue', *_GNM_SURFACES, 'pharyngeal_air',
            *self._bones)

  def save_sequence(
      self, path: str, heads: Sequence[head_anatomy.HeadInstance], times_s
  ) -> None:
    """Writes the meshes of several poses as a compressed .npz file.

    Keys: `times_s` [F]; and for each tissue `<name>_triangles` [T, 3] and
    `<name>_vertices_m` [F, V, 3]. A tissue that does not move is stored once,
    with F = 1.

    Args:
      path: File to write.
      heads: Poses of the identity given to the constructor.
      times_s: Time of each pose.
    """
    poses = [self.pose(head) for head in heads]
    arrays = {'times_s': np.asarray(times_s, np.float64),
              'tissue_names': np.array(self.names)}
    for name in self.names:
      vertices = np.stack([pose[name][0] for pose in poses])
      if (vertices == vertices[:1]).all():
        vertices = vertices[:1]
      # Double precision keeps displacements of micrometres.
      arrays[f'{name}_vertices_m'] = vertices
      arrays[f'{name}_triangles'] = poses[0][name][1].astype(np.int32)
    np.savez_compressed(path, **arrays)

  def pose(
      self, head: head_anatomy.HeadInstance
  ) -> Mapping[str, tuple[np.ndarray, np.ndarray]]:
    """Returns the vertices in metres and the triangles of every tissue.

    Args:
      head: A pose of the identity given to the constructor.
    """
    if not np.array_equal(head.identity, self._identity):
      raise ValueError('The pose has another identity than the meshes.')
    anatomy, skin = self._anatomy, self._skin
    surface = anatomy.surfaces['outer_skin']
    normals = self._normals(head.vertices)
    result = {'skin': (skin.vertices(head), skin.triangles)}
    for name, offset in self._offsets.items():
      moved = head.vertices - offset[:, None] * normals
      result[name] = (skin.select(surface.vertices(moved)), skin.triangles)
    result['tongue'] = (head.tongue, anatomy.tongue_triangles)
    for name in _GNM_SURFACES:
      surface = anatomy.surfaces[name]
      used, triangles = np.unique(surface.triangles, return_inverse=True)
      result[name] = (surface.vertices(head.vertices)[used],
                      triangles.reshape(-1, 3))
    result['pharyngeal_air'] = anatomy.pharynx_tube(head)
    for name, (vertices, triangles) in self._bones.items():
      lower = name in ('mandible', 'mouth_floor')
      motion = head.mandible if lower else head.skull
      result[name] = (motion.apply(vertices), triangles)
    return result
